"""Security controls for the LeakPro webapp backend.

The webapp is demo tooling: it deliberately deserializes user-supplied model
files and executes user-supplied ``arch.py`` / ``handler.py`` so LeakPro can
audit a real model. Those operations are arbitrary code execution *by design* —
you cannot audit a PyTorch checkpoint without reconstructing it.

The security boundary is therefore **who may reach those operations**, not the
operations themselves. Everything in this module exists to keep them reachable
only by an authenticated local operator, never by a remote or cross-site caller.

Trust model: **one token = one operator = every job.** There are no users and no
per-job permissions. Whoever holds the token can list, read, modify, run and
delete every job, including its uploaded code. Do not share the token; run one
backend per person who needs separation. Isolating jobs (and their uploaded
code) from each other needs one sandboxed process per job, which is not built
yet (F-20).

Configuration (all optional, read from the environment at import time):

``LEAKPRO_WEBAPP_TOKEN_FILE``
    Path of a file holding the bearer token (surrounding whitespace is
    ignored), e.g. a Docker secret at ``/run/secrets/...``. Takes precedence
    over ``LEAKPRO_WEBAPP_TOKEN``. An unreadable or empty file stops the
    backend at startup.
``LEAKPRO_WEBAPP_TOKEN``
    Bearer token required on every API request. If neither this nor the token
    file is set, a random token is generated at startup and printed to the
    server log. Prefer the token file: environment variables show up in
    ``docker inspect`` and process listings.

``LEAKPRO_WEBAPP_ORIGINS``
    Comma-separated CORS/WebSocket origin allowlist. Default: localhost and
    127.0.0.1 on ports 5173 (Vite dev server) and 8000 (backend-served SPA).
``LEAKPRO_WEBAPP_DATA_ROOTS``
    Comma-separated directories the server-side ``*-path`` endpoints may read
    from. Default: ``<repo>/examples`` (the bundled example datasets and
    models). The job store, the upload spool and the cache directory are
    refused even if a data root contains them.
``LEAKPRO_WEBAPP_JOBS_DIR``
    Where jobs are stored. Default ``<repo>/webapp_jobs``.
``LEAKPRO_WEBAPP_CACHE_DIR``
    Directory reserved for runtime downloads and caches, which the path
    endpoints always refuse. Default ``<repo>/webapp_cache``. Nothing is
    written there yet: the built-in CIFAR-10 fallback still downloads into
    ``examples/mia/cifar/data``.
``LEAKPRO_WEBAPP_LOG_LINES``
    Lines of each job's log kept in memory for the live log stream (integer
    >= 1). Default 5000. A client that falls further behind is told how many
    lines it missed.
``LEAKPRO_WEBAPP_MAX_UPLOAD_MB``
    Per-file upload cap in megabytes. Default 2048. Enforced while the request
    body is received (``UploadLimitMiddleware``), before anything is spooled
    to disk, and again while the file is copied into the job directory.
``LEAKPRO_WEBAPP_MIN_FREE_GB``
    Free disk space (GB) that uploads and server-side copies must leave on the
    jobs volume; otherwise they get 507. Default 5. Multipart uploads are
    spooled in ``<jobs dir>/.tmp`` (unless ``TMPDIR`` is set), so the reserve
    covers them too. A ``TMPDIR`` on another volume only needs room for the
    upload being received.
``LEAKPRO_WEBAPP_JOB_TTL_DAYS``
    Delete jobs that have not changed for this many days (checked at startup
    and hourly; queued or running jobs are kept). Default 0: never.
``LEAKPRO_WEBAPP_AUDIT_WORKERS``
    Audits that may run at the same time (integer >= 1). Default 1. Training
    always runs one model at a time, in its own worker, so it never blocks
    audits. **Values above 1 are currently capped to 1** (with a startup
    warning) until each audit runs in its own process (F-20): audits in one
    process share LeakPro's shadow-model handlers, ``sys.path``/``sys.modules``
    and GPU memory, so LeakPro refuses a second concurrent audit with
    ``RuntimeError``.
``LEAKPRO_WEBAPP_MAX_QUEUED``
    Trainings, and separately audits, that may wait for a worker (integer
    >= 1). Default 8. Further ``/train`` or ``/start`` calls get 429. A
    waiting job can be cancelled; a running one cannot (F-20).

All ``LEAKPRO_WEBAPP_*`` variables are removed from the process environment
once they have been read, so subprocesses never inherit the token.
"""

from __future__ import annotations

import os
import re
import secrets
import shutil
import tempfile
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable

from fastapi import HTTPException

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).parents[3]


def _read_token() -> tuple[str, bool]:
    """``(token, generated)``: LEAKPRO_WEBAPP_TOKEN_FILE, else LEAKPRO_WEBAPP_TOKEN, else a random token.

    A configured token file that cannot be read, or is empty, stops the backend at startup rather
    than silently falling back to another token; so does a LEAKPRO_WEBAPP_TOKEN_FILE that is set but
    holds only whitespace (an empty value counts as unset). The file is read as UTF-8 with an
    optional byte-order mark, which e.g. PowerShell's ``Out-File -Encoding utf8`` writes.
    """
    raw_file = os.environ.get("LEAKPRO_WEBAPP_TOKEN_FILE", "")
    token_file = raw_file.strip()
    if raw_file and not token_file:
        raise RuntimeError("LEAKPRO_WEBAPP_TOKEN_FILE is set but blank; give the path of the token file")
    if token_file:
        try:
            token = Path(token_file).read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeDecodeError) as e:
            reason = e.strerror if isinstance(e, OSError) and e.strerror else type(e).__name__
            raise RuntimeError(f"LEAKPRO_WEBAPP_TOKEN_FILE: cannot read {token_file!r}: {reason}") from None
        if not token:
            raise RuntimeError(f"LEAKPRO_WEBAPP_TOKEN_FILE: {token_file!r} is empty")
        return token, False
    token = os.environ.get("LEAKPRO_WEBAPP_TOKEN", "")
    if token:
        return token, False
    return secrets.token_urlsafe(32), True


#: Bearer token required by every API request; TOKEN_WAS_GENERATED when none was configured.
API_TOKEN, TOKEN_WAS_GENERATED = _read_token()


def _csv_env(name: str, default: Iterable[str]) -> list[str]:
    raw = os.environ.get(name, "")
    values = [item.strip() for item in raw.split(",") if item.strip()]
    return values or list(default)


ALLOWED_ORIGINS = _csv_env(
    "LEAKPRO_WEBAPP_ORIGINS",
    ("http://localhost:5173", "http://127.0.0.1:5173",
     "http://localhost:8000", "http://127.0.0.1:8000"),
)

DATA_ROOTS = [Path(p).expanduser().resolve()
              for p in _csv_env("LEAKPRO_WEBAPP_DATA_ROOTS", (str(_REPO_ROOT / "examples"),))]

#: Where jobs (uploads, models, results, state.json) are stored. Overridable so
#: containers can point at a mounted volume (docker-compose mounts /data/jobs).
JOBS_ROOT = Path(os.environ.get("LEAKPRO_WEBAPP_JOBS_DIR") or _REPO_ROOT / "webapp_jobs")
#: Temporary files of uploads in progress, on the jobs volume.
SPOOL_DIR = JOBS_ROOT / ".tmp"
#: Reserved for runtime downloads and caches (the path endpoints refuse it); nothing writes there yet.
CACHE_DIR = Path(os.environ.get("LEAKPRO_WEBAPP_CACHE_DIR") or _REPO_ROOT / "webapp_cache")

MAX_UPLOAD_BYTES = int(float(os.environ.get("LEAKPRO_WEBAPP_MAX_UPLOAD_MB", "2048")) * 1024 * 1024)


def _int_env(name: str, default: int, minimum: int) -> int:
    """Read an integer setting, failing at startup (not at first use) if it is malformed."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from None
    if value < minimum:
        raise RuntimeError(f"{name} must be >= {minimum}, got {value}")
    return value


#: Audits LEAKPRO_WEBAPP_AUDIT_WORKERS asks to run at the same time.
AUDIT_WORKERS_REQUESTED = _int_env("LEAKPRO_WEBAPP_AUDIT_WORKERS", 1, minimum=1)

#: Audits that do run at the same time: capped to 1 until every audit runs in its own process
#: (F-20). Concurrent audits in one process share LeakPro's shadow/distillation model handlers
#: (the library refuses a second concurrent audit), sys.path, sys.modules and GPU memory.
AUDIT_WORKERS = 1


def audit_workers_warning() -> str | None:
    """Startup warning when LEAKPRO_WEBAPP_AUDIT_WORKERS asked for more audits than are allowed."""
    if AUDIT_WORKERS_REQUESTED <= AUDIT_WORKERS:
        return None
    return (f"LEAKPRO_WEBAPP_AUDIT_WORKERS={AUDIT_WORKERS_REQUESTED} is capped to {AUDIT_WORKERS}: "
            "concurrent audits are not supported until each audit runs in its own process; see F-20")

#: Trainings / audits that may wait for a worker; more submissions get 429.
MAX_QUEUED = _int_env("LEAKPRO_WEBAPP_MAX_QUEUED", 8, minimum=1)

#: Lines of each job's log kept in memory for the live log stream.
LOG_LINES = _int_env("LEAKPRO_WEBAPP_LOG_LINES", 5000, minimum=1)


def _float_env(name: str, default: float, minimum: float) -> float:
    """Read a number setting, failing at startup if it is malformed."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise RuntimeError(f"{name} must be a number, got {raw!r}") from None
    if not value >= minimum:  # also rejects NaN
        raise RuntimeError(f"{name} must be >= {minimum}, got {raw}")
    return value


#: Free disk space that uploads and server-side copies must leave on the jobs volume.
MIN_FREE_BYTES = int(_float_env("LEAKPRO_WEBAPP_MIN_FREE_GB", 5, minimum=0) * 1024 ** 3)

#: Delete jobs not updated for this many days (0 = never, the default).
JOB_TTL_DAYS = _float_env("LEAKPRO_WEBAPP_JOB_TTL_DAYS", 0, minimum=0)

#: Slack on top of MAX_UPLOAD_BYTES for the multipart framing around the file.
MULTIPART_OVERHEAD = 1024 * 1024


def _scrub_environment() -> None:
    """Remove every LEAKPRO_WEBAPP_* variable (the token among them) from this process's environment.

    Everything above has read its setting by now. Child processes (the /check subprocess, anything
    uploaded code starts) then never inherit the token. This does not cover
    ``/proc/<pid>/environ``, which keeps the values the process started with, nor code running
    inside this process (uploaded arch.py / handler.py can still read ``API_TOKEN``): only a
    sandboxed process per job fixes that (F-20).
    """
    for key in [k for k in os.environ if k.upper().startswith("LEAKPRO_WEBAPP_")]:
        del os.environ[key]


_scrub_environment()

#: The only paths served without authentication: the static SPA shell and its
#: build assets. Everything else requires the bearer token, so a route added
#: later is protected by default (fail closed).
PUBLIC_PATHS = frozenset({"/", "/index.html", "/logo.jpg"})
PUBLIC_PREFIXES = ("/assets/",)


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

def token_is_valid(presented: str | None) -> bool:
    """Constant-time comparison of a presented token against the configured one.

    Compared as bytes: ``compare_digest`` raises ``TypeError`` on non-ASCII
    *strings*, which would turn a garbage token into an unauthenticated 500.
    """
    if not presented:
        return False
    return secrets.compare_digest(presented.encode("utf-8"), API_TOKEN.encode("utf-8"))


def bearer_from_header(header: str | None) -> str | None:
    """Extract the token from an ``Authorization: Bearer <token>`` header."""
    if not header:
        return None
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "bearer":
        return None
    return value.strip() or None


def path_is_protected(path: str) -> bool:
    """True unless the path is explicitly public (the static SPA)."""
    return not (path in PUBLIC_PATHS
                or any(path.startswith(prefix) for prefix in PUBLIC_PREFIXES))


def origin_is_allowed(origin: str | None) -> bool:
    """True when a browser-supplied Origin header is absent or allowlisted.

    A missing Origin means a non-browser client (curl, tests), which the bearer
    token already gates. A present-but-unlisted Origin is a cross-site caller.
    """
    if origin is None:
        return True
    return origin in ALLOWED_ORIGINS


# ---------------------------------------------------------------------------
# Path safety
# ---------------------------------------------------------------------------

#: A single filesystem path component: no separators, no traversal, no dotfiles.
#: Matched with fullmatch — `$` under match() accepts a trailing newline.
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def safe_name(value: str, field: str = "name") -> str:
    """Validate a user-supplied string used as a single path component.

    ``model_name`` reaches ``Path`` joins that create directories and write
    files. Without this, ``model_name=/etc/cron.d`` overrides the join entirely
    (``Path('/a/b') / '/etc'`` is ``/etc``) and ``../../`` escapes upward.
    """
    if not isinstance(value, str) or not _SAFE_NAME.fullmatch(value):
        raise HTTPException(
            status_code=400,
            detail=(f"Invalid {field}: must be 1-64 characters of letters, digits, "
                    "'.', '_' or '-', and start with a letter or digit."),
        )
    return value


#: File extension of an upload, used to name the file we write.
_SAFE_SUFFIX = re.compile(r"\.[A-Za-z0-9]{1,12}")


def safe_suffix(filename: str | None) -> str:
    """Return the upload's extension, or '' if it is missing or unusual.

    The client controls ``filename``; only the extension is ever used, and only
    when it looks like a plain extension.
    """
    if not filename:
        return ""
    suffix = Path(str(filename)).suffix
    return suffix if _SAFE_SUFFIX.fullmatch(suffix) else ""


def denied_roots() -> list[Path]:
    """Directories the ``*-path`` endpoints may never read, whatever DATA_ROOTS says.

    The job store holds every job's uploads, models and results: letting one job's
    ``data-path`` point into it would read another job's data. The upload spool and the
    cache are server-internal too.
    """
    return [p.expanduser().resolve() for p in (JOBS_ROOT, SPOOL_DIR, CACHE_DIR)]


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def confine(candidate: str | Path, roots: Iterable[Path] | None = None) -> Path:
    """Resolve ``candidate`` and require it to sit inside one of ``roots``, and outside :func:`denied_roots`.

    Resolution happens before the check so symlinks and ``..`` cannot escape.
    """
    resolved = Path(candidate).expanduser().resolve()
    if any(_is_within(resolved, denied) for denied in denied_roots()):
        raise HTTPException(
            status_code=400,
            detail="Path is inside the server's job store or cache, which the path endpoints cannot read.",
        )
    for root in (roots if roots is not None else DATA_ROOTS):
        try:
            resolved.relative_to(root)
            return resolved
        except ValueError:
            continue
    raise HTTPException(
        status_code=400,
        detail="Path is outside the permitted directories for this server.",
    )


def save_upload(src: BinaryIO, dest: Path, max_bytes: int | None = None) -> int:
    """Stream an upload to ``dest``, aborting past ``max_bytes`` (default: the upload cap).

    Written to a temporary file next to ``dest`` and moved into place only when complete, so a
    failed or oversized upload leaves the previous ``dest`` untouched (F-25). This is the second
    line of defence: :class:`UploadLimitMiddleware` already stops an oversized request body while
    it is being received.
    """
    limit = MAX_UPLOAD_BYTES if max_bytes is None else max_bytes
    tmp = dest.with_name(f".{dest.name}.{secrets.token_hex(4)}.part")
    written = 0
    try:
        with open(tmp, "xb") as out:
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > limit:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds the {limit // (1024 * 1024)} MB limit.",
                    )
                out.write(chunk)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return written


def safe_copy(src: Path, dest: Path, max_bytes: int | None = None) -> int:
    """Size-capped copy of a server-side file into a job directory (atomic, like :func:`save_upload`)."""
    with open(src, "rb") as handle:
        return save_upload(handle, dest, max_bytes)


# ---------------------------------------------------------------------------
# Disk use
# ---------------------------------------------------------------------------

def _volume(path: Path) -> tuple[int, Any] | None:
    """``(device id, disk usage)`` of the volume holding ``path``, or None if it cannot be read."""
    try:
        return os.stat(path).st_dev, shutil.disk_usage(path)
    except OSError:
        return None  # not created yet: its parent volume is checked through JOBS_ROOT


def check_free_space(expected_bytes: int, paths: Iterable[Path] = (), spool_bytes: int | None = None) -> None:
    """Raise 507 unless writing ``expected_bytes`` leaves LEAKPRO_WEBAPP_MIN_FREE_GB free.

    The reserve is checked on the jobs volume and on the volumes of ``paths`` (where the bytes will be
    written). ``spool_bytes`` is for multipart uploads only, which Starlette first spools in the temp
    directory: when that is on another volume (``TMPDIR`` set), it must have room for the upload
    itself. It is not held to the reserve, which is about the jobs volume.
    """
    expected = max(0, expected_bytes)
    checked = set()
    for path in (JOBS_ROOT, *paths):
        volume = _volume(path)
        if volume is None or volume[0] in checked:
            continue
        checked.add(volume[0])
        if volume[1].free - expected < MIN_FREE_BYTES:
            raise HTTPException(
                status_code=507,
                detail=(f"Not enough free disk space on the server: this needs about "
                        f"{expected / 1024 ** 2:.0f} MB, and "
                        f"{MIN_FREE_BYTES / 1024 ** 3:g} GB must stay free (LEAKPRO_WEBAPP_MIN_FREE_GB)."),
            )
    if spool_bytes is None:
        return
    spool = _volume(Path(tempfile.gettempdir()))
    if spool is not None and spool[0] not in checked and spool[1].free < max(0, spool_bytes):
        raise HTTPException(
            status_code=507,
            detail=(f"Not enough free disk space in the server's temporary directory (TMPDIR) to receive "
                    f"this upload of about {spool_bytes / 1024 ** 2:.0f} MB."),
        )


_UPLOAD_PATH = re.compile(r"^/jobs/[^/]+/upload/")


class UploadLimitMiddleware:
    """Enforce the upload cap while the request body is being received, not after it is on disk.

    Starlette's multipart parser spools every file part to a temporary file before the endpoint
    runs, with no size limit, so a check in the endpoint comes too late. For ``POST
    /jobs/{id}/upload/...``:

    - a ``Content-Length`` above the cap (plus multipart framing) gets 413 without reading the body,
      and one that would eat into the free-space reserve gets 507;
    - otherwise the body is counted as it arrives (this covers chunked uploads without
      ``Content-Length``) and reading stops with 413 as soon as the count passes the cap.

    Added inside the authentication middleware, so unauthenticated requests get 401 first.
    """

    def __init__(self, app: Callable) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:  # noqa: D102
        if scope["type"] != "http" or scope["method"] != "POST" or not _UPLOAD_PATH.match(scope["path"]):
            await self.app(scope, receive, send)
            return
        limit = MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD
        length_header = dict(scope.get("headers") or []).get(b"content-length")
        try:
            length = int(length_header) if length_header is not None else None
        except ValueError:
            length = None
        try:
            if length is not None and length > limit:
                raise _too_large()
            # The body is spooled in the temp directory first, then copied into the job directory.
            check_free_space(length or 0, spool_bytes=length or 0)
        except HTTPException as e:
            from starlette.responses import JSONResponse  # noqa: PLC0415

            await JSONResponse({"detail": e.detail}, status_code=e.status_code)(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> dict:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    # Raised inside the body parser, before the endpoint runs; FastAPI turns it into
                    # the 413 response. Nothing more of the body is read.
                    raise _too_large()
            return message

        await self.app(scope, limited_receive, send)


def _too_large() -> HTTPException:
    return HTTPException(status_code=413,
                         detail=f"Upload exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")


# ---------------------------------------------------------------------------
# Error hygiene
# ---------------------------------------------------------------------------
# Every client-visible error goes through these helpers (defined in errors.py,
# which has no import-time side effects so the /check subprocess can use it):
#
# - client_error(exc, context, job_dir): "<context>: <Type>: <message> (error id <id>)",
#   with paths in the job directory made relative and every other absolute path
#   replaced by "<server path>". The full traceback is logged server-side with the id.
# - user_code_traceback(exc, job_dir, context): only the traceback frames inside the
#   job directory (the operator's own arch.py / handler.py), for debugging uploads.
# - redact_paths(text, job_dir): the path cleaning alone, for messages we wrote.
from .errors import client_error, redact_paths, user_code_traceback  # noqa: E402, F401


def startup_banner(host: str | None = None) -> str:
    """Human-readable security posture, printed once at startup."""
    lines = [
        "LeakPro webapp backend — security posture",
        "  auth      : bearer token required (fail closed; only the SPA is public)",
        f"  origins   : {', '.join(ALLOWED_ORIGINS)}",
        f"  data roots: {', '.join(str(p) for p in DATA_ROOTS)}",
        f"  max upload: {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
        f"  workers   : 1 training, {AUDIT_WORKERS} audit; up to {MAX_QUEUED} waiting each",
    ]
    if audit_workers_warning():
        lines.append(f"              ({audit_workers_warning()})")
    if host:
        lines.append(f"  bind host : {host}")
    if TOKEN_WAS_GENERATED:
        lines += [
            "",
            "  No LEAKPRO_WEBAPP_TOKEN_FILE or LEAKPRO_WEBAPP_TOKEN set — generated one for this run:",
            f"      {API_TOKEN}",
            "  Paste it into the web UI when prompted. It changes on every restart (the UI then gets",
            "  401 until you paste the new one): pin it with LEAKPRO_WEBAPP_TOKEN_FILE (preferred, e.g.",
            "  docker-compose.secret.yml) or LEAKPRO_WEBAPP_TOKEN.",
        ]
    lines += [
        "",
        "  One token = one operator = every job: anyone holding the token can read,",
        "  modify, run and delete all jobs, including their uploaded code. There is",
        "  no per-user separation; do not share the token.",
        "",
        "  This backend executes user-supplied Python (arch.py, handler.py) by",
        "  design. Datasets (.npz/.npy/CSV/JSON/Parquet), weights (weights_only)",
        "  and metadata (JSON) never run code on load. Do NOT expose this port",
        "  to an untrusted network. See leakpro/webapp/SECURITY.md.",
    ]
    return "\n".join(lines)
