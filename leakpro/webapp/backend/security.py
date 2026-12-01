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

``LEAKPRO_WEBAPP_TOKEN``
    Bearer token required on every API request. If unset, a random token is
    generated at startup and printed to the server log.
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
    Runtime downloads and caches, kept out of the source tree. Default
    ``<repo>/webapp_cache``.
``LEAKPRO_WEBAPP_LOG_LINES``
    Lines of each job's log kept in memory for the live log stream (integer
    >= 1). Default 5000. A client that falls further behind is told how many
    lines it missed.
``LEAKPRO_WEBAPP_MAX_UPLOAD_MB``
    Per-file upload cap in megabytes. Default 2048.
``LEAKPRO_WEBAPP_AUDIT_WORKERS``
    Audits that may run at the same time (integer >= 1). Default 1. Training
    always runs one model at a time, in its own worker, so it never blocks
    audits. **Values above 1 are unsafe** until each job runs in its own
    process (F-20): concurrent audits share ``sys.path``/``sys.modules`` and
    GPU memory.
``LEAKPRO_WEBAPP_MAX_QUEUED``
    Trainings, and separately audits, that may wait for a worker (integer
    >= 1). Default 8. Further ``/train`` or ``/start`` calls get 429. A
    waiting job can be cancelled; a running one cannot (F-20).
"""

from __future__ import annotations

import os
import re
import secrets
from pathlib import Path
from typing import BinaryIO, Iterable

from fastapi import HTTPException

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).parents[3]

#: True when no token was configured and we generated one for this process.
TOKEN_WAS_GENERATED = not os.environ.get("LEAKPRO_WEBAPP_TOKEN")

#: Bearer token required by every API request.
API_TOKEN = os.environ.get("LEAKPRO_WEBAPP_TOKEN") or secrets.token_urlsafe(32)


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
#: Runtime downloads and caches, kept out of the source tree.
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


#: Audits that may run at the same time. Values above 1 are unsafe until every
#: job runs in its own process (F-20): concurrent audits share sys.path,
#: sys.modules and GPU memory.
AUDIT_WORKERS = _int_env("LEAKPRO_WEBAPP_AUDIT_WORKERS", 1, minimum=1)

#: Trainings / audits that may wait for a worker; more submissions get 429.
MAX_QUEUED = _int_env("LEAKPRO_WEBAPP_MAX_QUEUED", 8, minimum=1)

#: Lines of each job's log kept in memory for the live log stream.
LOG_LINES = _int_env("LEAKPRO_WEBAPP_LOG_LINES", 5000, minimum=1)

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


def save_upload(src: BinaryIO, dest: Path, max_bytes: int = MAX_UPLOAD_BYTES) -> int:
    """Stream an upload to ``dest``, aborting past ``max_bytes``.

    Replaces bare ``shutil.copyfileobj``, which lets an unauthenticated caller
    fill the server's disk.
    """
    written = 0
    try:
        with open(dest, "wb") as out:
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds the {max_bytes // (1024 * 1024)} MB limit.",
                    )
                out.write(chunk)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    return written


def safe_copy(src: Path, dest: Path, max_bytes: int = MAX_UPLOAD_BYTES) -> int:
    """Size-capped copy of a server-side file into a job directory."""
    with open(src, "rb") as handle:
        return save_upload(handle, dest, max_bytes)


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
    if host:
        lines.append(f"  bind host : {host}")
    if TOKEN_WAS_GENERATED:
        lines += [
            "",
            "  No LEAKPRO_WEBAPP_TOKEN set — generated one for this run:",
            f"      {API_TOKEN}",
            "  Paste it into the web UI when prompted, or set the variable to pin it.",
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
