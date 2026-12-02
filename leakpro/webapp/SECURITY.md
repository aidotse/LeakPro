# LeakPro webapp — security model

## What this backend is

The webapp is **demo tooling for a trusted operator auditing their own model.**
It is not a multi-tenant service and must not be deployed as one.

To audit a model, the backend has to do one thing that is arbitrary code
execution by design: **execute user-supplied Python** (`arch.py`, `handler.py`,
`dataset_handler.py`). The compatibility check and the audit run the operator's
own model code.

That cannot be removed without removing the product, so the security boundary
is **who can reach it**. Everything below exists to keep it reachable only by an
authenticated local operator.

Loading *files* is not code execution: datasets, weights and metadata are read
in formats that cannot run code (see below). Nothing in the backend uses
`pickle`, joblib's `load`/`dump`, or `torch.load` without `weights_only=True`.

## Controls

| Control | Default | Override |
|---|---|---|
| Bearer token on every `/jobs` route | generated per run, printed at startup | `LEAKPRO_WEBAPP_TOKEN_FILE` (preferred, e.g. a Docker secret) or `LEAKPRO_WEBAPP_TOKEN` |
| `LEAKPRO_WEBAPP_*` removed from the environment after startup; the `/check` subprocess's environment has no credential-like variables, and its whole process group is killed (not a sandbox: see below) | always | none |
| Container: non-root user, read-only code and root filesystem, init process, no capabilities, `no-new-privileges`, process/thread and memory limits | `docker-compose.yml` | `LEAKPRO_WEBAPP_PIDS_LIMIT` (default 4096), `LEAKPRO_WEBAPP_MEM_LIMIT` |
| CORS + WebSocket origin allowlist | `localhost:5173`, `localhost:8000` | `LEAKPRO_WEBAPP_ORIGINS` |
| Server-side path endpoints confined | `<repo>/examples`; the job store, upload spool and cache are always refused | `LEAKPRO_WEBAPP_DATA_ROOTS` |
| Upload size cap, enforced while the body is received (after authentication) | 2048 MB | `LEAKPRO_WEBAPP_MAX_UPLOAD_MB` |
| Free disk space kept by uploads and copies (`507` otherwise) | 5 GB | `LEAKPRO_WEBAPP_MIN_FREE_GB` |
| Automatic deletion of old jobs | off | `LEAKPRO_WEBAPP_JOB_TTL_DAYS` |
| Concurrent audits | 1 (larger values are capped to 1 with a startup warning until each audit runs in its own process: audits in one process share LeakPro's shadow-model state) | `LEAKPRO_WEBAPP_AUDIT_WORKERS` |
| Waiting trainings / audits | 8 each, then `429` | `LEAKPRO_WEBAPP_MAX_QUEUED` |
| Docker port binding | `127.0.0.1` only | `docker-compose.yml` |

All settings are described in [README.md](README.md#configuration).

Uploads: the size cap is checked while the request body arrives (and from
`Content-Length` before it arrives), so an oversized upload is stopped before
it is spooled to disk; the authentication check runs before that, so an
unauthenticated client gets `401` without the server storing anything. The
bundled nginx streams `/jobs` request bodies to the backend
(`proxy_request_buffering off`) instead of buffering them first. Multipart
spool files live on the jobs volume, and every upload or server-side copy must
leave `LEAKPRO_WEBAPP_MIN_FREE_GB` free. Jobs can be deleted
(`DELETE /jobs/{id}`, or automatically after `LEAKPRO_WEBAPP_JOB_TTL_DAYS`).

Training and audits run in separate worker pools, so queued trainings cannot
keep an audit from starting. Waiting work can be cancelled; work that has
started cannot, because it runs in a thread of the backend process (stopping
it needs one process per job, which is not built yet).

`model_name` and `TrainParams.name` are validated as single path components
(`security.safe_name`) because they are joined into filesystem paths that create
directories and write files. `Path("/a/b") / "/etc"` is `/etc`, so an
unvalidated name is an arbitrary-write primitive, not just a traversal.

The WebSocket log stream takes its token as a query parameter, because browsers
cannot set an `Authorization` header on a WebSocket. WebSockets are exempt from
CORS, so the origin is checked explicitly before `accept()`.

## Error messages

Errors returned to the client (HTTP `detail`, `/check`, `/status`, `/results`,
`/risk`, the WebSocket log stream) never contain a full traceback or a server
path. They have the form `<context>: <ExceptionType>: <message> (error id <id>)`:

- paths inside the job directory are shown relative to it (`models/m1/arch.py`);
- every other absolute path (including `site-packages`) becomes `<server path>`;
- the message is one line, at most 500 characters.

Failures inside uploaded code (`arch.py`, `handler.py`, `dataset_handler.py`)
also show the traceback frames from those files only, with relative paths, so
you can debug your own code. The full traceback is written to the server log
(logger `leakpro.webapp`) and, for training, to the model's `train.log`, under
the same error id as the message the UI shows.

## Running it safely

```bash
# Pin a token (otherwise one is generated and printed to the log)
export LEAKPRO_WEBAPP_TOKEN="$(python -c 'import secrets;print(secrets.token_urlsafe(32))')"

# Bind to loopback. Do NOT use --host 0.0.0.0 on a shared or public machine.
uvicorn leakpro.webapp.backend.main:app --host 127.0.0.1 --port 8000
```

The UI prompts for the token once and stores it in `localStorage`.

In Docker, use `docker-compose.yml` (ports published on `127.0.0.1`), ideally
with `docker-compose.secret.yml` so the token is a Docker secret rather than an
environment variable that `docker inspect` shows (see the README). With plain
`docker run`, publish the port as `-p 127.0.0.1:8000:8000`: `-p 8000:8000`
listens on every interface of the host.

### What the container hardening covers, and what it does not

The image runs the backend as an unprivileged user (uid 10001) with the code in
`/app` root-owned; compose makes the root filesystem read-only, runs an init
process that reaps orphaned processes, drops all capabilities, sets
`no-new-privileges` and limits processes (threads included) and memory. Only
`/data/jobs`, `/data/cache`, `/tmp` and Docker's `/dev/shm` are writable, and
`PYTHONNOUSERSITE=1` keeps Python from running packages or `.pth` files from the
user site directory under `HOME` (on the cache volume). So code uploaded for an
audit cannot rewrite the backend, plant code that runs in later Python
processes, persist in the image, or use root inside the container.

It still runs **inside the backend process**, with network access: it can read
the token (`security.API_TOKEN`) and every job. The `/check` endpoint runs
`arch.py` in a separate process whose *environment* has no token or other
credential-like variables (names containing `TOKEN`, `SECRET`, `PASSWORD`,
`CREDENTIAL`, `AUTH`, `API_KEY`, ending in `_KEY`, `_PAT`, `_URL`, `_URI`,
`_PASS`, `_PWD`, ..., and proxy settings that embed a password) and kills the
whole process group after 60 s. That is not a sandbox either: the filter is a
denylist, so a secret under an unusual name still gets through, and the check
runs as the same user, so it can read whatever the backend can, including the
token file (`chmod 644` so that user can read it), `/proc/<backend pid>/environ`
and every job. Because the check has fewer credentials than training and audits,
an `arch.py` that needs one at import time (e.g. `HF_TOKEN` for gated weights)
fails the check but trains.

`LEAKPRO_WEBAPP_*` variables are removed from the environment at startup, but
`/proc/<pid>/environ` keeps the values the process started with. A token file
keeps the token out of `docker inspect`, process listings and that environment
dump; it does not hide it from code running as the backend's user, which can
read the file. Real isolation needs one sandboxed, network-less process per job
with access to its own job only (F-20).

## Trust model: one token = one operator = every job

There are no users and no per-job permissions. The token is the only
credential, and whoever holds it can list, read, modify, run and delete
**every** job on the backend: its datasets, models, results and uploaded code.
Jobs are not isolated from each other: uploaded code runs inside the backend
process and can reach every job and the token. Giving one job to someone
means giving them all of them. If people need to be kept apart, run one backend
(own token, own `LEAKPRO_WEBAPP_JOBS_DIR`) per person.

Real isolation between jobs needs each job's uploaded code to run in its own
sandboxed process without the token and with access to its own job only. That
is not built yet (red-team finding F-20). What the backend does enforce today:

- the server-side path endpoints never read the job store, so one job cannot
  be pointed at another job's files (`LEAKPRO_WEBAPP_DATA_ROOTS` defaults to
  `<repo>/examples`, not the whole repository);
- each job's live log only contains that job's output, and every client on a
  job sees all of it. Every line is path-redacted as it is written (paths in
  the job directory become relative, others `<server path>`), including log
  messages from LeakPro core.

## What is deliberately still possible

An **authenticated** operator can upload Python (`arch.py`, `handler.py`,
`dataset_handler.py`) that runs as the server process. That is the tool working as intended. It also means:

- Do not hand the token to anyone you would not give a shell to.
- Do not run this on a shared machine, a jump host, or anything internet-facing.

## Untrusted model and dataset files

Authentication decides *who* may call the server. It does nothing about *what*
a file does when loaded — and auditing a model you did not train (a model-zoo
or Kaggle download, a vendor's checkpoint) is a core LeakPro use case, so "only
upload trusted files" is not an answer on its own.

- **Datasets**: `.npz` (a LeakPro population, or `data` + `targets` entries),
  `.npy`, Parquet, CSV, JSON or JSONL. They are read with
  `np.load(..., allow_pickle=False)` or pandas and converted at the upload
  boundary into `data_converted.npz`, a LeakPro population written by
  `leakpro.utils.safe_io.save_population`. Every later step (training, the
  compatibility check, the audit worker) reads that file with
  `load_population`; the sample endpoints memory-map the one requested row
  with `read_population_rows`, which refuses object arrays the same way.
  Object arrays are rejected. Pickled datasets (`.pkl`)
  are refused with a 400; `MIGRATING_FROM_PICKLE.md` explains how to convert a
  file you created yourself.
- **Weights** (`target_model.pt`): loaded only with
  `torch.load(..., weights_only=True)`, which admits tensors and builtin
  containers. A file holding a pickled `nn.Module` or any other object is
  rejected, never unpickled; there is no fallback. Upload a state dict
  (`torch.save(model.state_dict(), path)`). LeakPro requires torch >= 2.6
  (CVE-2025-32434 affected `weights_only=True` before that).
- **Metadata** (`model_metadata.json`) and the DP-SGD config
  (`dpsgd_config.json`): plain JSON, validated with
  `MIAMetaDataSchema.model_validate_json`. The `/check` endpoint reads the
  same JSON in the server process, which is now harmless.
- **Architecture / handler code** (`arch.py`, `handler.py`,
  `dataset_handler.py`): always executes — that is its purpose. Never upload
  third-party Python you have not read.

The WebSocket log stream authenticates via a `?token=` query parameter (browsers
cannot set headers on a WebSocket), so the token can appear in server access
logs for that one route. HTTP routes accept the token only in the
`Authorization` header for exactly this reason.

## Reporting a vulnerability

Open a GitHub Security Advisory on `aidotse/LeakPro`, or contact the
maintainers directly. Please allow time to patch before public disclosure.
