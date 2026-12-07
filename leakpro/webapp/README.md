# LeakPro webapp

A browser UI for running LeakPro membership-inference audits: upload or point at a dataset, upload
or train target models, pick attacks, run the audit and compare the results.

It is **tooling for one trusted operator**, not a multi-user service. Read
[SECURITY.md](SECURITY.md) before running it anywhere but your own machine.

## Trust model: one token = one operator = every job

There are no user accounts and no per-job permissions. Anyone holding the token can list, read,
modify, run and delete **every** job on the backend, including the Python code uploaded to it
(`arch.py`, `handler.py`), which runs inside the backend process. Do not share the token. If several
people need to be kept apart, run one backend (with its own token and jobs directory) per person.

## Running it

### Local (development)

```bash
pip install -e ".[mia,webapp]"

# Backend on loopback. Pin a token, or one is generated and printed at startup.
export LEAKPRO_WEBAPP_TOKEN="$(python -c 'import secrets;print(secrets.token_urlsafe(32))')"
uvicorn leakpro.webapp.backend.main:app --host 127.0.0.1 --port 8000

# Frontend dev server (proxies /jobs to the backend)
cd leakpro/webapp/frontend && npm ci && npm run dev    # http://localhost:5173
```

The UI asks for the token once and keeps it in the browser's `localStorage`.

### Docker Compose

Run it with the token in a file, passed to the backend as a Docker secret by
`docker-compose.secret.yml` (which points `LEAKPRO_WEBAPP_TOKEN_FILE` at it):

```bash
cd leakpro/webapp
mkdir -p secrets && chmod 700 secrets
python -c 'import secrets; print(secrets.token_urlsafe(32))' > secrets/webapp_token
chmod 644 secrets/webapp_token   # readable by the container user (uid 10001); the 700 dir keeps others out
docker compose -f docker-compose.yml -f docker-compose.secret.yml up --build   # UI on http://127.0.0.1:5173
```

Paste the contents of `secrets/webapp_token` into the UI when it asks. `secrets/` is excluded from
git and from the image build. Both services are published on `127.0.0.1` only.

**Without a token file** (`docker compose up --build`, a quick try), the backend generates a token
and prints it to `docker compose logs backend`. That token changes **every time the container
restarts**, including the automatic restart after the memory limit stops it, and the UI then gets
`401` until you paste the new one. Setting `LEAKPRO_WEBAPP_TOKEN` pins it, but an environment
variable shows up in `docker inspect`; prefer the token file.

**Plain `docker run`.** Publish the port on loopback: `-p 127.0.0.1:8000:8000`. With
`-p 8000:8000` Docker listens on every interface of the host. Also pass `--init` (compose sets
`init: true`), so processes left behind by a killed compatibility check are reaped instead of
piling up as zombies.

**What the container hardening does.** The backend runs as the unprivileged user `leakpro` (uid
10001). The code in `/app` belongs to root and the root filesystem is read-only, so uploaded code
cannot modify the backend; only the jobs volume (`/data/jobs`), the cache volume (`/data/cache`),
`/tmp` and Docker's `/dev/shm` are writable. `PYTHONNOUSERSITE=1` stops Python from loading
packages or `.pth` files from the user site directory under `HOME` (which is on the writable cache
volume), so code planted there does not run in later processes. At startup the backend checks that
the jobs and cache folders are writable and stops with a pointer to the fix below if they are not.
Compose also runs an init process as PID 1 (`init: true`), drops all
capabilities, sets `no-new-privileges` and limits processes and threads (`LEAKPRO_WEBAPP_PIDS_LIMIT`,
default `4096`) and memory (`LEAKPRO_WEBAPP_MEM_LIMIT`, default `16g`). The process limit counts
threads: PyTorch starts about one thread per CPU core for every thread that trains or audits, so
raise it on hosts with many cores if jobs fail with "can't start new thread". The image has a health
check and installs only the production dependencies (`.[mia,webapp]`).

**What it does not do.** Uploaded `arch.py` / `handler.py` still run inside the backend process,
so they can read the token and every job, and they have network access. Isolating them needs one
sandboxed process per job, which is not built yet (see [SECURITY.md](SECURITY.md)).

**Upgrading an existing deployment.** Earlier images ran as root, so an existing `leakpro_jobs`
volume holds root-owned files the new user cannot write. Give them to uid 10001 once (the service
drops all capabilities, so the one-off container adds back only `CHOWN`):

```bash
docker compose run --rm --user root --cap-add CHOWN --entrypoint chown backend -R 10001:10001 /data/jobs
```

The built-in CIFAR-10 dataset (used when a job has no dataset) is now downloaded into the cache
directory (`<cache dir>/cifar`). A complete copy that earlier versions downloaded to
`examples/mia/cifar/data` is still used, read-only, if it is there; an incomplete one is skipped and
the dataset is downloaded into the cache directory instead.

**Compatibility check and credentials.** `/check` runs `arch.py` without the backend's credential-
like environment variables (see [SECURITY.md](SECURITY.md)), while training and audits run with
them. An `arch.py` that needs one while it is imported, for example `HF_TOKEN` to download gated
weights, fails the check even though it would train; load such weights in the model's methods, not
at import time, or skip the check.

## Configuration

All settings are environment variables read when the backend starts. Once read, every
`LEAKPRO_WEBAPP_*` variable is removed from the backend's environment, so processes it starts (such
as the compatibility check) never inherit the token. The image sets `LEAKPRO_WEBAPP_JOBS_DIR=/data/jobs`,
`LEAKPRO_WEBAPP_CACHE_DIR=/data/cache` and `LEAKPRO_WEBAPP_DATA_ROOTS=/app/examples`.

| Variable | Default | Meaning |
|---|---|---|
| `LEAKPRO_WEBAPP_TOKEN_FILE` | unset | File holding the bearer token (e.g. a Docker secret); takes precedence over `LEAKPRO_WEBAPP_TOKEN`. A missing, unreadable or empty file stops the backend at startup. |
| `LEAKPRO_WEBAPP_TOKEN` | generated, printed at startup | Bearer token for every API request. Visible in `docker inspect` and process listings; prefer the token file. |
| `LEAKPRO_WEBAPP_ORIGINS` | `localhost`/`127.0.0.1` on ports 5173 and 8000 | Comma-separated CORS and WebSocket origin allowlist. |
| `LEAKPRO_WEBAPP_DATA_ROOTS` | `<repo>/examples` | Comma-separated directories the server-side `*-path` endpoints ("path on the server" in the UI) may read from. The jobs directory, the upload spool and the cache directory are always refused, even inside a data root. |
| `LEAKPRO_WEBAPP_JOBS_DIR` | `<repo>/webapp_jobs` | Where jobs (uploads, models, results) are stored. |
| `LEAKPRO_WEBAPP_CACHE_DIR` | `<repo>/webapp_cache` (`/data/cache` in the image) | Runtime downloads and caches, kept out of the source tree; the path endpoints always refuse it. The built-in CIFAR-10 dataset is downloaded to `cifar/` here, unless a complete copy already exists in `examples/mia/cifar/data`. |
| `LEAKPRO_WEBAPP_LOG_LINES` | `5000` | Lines of each job's log kept in memory for the live log view. |
| `LEAKPRO_WEBAPP_MAX_UPLOAD_MB` | `2048` | Per-file upload cap, enforced while the upload is received (`413`). |
| `LEAKPRO_WEBAPP_MIN_FREE_GB` | `5` | Free disk space that uploads and server-side copies must leave on the jobs volume; otherwise `507`. A `TMPDIR` on another volume only needs room for the upload being received. |
| `LEAKPRO_WEBAPP_JOB_TTL_DAYS` | `0` (off) | Delete jobs that have not changed for this many days. Checked at startup and then hourly; queued or running jobs are kept. Each deletion is logged. |
| `LEAKPRO_WEBAPP_AUDIT_WORKERS` | `1` | Audits that may run at the same time. **Values above 1 are currently capped to 1**, with a startup warning: audits in one Python process share LeakPro's shadow-model handlers, `sys.path`, `sys.modules` and GPU memory, so LeakPro refuses a second concurrent audit (`RuntimeError`) and that job would fail. The cap goes away once each audit runs in its own process. |
| `LEAKPRO_WEBAPP_MAX_QUEUED` | `8` | Trainings, and separately audits, that may wait for a worker. Further `/train` or `/start` calls get `429`. |

## Jobs, queues and cancelling

Training and audits have separate workers. One model trains at a time, and one audit runs at a
time (see `LEAKPRO_WEBAPP_AUDIT_WORKERS`). Work that is waiting for a worker is shown as
**queued**, with its position, and can be cancelled from the UI (or
`POST /jobs/{id}/cancel` for an audit, `POST /jobs/{id}/models/{name}/cancel` for a training).
A cancelled audit goes back to `pending`; a cancelled training is marked as failed.

A job or training that has **started cannot be stopped** (the API answers `409`): it runs in a
thread of the backend process, and Python cannot kill a thread. Restart the backend to stop it;
on restart, running jobs are marked failed and queued audits go back to `pending`.

## Storage and deleting jobs

Each job keeps its uploads, models and results in its own directory under `LEAKPRO_WEBAPP_JOBS_DIR`.
Delete a job from the results page (the delete icon next to a session in *Compare Sessions*, which
lists every job, finished or not) or with `DELETE /jobs/{id}`; this removes the directory for good. A job whose audit or training is
queued or running cannot be deleted (`409`). Set `LEAKPRO_WEBAPP_JOB_TTL_DAYS` to delete old jobs
automatically.

Uploads in progress are spooled in `<jobs dir>/.tmp` (unless `TMPDIR` is set), so they count
against the same disk and the same free-space reserve. If `TMPDIR` points to another volume, an
upload is refused (`507`) only when that volume has no room for it; the reserve applies to the jobs
volume. Re-uploading a file replaces the old one
only once the new upload is complete; a failed or oversized upload leaves the old file in place.

## Live logs

What a job prints, and what LeakPro logs while running it, goes to that job's own log (and, for
training, to the model's `train.log`), even while another job runs. Every browser tab on a job gets
every line, and a tab that connects later first gets the last `LEAKPRO_WEBAPP_LOG_LINES` lines.

Before this release the default `LEAKPRO_WEBAPP_DATA_ROOTS` was the whole repository. If you point
the UI at server paths outside `examples/`, set the variable to include them.
