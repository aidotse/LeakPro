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
pip install -e ".[webapp]"

# Backend on loopback. Pin a token, or one is generated and printed at startup.
export LEAKPRO_WEBAPP_TOKEN="$(python -c 'import secrets;print(secrets.token_urlsafe(32))')"
uvicorn leakpro.webapp.backend.main:app --host 127.0.0.1 --port 8000

# Frontend dev server (proxies /jobs to the backend)
cd leakpro/webapp/frontend && npm ci && npm run dev    # http://localhost:5173
```

The UI asks for the token once and keeps it in the browser's `localStorage`.

### Docker Compose

```bash
cd leakpro/webapp
LEAKPRO_WEBAPP_TOKEN=... docker compose up --build    # UI on http://127.0.0.1:5173
```

Both services are published on `127.0.0.1` only.

## Configuration

All settings are environment variables read when the backend starts.

| Variable | Default | Meaning |
|---|---|---|
| `LEAKPRO_WEBAPP_TOKEN` | generated, printed at startup | Bearer token for every API request. |
| `LEAKPRO_WEBAPP_ORIGINS` | `localhost`/`127.0.0.1` on ports 5173 and 8000 | Comma-separated CORS and WebSocket origin allowlist. |
| `LEAKPRO_WEBAPP_DATA_ROOTS` | `<repo>/examples` | Comma-separated directories the server-side `*-path` endpoints ("path on the server" in the UI) may read from. The jobs directory, the upload spool and the cache directory are always refused, even inside a data root. |
| `LEAKPRO_WEBAPP_JOBS_DIR` | `<repo>/webapp_jobs` | Where jobs (uploads, models, results) are stored. |
| `LEAKPRO_WEBAPP_CACHE_DIR` | `<repo>/webapp_cache` | Reserved for runtime downloads and caches; the path endpoints always refuse it. Nothing is written there yet (the built-in CIFAR-10 fallback still downloads into `examples/mia/cifar/data`). |
| `LEAKPRO_WEBAPP_LOG_LINES` | `5000` | Lines of each job's log kept in memory for the live log view. |
| `LEAKPRO_WEBAPP_MAX_UPLOAD_MB` | `2048` | Per-file upload cap, enforced while the upload is received (`413`). |
| `LEAKPRO_WEBAPP_MIN_FREE_GB` | `5` | Free disk space that uploads and server-side copies must leave on the jobs volume; otherwise `507`. A `TMPDIR` on another volume only needs room for the upload being received. |
| `LEAKPRO_WEBAPP_JOB_TTL_DAYS` | `0` (off) | Delete jobs that have not changed for this many days. Checked at startup and then hourly; queued or running jobs are kept. Each deletion is logged. |
| `LEAKPRO_WEBAPP_AUDIT_WORKERS` | `1` | Audits that may run at the same time. **Values above 1 are unsafe** for now: concurrent audits share one Python process (`sys.path`, `sys.modules`, GPU memory). |
| `LEAKPRO_WEBAPP_MAX_QUEUED` | `8` | Trainings, and separately audits, that may wait for a worker. Further `/train` or `/start` calls get `429`. |

## Jobs, queues and cancelling

Training and audits have separate workers. One model trains at a time; up to
`LEAKPRO_WEBAPP_AUDIT_WORKERS` audits run at once. Work that is waiting for a worker is shown as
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
