"""LeakPro webapp — FastAPI backend."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import os
import shutil
import tempfile
import threading
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.exception_handlers import http_exception_handler
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from leakpro.schemas import EvalOutput, TrainingOutput

# ---------------------------------------------------------------------------
# Default train / eval — used when no custom handler.py is uploaded
# ---------------------------------------------------------------------------

def _default_train(loader, model, criterion, optimizer, epochs,
                   dpsgd_metadata_path=None, virtual_batch_size=16, binary=False):
    """Built-in training loop. Pass dpsgd_metadata_path (a dpsgd_config.json) to activate DP-SGD."""
    import json, os
    import torch
    from tqdm import tqdm

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if dpsgd_metadata_path:
        from opacus import PrivacyEngine
        from opacus.accountants.utils import get_noise_multiplier
        from opacus.utils.batch_memory_manager import BatchMemoryManager
        from opacus.validators import ModuleValidator

        errors = ModuleValidator.validate(model, strict=False)
        if errors:
            model = ModuleValidator.fix(model)
            opt_cls = optimizer.__class__
            opt_cfg = {k: v for group in optimizer.param_groups
                       for k, v in group.items() if k != "params"}
            optimizer = opt_cls(model.parameters(), **opt_cfg)

        for module in model.modules():
            if hasattr(module, "inplace") and isinstance(module.inplace, bool):
                module.inplace = False

        # ModuleValidator.fix() replaces BatchNorm but leaves ResNet's skip-connection
        # `out += identity` in-place, which Opacus's backward hooks forbid.
        # Patch every BasicBlock/Bottleneck to use `out = out + identity` instead.
        try:
            import types as _types
            from torchvision.models.resnet import BasicBlock as _BB, Bottleneck as _BN
            def _bb_fwd(self, x):
                identity = x
                out = self.conv1(x); out = self.bn1(out); out = self.relu(out)
                out = self.conv2(out); out = self.bn2(out)
                if self.downsample is not None: identity = self.downsample(x)
                return self.relu(out + identity)
            def _bn_fwd(self, x):
                identity = x
                out = self.conv1(x); out = self.bn1(out); out = self.relu(out)
                out = self.conv2(out); out = self.bn2(out); out = self.relu(out)
                out = self.conv3(out); out = self.bn3(out)
                if self.downsample is not None: identity = self.downsample(x)
                return self.relu(out + identity)
            for _m in model.modules():
                if isinstance(_m, _BB):
                    _m.forward = _types.MethodType(_bb_fwd, _m)
                elif isinstance(_m, _BN):
                    _m.forward = _types.MethodType(_bn_fwd, _m)
        except ImportError:
            pass

        if not os.path.exists(dpsgd_metadata_path):
            raise FileNotFoundError(f"DP-SGD config not found: {dpsgd_metadata_path}")
        with open(dpsgd_metadata_path, encoding="utf-8") as f:
            cfg = json.load(f)

        sample_rate = 1 / len(loader)
        _accountant = cfg.get("accountant", "prv")
        noise_multiplier = get_noise_multiplier(
            target_epsilon=cfg["target_epsilon"],
            target_delta=cfg["target_delta"],
            sample_rate=sample_rate,
            epochs=cfg["epochs"],
            epsilon_tolerance=cfg.get("epsilon_tolerance", 0.01),
            accountant=_accountant,
            eps_error=cfg.get("eps_error", 0.01),
        )
        privacy_engine = PrivacyEngine(accountant=_accountant)
        model, optimizer, loader = privacy_engine.make_private(
            module=model, optimizer=optimizer, data_loader=loader,
            noise_multiplier=noise_multiplier, max_grad_norm=cfg["max_grad_norm"],
        )

        model.to(dev)
        accuracy_history, loss_history = [], []
        with BatchMemoryManager(data_loader=loader,
                                max_physical_batch_size=virtual_batch_size,
                                optimizer=optimizer) as mem_loader:
            for epoch in range(epochs):
                model.train()
                train_loss, train_acc = 0.0, 0.0
                for inputs, labels in tqdm(mem_loader, desc=f"Epoch {epoch+1}/{epochs}"):
                    labels = labels.float().view(-1) if binary else labels.long().view(-1)
                    inputs, labels = inputs.to(dev), labels.to(dev)
                    optimizer.zero_grad()
                    outputs = model(inputs)
                    if binary: outputs = outputs.squeeze(1)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    preds = (outputs.sigmoid() > 0.5).float() if binary else outputs.argmax(1).float()
                    train_acc += preds.eq(labels).sum().item()
                    train_loss += loss.item() * labels.size(0)
                n = len(mem_loader.dataset)
                accuracy_history.append(train_acc / n)
                loss_history.append(train_loss / n)

        model.to("cpu")
        if hasattr(model, "_module"):
            model = model._module

    else:
        model.to(dev)
        accuracy_history, loss_history = [], []
        for epoch in range(epochs):
            model.train()
            train_loss, train_acc, total = 0.0, 0.0, 0
            for inputs, labels in tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}"):
                labels = labels.float().view(-1) if binary else labels.long().view(-1)
                inputs, labels = inputs.to(dev), labels.to(dev)
                optimizer.zero_grad()
                outputs = model(inputs)
                if binary: outputs = outputs.squeeze(1)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                preds = (outputs.sigmoid() > 0.5).float() if binary else outputs.argmax(1).float()
                train_acc += preds.eq(labels).sum().item()
                train_loss += loss.item() * labels.size(0)
                total += labels.size(0)
            accuracy_history.append(train_acc / total)
            loss_history.append(train_loss / total)
        model.to("cpu")

    metrics = EvalOutput(
        accuracy=accuracy_history[-1] if accuracy_history else 0.0,
        loss=loss_history[-1] if loss_history else 0.0,
        extra={"accuracy_history": accuracy_history, "loss_history": loss_history},
    )
    return TrainingOutput(model=model, metrics=metrics)


def _default_eval(loader, model, criterion, binary=False):
    """Built-in eval loop."""
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    model.eval()
    loss, acc, total = 0.0, 0.0, 0
    with torch.no_grad():
        for data, target in loader:
            target = target.float().view(-1).to(dev) if binary else target.long().view(-1).to(dev)
            data = data.to(dev)
            output = model(data)
            if binary: output = output.squeeze(1)
            loss += criterion(output, target).item() * target.size(0)
            preds = (output.sigmoid() > 0.5).float() if binary else output.argmax(1).float()
            acc += preds.eq(target).sum().item()
            total += target.size(0)
    model.to("cpu")
    return EvalOutput(accuracy=acc / total if total else 0.0, loss=loss / total if total else 0.0)


# ---------------------------------------------------------------------------
# Preset architecture files written to disk when a preset is selected
# ---------------------------------------------------------------------------

_PRESET_ARCH_IMAGE = '''\
"""Preset architecture — ResNet-18 trained from scratch for any image dataset."""
import torch.nn as nn
import torchvision.models as models


class ResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.num_classes = num_classes
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)
'''

_PRESET_ARCH_IMAGE_PRETRAINED = '''\
"""Preset architecture — ResNet-18 pretrained on ImageNet, frozen backbone.

Only the final FC head trains (512 * num_classes params; e.g. ~5K for 10 classes).
Best for small datasets (< 100 samples/class).

Note: under DP-SGD, Opacus's ModuleValidator replaces every BatchNorm with
GroupNorm. This drops the pretrained ImageNet normalization stats, and the new
GroupNorm affine params are trainable, so DP-SGD trains the FC head plus all
GroupNorm params -- not the FC head alone.
"""
import torch.nn as nn
import torchvision.models as models


class ResNet18Pretrained(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.num_classes = num_classes
        backbone = models.resnet18(weights="IMAGENET1K_V1")
        for p in backbone.parameters():
            p.requires_grad = False          # freeze entire backbone
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        self.model = backbone

    def forward(self, x):
        return self.model(x)
'''

_PRESET_ARCH_TABULAR = '''\
"""Preset MLP for tabular data. num_features and num_classes are auto-detected."""
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, num_features=10, num_classes=2):
        super().__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(num_features, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),  nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)
'''

_PRESET_ARCHS: dict[str, str] = {
    "cifar_wrn":        _PRESET_ARCH_IMAGE,
    "cifar_image":      _PRESET_ARCH_IMAGE,
    "image_pretrained": _PRESET_ARCH_IMAGE_PRETRAINED,
    "tabular_mlp":      _PRESET_ARCH_TABULAR,
}

from pydantic import ValidationError

from leakpro.input_handler.mia_handler import TARGET_METADATA_FILE, TARGET_MODEL_FILE
from leakpro.schemas import MIAMetaDataSchema
from leakpro.utils.safe_io import load_json, save_json

from .checker import kill_running_checks, run_check
from .errors import describe_exception
from .dataio import convert_upload, load_dataset, read_sample
from . import joblog
from .joblog import JobLog
from .security import JOBS_ROOT as SECURITY_JOBS_ROOT
from .security import (
    ALLOWED_ORIGINS,
    AUDIT_WORKERS,
    CACHE_DIR,
    JOB_TTL_DAYS,
    LOG_LINES,
    MAX_QUEUED,
    UploadLimitMiddleware,
    audit_workers_warning,
    bearer_from_header,
    check_free_space,
    client_error,
    confine,
    origin_is_allowed,
    path_is_protected,
    redact_paths,
    safe_copy,
    safe_name,
    safe_suffix,
    save_upload,
    startup_banner,
    token_is_valid,
    user_code_traceback,
)
from .models import (
    ArchConfig,
    AttackParams,
    CompatResult,
    DataMeta,
    HandlerConfig,
    JobStatus,
    JobSummary,
    ModelAttackConfig,
    ModelInfo,
    RiskRequest,
    RiskResponse,
    TrainParams,
)
from .worker import run_audit_job

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

_logger = logging.getLogger("leakpro.webapp")

# LEAKPRO_WEBAPP_JOBS_DIR (see security.py, which also keeps the path endpoints out of it).
JOBS_ROOT = SECURITY_JOBS_ROOT
JOBS_ROOT.mkdir(parents=True, exist_ok=True)

# Where earlier versions downloaded the built-in CIFAR-10 dataset; still used (read-only) if present.
_LEGACY_CIFAR_DIR = Path(__file__).parents[3] / "examples" / "mia" / "cifar" / "data"

# In-memory job registry  { job_id: { status, created_at, models, ... } }
_jobs: dict[str, dict[str, Any]] = {}
# Per-job live logs, broadcast to every WebSocket on the job (joblog.JobLog)
_job_logs: dict[str, JobLog] = {}

# Training and audits get separate pools, so queued trainings can never hold the
# workers an audit needs. One model trains at a time, and so does one audit for now:
# LEAKPRO_WEBAPP_AUDIT_WORKERS is capped to 1 until audits run in their own process (F-20).
_train_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="leakpro-train")
_audit_executor = ThreadPoolExecutor(max_workers=AUDIT_WORKERS, thread_name_prefix="leakpro-audit")
_EXECUTORS = {"train": _train_executor, "audit": _audit_executor}
# Futures of submitted work that has not finished: audits keyed by job_id, trainings by
# "job_id/model_name". A future that has not started can be cancelled.
_futures: dict[str, Future] = {}
# Keys waiting for a worker, per pool, in submission order. Guarded by _queue_lock: a
# worker removes its own key when it starts.
_waiting: dict[str, list[str]] = {"train": [], "audit": []}
_queue_lock = threading.Lock()


def _job_dir(job_id: str) -> Path:
    return JOBS_ROOT / job_id


def _get_job(job_id: str) -> dict:
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return _jobs[job_id]


def _job_status(job: dict) -> JobStatus:
    """The job's status as an enum (the worker thread stores plain strings)."""
    try:
        return JobStatus(job.get("status", JobStatus.pending))
    except ValueError:
        return JobStatus.pending


async def _store_upload(file: UploadFile, dest: Path) -> None:
    """Copy a received upload into the job directory, keeping the free-space reserve (507 otherwise)."""
    check_free_space(file.size or 0, [dest.parent])
    await run_in_threadpool(save_upload, file.file, dest)


async def _store_copy(src: Path, dest: Path) -> None:
    """Copy a server-side file into the job directory, keeping the free-space reserve (507 otherwise)."""
    check_free_space(src.stat().st_size, [dest.parent])
    await run_in_threadpool(safe_copy, src, dest)


# One lock per job around storing and converting its dataset: convert_upload rewrites
# data_converted.npz and its meta file, and the job's data_path / data_meta must describe the file
# that ends up on disk, so two uploads (or data-path calls) on one job run one after the other.
_data_locks: dict[str, threading.Lock] = {}


def _data_lock(job_id: str) -> threading.Lock:
    with _save_locks_guard:
        return _data_locks.setdefault(job_id, threading.Lock())


_UNSUPPORTED_DATA_FORMAT = (
    "Unsupported dataset format. Upload .npz (data + targets), .npy, .csv, .json, .jsonl or .parquet."
)


def _convert_dataset(job_id: str, src: Path, context: str, upload: UploadFile | None = None) -> DataMeta:
    """Store ``upload`` at ``src`` (if given), convert ``src`` into the job's dataset and record it.

    Runs in a worker thread, under the job's data lock from the store to the save of the job state.
    """
    job = _get_job(job_id)
    job_dir = _job_dir(job_id)
    with _data_lock(job_id):
        if upload is not None:
            save_upload(upload.file, src)
        try:
            converted = convert_upload(src, job_dir)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=client_error(e, context, job_dir)) from e
        if converted is None:
            raise HTTPException(status_code=400, detail=_UNSUPPORTED_DATA_FORMAT)
        dest, meta = converted
        job["data_path"] = str(dest)
        job["data_meta"] = meta.model_dump()
        _save_job(job_id)
    return meta


def _submit(kind: str, key: str, fn: Any) -> int:
    """Queue ``fn`` on the ``kind`` pool under ``key``; return its 1-based queue position.

    Raises 429 when LEAKPRO_WEBAPP_MAX_QUEUED tasks of that kind are already waiting.
    """
    with _queue_lock:
        waiting = _waiting[kind]
        if len(waiting) >= MAX_QUEUED:
            raise HTTPException(
                status_code=429,
                detail=f"{MAX_QUEUED} {'trainings' if kind == 'train' else 'audits'} are already waiting; "
                       "try again when one has started.")
        waiting.append(key)
        position = len(waiting)

    def _run() -> None:
        with _queue_lock:
            if key in _waiting[kind]:
                _waiting[kind].remove(key)
        try:
            fn()
        except BaseException:  # noqa: BLE001 - the task sets its own final status; never lose the error
            _logger.exception("Unhandled error in %s task %s", kind, key)

    def _forget(done: Future) -> None:
        with _queue_lock:
            if _futures.get(key) is done:
                del _futures[key]

    future = _EXECUTORS[kind].submit(_run)
    with _queue_lock:
        _futures[key] = future
    future.add_done_callback(_forget)
    return position


def _queue_position(kind: str, key: str) -> int | None:
    """1-based position of ``key`` among the tasks waiting for a ``kind`` worker, or None."""
    with _queue_lock:
        waiting = _waiting[kind]
        return waiting.index(key) + 1 if key in waiting else None


def _cancel_waiting(kind: str, key: str) -> bool | None:
    """Cancel a task that has not started: True if cancelled, False if it is running, None if unknown."""
    future = _futures.get(key)
    if future is None:
        return None
    if not future.cancel():
        return False
    with _queue_lock:
        if key in _waiting[kind]:
            _waiting[kind].remove(key)
    return True


# ---------------------------------------------------------------------------
# Job state persistence — survives backend restarts
# ---------------------------------------------------------------------------

# The event loop and worker threads both save a job (e.g. /train saves right after submitting while
# an idle worker already marks it training). Each save takes a number under the job's lock, then
# serialises and writes a temporary file without the lock, and renames it over state.json under the
# lock only if no later-numbered save got there first. A later save started after every change it
# must record, so state.json always ends with the newest state, and the lock is only ever held for a
# rename: the event loop never waits on another thread's serialisation.
_save_locks: dict[str, threading.Lock] = {}
_save_locks_guard = threading.Lock()
_save_numbers = itertools.count(1)
_saved_number: dict[str, int] = {}  # per job, the number of the save now in state.json


def _save_lock(job_id: str) -> threading.Lock:
    with _save_locks_guard:
        return _save_locks.setdefault(job_id, threading.Lock())


def _save_job(job_id: str) -> None:
    """Write job state to state.json so it survives backend restarts (blocking: see _save_job_async).

    The state is written to a temporary file in the job directory and renamed over state.json, so a
    reader or a crash never sees a half-written file, and an older snapshot never replaces a newer one.
    """
    job = _jobs.get(job_id)
    if job is None:
        return
    lock = _save_lock(job_id)
    with lock:
        # Last change to the job: LEAKPRO_WEBAPP_JOB_TTL_DAYS expires jobs by this.
        job["updated_at"] = datetime.now(tz=timezone.utc).isoformat()
        number = next(_save_numbers)
    job_dir = _job_dir(job_id)
    tmp_path: str | None = None
    try:
        serializable: dict[str, Any] = {}
        for k, v in list(job.items()):
            if isinstance(v, JobStatus):
                serializable[k] = v.value
            elif isinstance(v, (str, int, float, bool, list, dict, type(None))):
                serializable[k] = v
        # No indent: only then does json use its C encoder; with indent it falls back to the
        # pure-Python one, several times slower on jobs with large audit results.
        text = json.dumps(serializable, separators=(",", ":"))
        fd, tmp_path = tempfile.mkstemp(dir=job_dir, prefix=".state.", suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            f.write(text)
        with lock:
            if number > _saved_number.get(job_id, 0):
                os.replace(tmp_path, job_dir / "state.json")
                _saved_number[job_id] = number
                tmp_path = None
    except Exception:
        _logger.warning("Could not save the state of job %s", job_id, exc_info=True)
        # Never crash a request just because we couldn't save
    finally:
        if tmp_path is not None:  # failed, or a newer save is already in place
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


async def _save_job_async(job_id: str) -> None:
    """:func:`_save_job` for request handlers: serialising a job with large results is slow, so a thread does it."""
    await run_in_threadpool(_save_job, job_id)


def _write_train_log_only(log_file: Any, text: str) -> None:
    """Append ``text`` (e.g. a full traceback) to a model's train.log on disk, never to the log stream."""
    if log_file is None:
        return
    try:
        log_file.write(text if text.endswith("\n") else text + "\n")
        log_file.flush()
    except (OSError, ValueError):
        pass  # a closed or unwritable log file must not mask the original error


def _load_jobs() -> None:
    """On startup, restore all persisted jobs from state.json files."""
    for job_dir in JOBS_ROOT.iterdir():
        if job_dir.name.startswith(_DELETED_PREFIX):
            # A deleted job whose files could not all be removed at the time: finish the removal.
            if job_dir.is_dir() and not job_dir.is_symlink():
                shutil.rmtree(job_dir, ignore_errors=True)
            continue
        if not job_dir.is_dir():
            continue
        state_path = job_dir / "state.json"
        if not state_path.exists():
            continue
        try:
            with open(state_path) as f:
                state = json.load(f)
            job_id = job_dir.name
            if "status" in state:
                try:
                    state["status"] = JobStatus(state["status"])
                except ValueError:
                    state["status"] = JobStatus.pending
            # Jobs that were running when the backend crashed are now failed
            if state.get("status") == JobStatus.running:
                state["status"] = JobStatus.failed
                state["error"] = "Backend restarted during job"
            # A queued audit never started, so nothing ran: it can simply be started again.
            elif state.get("status") == JobStatus.queued:
                state["status"] = JobStatus.pending
            # Trainings that were queued or in progress will never finish now.
            for model in state.get("models", []):
                if isinstance(model, dict) and model.get("status") in ("queued", "training"):
                    model["status"] = "error"
                    model["error"] = "Backend restarted before training finished"
            # Jobs saved before updated_at existed: the last write of state.json is the last change.
            if not state.get("updated_at"):
                state["updated_at"] = datetime.fromtimestamp(state_path.stat().st_mtime, tz=timezone.utc).isoformat()
            _jobs[job_id] = state
            _job_logs[job_id] = JobLog(LOG_LINES, job_dir=job_dir)
        except Exception:
            pass  # Skip corrupted state files


def _job_busy(job_id: str) -> bool:
    """True while the job's audit or any of its trainings is queued or running."""
    if _job_status(_jobs.get(job_id, {})) in (JobStatus.queued, JobStatus.running):
        return True
    with _queue_lock:
        return any(key == job_id or key.startswith(f"{job_id}/") for key, f in _futures.items() if not f.done())


# Prefix of a deleted job's directory while its files are removed; _load_jobs never restores one.
_DELETED_PREFIX = ".deleted-"


async def _delete_job(job_id: str) -> None:
    """Forget a job and remove its directory (uploads, models, results). The caller checks it is idle.

    The directory is first renamed to ``.deleted-<id>-<random>`` and the job forgotten, both on the
    event loop, so no request can reach the job while its files go and a failed removal can never
    bring the job back: what is left of a tombstone is removed at the next startup. Only a failed
    rename (the job stays as it was) raises.
    """
    job_dir = _job_dir(job_id)
    # The id comes from the URL (or a directory name): only ever a direct child of JOBS_ROOT.
    if safe_name(job_id, "job_id") != job_id or job_dir.resolve().parent != JOBS_ROOT.resolve():
        raise HTTPException(status_code=400, detail="Invalid job id")
    tombstone = None
    if job_dir.is_dir() and not job_dir.is_symlink():
        tombstone = JOBS_ROOT / f"{_DELETED_PREFIX}{job_id}-{uuid.uuid4().hex[:8]}"
        job_dir.rename(tombstone)
    _jobs.pop(job_id, None)
    _job_logs.pop(job_id, None)
    with _save_locks_guard:
        _save_locks.pop(job_id, None)
        _data_locks.pop(job_id, None)
        _saved_number.pop(job_id, None)
    if tombstone is not None:
        try:
            await run_in_threadpool(shutil.rmtree, tombstone)
        except OSError:
            _logger.warning("Could not remove all files of deleted job %s (%s); retrying at the next startup",
                            job_id, tombstone.name, exc_info=True)


async def _expire_jobs() -> list[str]:
    """Delete idle jobs not updated for LEAKPRO_WEBAPP_JOB_TTL_DAYS days (nothing if it is 0 / unset)."""
    if JOB_TTL_DAYS <= 0:
        return []
    cutoff = datetime.now(tz=timezone.utc) - timedelta(days=JOB_TTL_DAYS)
    expired = []
    for job_id, job in list(_jobs.items()):
        try:
            updated = datetime.fromisoformat(job.get("updated_at") or job.get("created_at") or "")
        except ValueError:
            continue  # no usable timestamp: never guess
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=timezone.utc)
        if updated >= cutoff or _job_busy(job_id):
            continue
        try:
            await _delete_job(job_id)
        except Exception:  # noqa: BLE001 - one bad job must not stop the sweep
            _logger.exception("Could not delete expired job %s", job_id)
            continue
        _logger.info("Deleted job %s: not updated since %s (LEAKPRO_WEBAPP_JOB_TTL_DAYS=%g)",
                     job_id, updated.isoformat(), JOB_TTL_DAYS)
        expired.append(job_id)
    return expired


async def _expire_jobs_hourly() -> None:
    """Run the TTL sweep at startup and then every hour."""
    while True:
        try:
            await _expire_jobs()
        except Exception:  # noqa: BLE001 - keep sweeping
            _logger.exception("Job expiry sweep failed")
        await asyncio.sleep(3600)


def _require_writable(path: Path, setting: str) -> None:
    """Stop startup with the fix if ``path`` cannot be written, e.g. a volume still owned by root.

    Without this check a jobs volume from an image that ran as root makes the backend crash-loop on
    the spool directory, or answer every upload with a 500.
    """
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path, prefix=".write-check-"):
            pass
    except OSError as e:
        uid = os.getuid() if hasattr(os, "getuid") else "?"
        raise RuntimeError(
            f"{setting} ({path}) is not writable by this process (uid {uid}): {e.strerror or e}. "
            "If it is a volume created by an earlier image that ran as root, give it to uid 10001 "
            "(see 'Upgrading an existing deployment' in leakpro/webapp/README.md)."
        ) from None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    spool = None if os.environ.get("TMPDIR") else JOBS_ROOT / ".tmp"
    for path, setting in ((JOBS_ROOT, "LEAKPRO_WEBAPP_JOBS_DIR"), (spool, "the upload spool (<jobs dir>/.tmp)"),
                          (CACHE_DIR, "LEAKPRO_WEBAPP_CACHE_DIR")):
        if path is not None:
            _require_writable(path, setting)
    _load_jobs()
    # Route print() output of training/audit threads to their own job's log (see joblog.py).
    joblog.install()
    # Spool multipart uploads on the jobs volume, where the upload cap and the free-space reserve
    # apply, instead of the system temp dir (often a RAM-backed tmpfs). TMPDIR still wins if set.
    previous_tempdir = tempfile.tempdir
    if spool is not None:
        tempfile.tempdir = str(spool)
    expiry = asyncio.create_task(_expire_jobs_hourly()) if JOB_TTL_DAYS > 0 else None
    _logger.info("\n%s", startup_banner())
    if audit_workers_warning():
        _logger.warning(audit_workers_warning())
    try:
        yield
    finally:
        if expiry is not None:
            expiry.cancel()
        # /check subprocesses run in their own session, so the backend's Ctrl+C never reaches them.
        kill_running_checks()
        tempfile.tempdir = previous_tempdir
        joblog.uninstall()


app = FastAPI(title="LeakPro Webapp API", version="0.1.0", lifespan=lifespan)


@app.exception_handler(HTTPException)
async def _redact_http_exception(request: Request, exc: HTTPException):
    """Pass every HTTPException detail through the path redaction before it reaches the client.

    Details we write ourselves are kept as they are, but some embed a path (safe_io and
    load_population messages quote '{path}'); paths inside the request's job directory become
    relative, every other absolute path becomes "<server path>".
    """
    if isinstance(exc.detail, str):
        parts = request.url.path.split("/")
        job_id = parts[2] if len(parts) > 2 and parts[1] == "jobs" and parts[2] in _jobs else None
        exc.detail = redact_paths(exc.detail, _job_dir(job_id) if job_id else None)
    return await http_exception_handler(request, exc)


# Upload cap enforced while the body is received. Middleware added later wraps it, so the
# authentication middleware below runs first: unauthenticated uploads get 401, never 413.
app.add_middleware(UploadLimitMiddleware)


@app.middleware("http")
async def _require_auth(request, call_next):
    """Gate the API surface behind a bearer token and an origin allowlist.

    The backend executes user-supplied Python (arch.py, handler.py) by design,
    so every route that can reach it must be authenticated.
    Fail closed: only the static SPA paths are exempt, so the UI can load and
    prompt for the token; any route added later is protected by default.
    """
    if request.method == "OPTIONS" or not path_is_protected(request.url.path):
        return await call_next(request)

    # A browser attaches Origin on cross-site requests; the token alone already
    # blocks them, this rejects them earlier and covers DNS-rebinding attempts.
    if not origin_is_allowed(request.headers.get("origin")):
        return JSONResponse({"detail": "Origin not allowed"}, status_code=403)

    # Header only: a ?token= fallback here would land the secret in the access
    # log on every request, and HTTP middleware never sees WebSocket scopes —
    # the WS route does its own query-parameter check.
    presented = bearer_from_header(request.headers.get("authorization"))
    if not token_is_valid(presented):
        return JSONResponse({"detail": "Unauthorized"}, status_code=401)

    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


# ---------------------------------------------------------------------------
# Job lifecycle
# ---------------------------------------------------------------------------

@app.get("/jobs")
async def list_jobs() -> list[dict]:
    """Return all known jobs — used for cross-session result comparison."""
    out = []
    for jid, job in _jobs.items():
        models = job.get("models", [])
        attacks_per_model = {
            m["name"]: [a.get("attack", "") for a in m.get("attacks", [])]
            for m in models
        }
        out.append({
            "job_id": jid,
            "status": job.get("status", "unknown"),
            "created_at": job.get("created_at", ""),
            "model_names": [m["name"] for m in models],
            "attacks_per_model": attacks_per_model,
        })
    out.sort(key=lambda x: x["created_at"], reverse=True)
    return out


@app.post("/jobs", response_model=JobSummary)
async def create_job() -> JobSummary:
    job_id = uuid.uuid4().hex
    _job_dir(job_id).mkdir(parents=True)
    (_job_dir(job_id) / "models").mkdir()
    _jobs[job_id] = {
        "status": JobStatus.pending,
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "models": [],
    }
    _job_logs[job_id] = JobLog(LOG_LINES, job_dir=_job_dir(job_id))
    await _save_job_async(job_id)
    return JobSummary(job_id=job_id, status=JobStatus.pending,
                      created_at=_jobs[job_id]["created_at"])


@app.get("/jobs/{job_id}/status")
async def get_status(job_id: str) -> dict:
    job = _get_job(job_id)
    # log_seq: where the job's log stands now (a ?since= for following work started elsewhere).
    return {"job_id": job_id, "status": job["status"], "error": job.get("error"),
            "queue_position": _queue_position("audit", job_id), "log_seq": _job_logs[job_id].seq}


@app.delete("/jobs/{job_id}")
async def delete_job(job_id: str) -> dict:
    """Delete a job and everything stored for it (uploads, models, results, logs).

    409 while its audit or a training is queued or running: cancel it or wait for it first.
    """
    _get_job(job_id)
    if _job_busy(job_id):
        raise HTTPException(status_code=409,
                            detail="The job has an audit or training queued or running; cancel it or wait.")
    await _delete_job(job_id)
    return {"ok": True}


# ---------------------------------------------------------------------------
# Step 1 — Upload dataset
# ---------------------------------------------------------------------------

@app.post("/jobs/{job_id}/upload/data", response_model=DataMeta)
async def upload_data(job_id: str, file: UploadFile) -> DataMeta:
    _get_job(job_id)
    dest = _job_dir(job_id) / f"data{safe_suffix(file.filename)}"
    check_free_space(file.size or 0, [dest.parent])
    # Safe formats (.npz/.parquet/.csv/...) are converted here, at the trust
    # boundary, into a server-generated population .npz. Nothing is ever
    # unpickled; .pkl uploads are rejected by convert_upload.
    return await run_in_threadpool(_convert_dataset, job_id, dest, "Failed to convert upload", file)


@app.post("/jobs/{job_id}/data-path", response_model=DataMeta)
async def set_data_path(job_id: str, body: dict) -> DataMeta:
    """Use a dataset already on the server by absolute path."""
    _get_job(job_id)
    path = confine(body.get("path", ""))
    if not path.exists():
        raise HTTPException(status_code=400, detail="Path does not exist")
    if not path.is_file():
        raise HTTPException(status_code=400, detail="Path is not a file")
    # The conversion writes a copy of the dataset into the job directory.
    check_free_space(path.stat().st_size, [_job_dir(job_id)])
    return await run_in_threadpool(_convert_dataset, job_id, path, "Failed to inspect file")


@app.post("/jobs/{job_id}/upload/dataset-handler")
async def upload_dataset_handler(job_id: str, file: UploadFile) -> dict:
    """Upload a custom dataset_handler.py defining UserDataset."""
    _get_job(job_id)
    dest = _job_dir(job_id) / "dataset_handler.py"
    await _store_upload(file, dest)
    return {"ok": True, "filename": file.filename}


@app.post("/jobs/{job_id}/dataset-handler-path")
async def set_dataset_handler_path(job_id: str, body: dict) -> dict:
    """Use a dataset_handler.py already on the server by absolute path."""
    _get_job(job_id)
    path = confine(body.get("path", ""))
    if not path.exists():
        raise HTTPException(status_code=400, detail="Path does not exist")
    if not path.suffix == ".py":
        raise HTTPException(status_code=400, detail="Path must point to a .py file")
    dest = _job_dir(job_id) / "dataset_handler.py"
    await _store_copy(path, dest)
    return {"ok": True, "filename": path.name}


# ---------------------------------------------------------------------------
# Step 2 — Confirm format
# ---------------------------------------------------------------------------

@app.post("/jobs/{job_id}/handler-config")
async def set_handler_config(job_id: str, config: HandlerConfig) -> dict:
    job = _get_job(job_id)
    job["handler_config"] = config.model_dump()
    await _save_job_async(job_id)
    return {"ok": True}


# ---------------------------------------------------------------------------
# Step 3 — Architecture + training loop
# ---------------------------------------------------------------------------

@app.post("/jobs/{job_id}/upload/arch")
async def upload_arch(job_id: str, file: UploadFile) -> dict:
    _get_job(job_id)
    dest = _job_dir(job_id) / "arch.py"
    await _store_upload(file, dest)
    return {"ok": True, "filename": file.filename}


@app.post("/jobs/{job_id}/arch-path")
async def set_arch_path(job_id: str, body: dict) -> dict:
    _get_job(job_id)
    path = confine(body.get("path", ""))
    if not path.exists():
        raise HTTPException(status_code=400, detail="Path does not exist")
    # Copy into job dir
    dest = _job_dir(job_id) / "arch.py"
    await _store_copy(path, dest)
    return {"ok": True, "filename": path.name}


@app.post("/jobs/{job_id}/upload/handler")
async def upload_handler(job_id: str, file: UploadFile) -> dict:
    _get_job(job_id)
    dest = _job_dir(job_id) / "handler.py"
    await _store_upload(file, dest)
    return {"ok": True, "filename": file.filename}


@app.post("/jobs/{job_id}/handler-path")
async def set_handler_path(job_id: str, body: dict) -> dict:
    _get_job(job_id)
    path = confine(body.get("path", ""))
    if not path.exists():
        raise HTTPException(status_code=400, detail="Path does not exist")
    dest = _job_dir(job_id) / "handler.py"
    await _store_copy(path, dest)
    return {"ok": True, "filename": path.name}


@app.post("/jobs/{job_id}/arch-config")
async def set_arch_config(job_id: str, config: ArchConfig) -> dict:
    job = _get_job(job_id)
    job["arch_config"] = config.model_dump()
    # For presets write a built-in arch.py so /check can find it
    if config.preset and config.preset in _PRESET_ARCHS:
        arch_dest = _job_dir(job_id) / "arch.py"
        arch_dest.write_text(_PRESET_ARCHS[config.preset])
    await _save_job_async(job_id)
    return {"ok": True}


# ---------------------------------------------------------------------------
# Step 4A — Upload existing model weights + compatibility check
# ---------------------------------------------------------------------------

@app.post("/jobs/{job_id}/upload/weights")
async def upload_weights(job_id: str, model_name: str, file: UploadFile) -> dict:
    _get_job(job_id)
    model_dir = _job_dir(job_id) / "models" / safe_name(model_name, "model_name")
    model_dir.mkdir(exist_ok=True)
    dest = model_dir / TARGET_MODEL_FILE
    await _store_upload(file, dest)
    return {"ok": True, "path": str(dest)}


@app.post("/jobs/{job_id}/upload/model-metadata")
async def upload_model_metadata(job_id: str, model_name: str, file: UploadFile) -> dict:
    _get_job(job_id)
    model_dir = _job_dir(job_id) / "models" / safe_name(model_name, "model_name")
    model_dir.mkdir(exist_ok=True)
    dest = model_dir / TARGET_METADATA_FILE
    await _store_upload(file, dest)
    return {"ok": True, "path": str(dest)}


@app.post("/jobs/{job_id}/model-metadata-path")
async def set_model_metadata_path(job_id: str, body: dict) -> dict:
    """Copy a metadata file already on the server into the job directory."""
    _get_job(job_id)
    path = confine(body.get("path", ""))
    model_name = safe_name(body.get("model_name", "uploaded_model"), "model_name")
    if not path.exists():
        raise HTTPException(status_code=400, detail="Path does not exist")
    model_dir = _job_dir(job_id) / "models" / model_name
    model_dir.mkdir(exist_ok=True)
    dest = model_dir / TARGET_METADATA_FILE
    await _store_copy(path, dest)
    return {"ok": True, "path": str(dest)}


@app.post("/jobs/{job_id}/validate/model-metadata")
async def validate_model_metadata(job_id: str, model_name: str) -> dict:
    """Validate an uploaded model_metadata.json against MIAMetaDataSchema (plain JSON, never unpickled)."""
    _get_job(job_id)
    model_name = safe_name(model_name, "model_name")
    meta_path = _job_dir(job_id) / "models" / model_name / TARGET_METADATA_FILE
    if not meta_path.exists():
        raise HTTPException(status_code=400, detail="No metadata file uploaded yet")

    required = ["train_indices", "test_indices", "optimizer", "criterion",
                "data_loader", "epochs", "train_result", "test_result", "dataset"]
    not_json = {"ok": False, "present_fields": [], "missing_fields": required, "invalid_fields": [],
                "error": "The metadata file is not valid JSON. Upload model_metadata.json (LeakPro no longer "
                         "reads model_metadata.pkl; see MIGRATING_FROM_PICKLE.md)."}
    try:
        await run_in_threadpool(load_json, meta_path, MIAMetaDataSchema)  # up to the upload cap in size
        return {"ok": True, "present_fields": required, "missing_fields": [], "invalid_fields": []}
    except UnicodeDecodeError:
        # Binary content, e.g. an old pickled model_metadata.pkl: not even text.
        return not_json
    except ValidationError as e:
        errors = e.errors()
        # Text that is not JSON fails with json_invalid and no field location: report that instead of
        # "every field present, nothing missing".
        if any(err.get("type") == "json_invalid" for err in errors):
            return not_json
        located = [err for err in errors if err.get("loc")]
        if not located:  # only document-level errors (e.g. the top level is not an object)
            return {"ok": False, "present_fields": [], "missing_fields": required, "invalid_fields": [],
                    "error": client_error(e, "Metadata is not a JSON object with the expected fields",
                                          _job_dir(job_id))}
        # A top-level field is missing only if pydantic says so for the field itself; an error deeper in a
        # field that is present (train_result.accuracy = 1.2) or an unknown extra key makes it invalid.
        missing_set = {str(err["loc"][0]) for err in located if err.get("type") == "missing" and len(err["loc"]) == 1}
        invalid_set = {str(err["loc"][0]) for err in located} - missing_set
        missing = [k for k in required if k in missing_set]
        invalid = [k for k in required if k in invalid_set] + sorted(invalid_set - set(required))
        summary = "; ".join(part for part in (
            f"missing: {', '.join(missing)}" if missing else "",
            f"invalid: {', '.join(invalid)}" if invalid else "") if part)
        return {"ok": False, "present_fields": [k for k in required if k not in missing_set],
                "missing_fields": missing, "invalid_fields": invalid,
                "error": client_error(e, f"Metadata fields {summary}", _job_dir(job_id))}
    except Exception as e:
        return {"ok": False, "present_fields": [], "missing_fields": required, "invalid_fields": [],
                "error": client_error(e, "Failed to read metadata (expected model_metadata.json)",
                                      _job_dir(job_id))}


@app.post("/jobs/{job_id}/weights-path")
async def set_weights_path(job_id: str, body: dict) -> dict:
    _get_job(job_id)
    path = confine(body.get("path", ""))
    model_name = safe_name(body.get("model_name", "uploaded_model"), "model_name")
    if not path.exists():
        raise HTTPException(status_code=400, detail="Path does not exist")
    model_dir = _job_dir(job_id) / "models" / model_name
    model_dir.mkdir(exist_ok=True)
    dest = model_dir / TARGET_MODEL_FILE
    await _store_copy(path, dest)
    return {"ok": True, "path": str(dest)}


@app.post("/jobs/{job_id}/check", response_model=CompatResult)
async def check_compat(job_id: str, model_name: str) -> CompatResult:
    job = _get_job(job_id)
    model_name = safe_name(model_name, "model_name")
    job_dir = _job_dir(job_id)
    arch_path = job_dir / "arch.py"
    weights_path = job_dir / "models" / model_name / TARGET_MODEL_FILE
    data_meta = job.get("data_meta", {})
    data_shape = data_meta.get("shape", [3, 32, 32])
    # Convert channel-last (H,W,C) → channel-first (C,H,W) for the dummy forward pass
    if len(data_shape) == 3 and data_shape[-1] in (1, 3, 4) and data_shape[0] > 4:
        data_shape = [data_shape[2], data_shape[0], data_shape[1]]

    if not arch_path.exists() or arch_path.stat().st_size == 0:
        raise HTTPException(status_code=400, detail="No architecture file found. Please upload arch.py or provide a server path before validating.")

    data_path_str = job.get("data_path")
    # The check runs a subprocess for up to 60 s: in a worker thread, so the API stays responsive.
    result = await run_in_threadpool(
        run_check,
        arch_path=arch_path,
        weights_path=weights_path if weights_path.exists() else None,
        data_shape=data_shape,
        data_path=Path(data_path_str) if data_path_str else None,
    )
    # Register model in job state so set_attack_config and the worker can find it
    job_models = job.setdefault("models", [])
    existing = next((m for m in job_models if m["name"] == model_name), None)
    if existing is None:
        _train_acc, _test_acc = None, None
        try:
            # Plain JSON (F-03: this used to unpickle the uploaded file in the server process).
            _meta = await run_in_threadpool(
                load_json, job_dir / "models" / model_name / TARGET_METADATA_FILE, MIAMetaDataSchema)
            _train_acc = float(_meta.train_result.accuracy)
            _test_acc = float(_meta.test_result.accuracy)
        except Exception:  # noqa: BLE001 - missing or invalid metadata just leaves the accuracies unknown
            pass
        job_models.append({
            "name": model_name,
            "source": "uploaded",
            "target_folder": str(job_dir / "models" / model_name),
            "status": "ready" if result.ok else "error",
            "dpsgd": False,
            "train_accuracy": _train_acc,
            "test_accuracy": _test_acc,
        })
    elif result.ok:
        existing["status"] = "ready"
    await _save_job_async(job_id)
    return result


# ---------------------------------------------------------------------------
# Step 4A-delete — Remove a model from job state
# ---------------------------------------------------------------------------

@app.delete("/jobs/{job_id}/models/{model_name}")
async def remove_model(job_id: str, model_name: str) -> dict:
    """Remove a model entry from the job state (409 while it is queued or training: cancel it first)."""
    job = _get_job(job_id)
    training = _futures.get(f"{job_id}/{model_name}")
    if training is not None and not training.done():
        raise HTTPException(status_code=409,
                            detail=f"Model {model_name} is queued or training; cancel it or wait for it first.")
    job["models"] = [m for m in job.get("models", []) if m["name"] != model_name]
    await _save_job_async(job_id)
    return {"ok": True}


# ---------------------------------------------------------------------------
# Step 4B — Train a model
# ---------------------------------------------------------------------------

@app.post("/jobs/{job_id}/train")
async def train_model(job_id: str, params: TrainParams) -> dict:
    """Enqueue a training job. Progress streams via WS /jobs/{id}/logs."""
    job = _get_job(job_id)
    # params.name becomes a directory created with parents=True further down.
    params.name = safe_name(params.name, "name")
    key = f"{job_id}/{params.name}"
    running = _futures.get(key)
    if running is not None and not running.done():
        raise HTTPException(status_code=409, detail=f"Model {params.name} is already queued or training")
    log_q = _TrainLog(_job_logs[job_id])

    model_entry = {
        "name": params.name,
        "source": "trained",
        "target_folder": str(_job_dir(job_id) / "models" / params.name),
        "dpsgd": params.dpsgd,
        # Store the effective epsilon (default 5.0) so the UI never shows
        # "ε=undefined" when DP-SGD is enabled without an explicit value.
        "target_epsilon": (params.target_epsilon or 5.0) if params.dpsgd else params.target_epsilon,
        "train_params": params.model_dump(),
        "status": "queued",
    }

    def _train() -> None:
        import re
        import sys as _sys

        _train_thread = threading.get_ident()
        _train_log_file = None  # default so the finally below never NameErrors
        _orig_tqdm = None
        model_entry["status"] = "training"
        _save_job(job_id)
        log_q.put(f"__TRAIN_START__{params.name}")
        # print() output of this thread (the training loop, a custom handler.py) goes to this
        # job's log; other threads' output is unaffected (see joblog.py).
        joblog.set_sink(log_q.put)

        try:
            log_q.put(f"[train] Starting: {params.name}  ({params.epochs} epochs, lr={params.learning_rate})")
            leakpro_root = Path(__file__).parents[3]
            if str(leakpro_root) not in _sys.path:
                _sys.path.insert(0, str(leakpro_root))

            job_dir = _job_dir(job_id)
            target_folder = job_dir / "models" / params.name
            target_folder.mkdir(parents=True, exist_ok=True)

            # Save training log to file: from here on every plain log line also goes to train.log.
            _train_log_path = target_folder / "train.log"
            _train_log_file = open(_train_log_path, "w")
            log_q.file = _train_log_file

            # ── Load CIFAR dataset & model, run training ────────────────────
            import torch
            import torch.nn as nn
            import torch.optim as optim
            from torch.utils.data import DataLoader
            import importlib.util

            import inspect

            # Load dataset, apply f_train fraction
            data_path_str = job.get("data_path")
            if data_path_str:
                # A job that names a dataset trains on that dataset or fails; never on CIFAR-10 instead.
                if not Path(data_path_str).exists():
                    raise FileNotFoundError(f"The job's dataset is missing: {data_path_str}")
                dataset = load_dataset(Path(data_path_str))
                if not isinstance(dataset, torch.utils.data.Dataset):
                    raise ValueError(f"Loaded object is not a Dataset: {type(dataset)}")
            else:
                # No dataset: the built-in CIFAR-10. A complete copy already in the example directory
                # (where earlier versions downloaded it) is used read-only; otherwise it is downloaded
                # into the cache dir (LEAKPRO_WEBAPP_CACHE_DIR), never into the source tree, which is
                # read-only in the container.
                import torchvision
                import torchvision.transforms as T
                transform = T.Compose([T.ToTensor(), T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
                dataset = None
                if (_LEGACY_CIFAR_DIR / "cifar-10-batches-py").is_dir():
                    try:
                        # download=False still checks every file's checksum, so a partial copy (e.g. from
                        # an interrupted extraction) is rejected here instead of failing every job.
                        dataset = torchvision.datasets.CIFAR10(root=str(_LEGACY_CIFAR_DIR), train=True,
                                                               download=False, transform=transform)
                    except (RuntimeError, OSError):
                        log_q.put("[train] The CIFAR-10 copy in examples/mia/cifar/data is incomplete; "
                                  "downloading it into the cache directory instead")
                if dataset is None:
                    cifar_root = CACHE_DIR / "cifar"
                    cifar_root.mkdir(parents=True, exist_ok=True)
                    dataset = torchvision.datasets.CIFAR10(root=str(cifar_root), train=True, download=True,
                                                           transform=transform)

            # Split dataset into non-overlapping train and test subsets
            import random as _random
            n_total = len(dataset)
            all_idx = list(range(n_total))
            _random.shuffle(all_idx)
            train_size = max(1, int(n_total * params.f_train))
            test_size  = max(1, int(n_total * params.f_test))
            if train_size + test_size > n_total:
                test_size = max(1, n_total - train_size)
            train_indices_list = all_idx[:train_size]
            test_indices_list  = all_idx[train_size:train_size + test_size]

            train_subset = torch.utils.data.Subset(dataset, train_indices_list)
            test_subset  = torch.utils.data.Subset(dataset, test_indices_list)

            log_q.put(f"[train] Dataset: {train_size} train / {test_size} test  (f_train={params.f_train}, f_test={params.f_test})")
            loader      = DataLoader(train_subset, batch_size=params.batch_size, shuffle=True,  num_workers=0)
            test_loader = DataLoader(test_subset,  batch_size=params.batch_size, shuffle=False, num_workers=0)

            # Load model architecture from arch.py (preset writes it there; custom uploads it)
            if True:
                import importlib.util as _ilu2
                import inspect as _inspect2
                import torch.nn as _nn2

                # Register job_dir on sys.path so arch.py can import sibling modules from the job dir
                if str(job_dir) not in _sys.path:
                    _sys.path.insert(0, str(job_dir))

                # Load under a stable importable name and register in sys.modules
                _arch_mod_name = "target_model_class"
                if _arch_mod_name in _sys.modules:
                    del _sys.modules[_arch_mod_name]  # avoid stale cache between models
                _arch_spec = _ilu2.spec_from_file_location(_arch_mod_name, job_dir / "arch.py")
                _arch_mod = _ilu2.module_from_spec(_arch_spec)
                _sys.modules[_arch_mod_name] = _arch_mod  # register before exec so relative imports work
                _arch_spec.loader.exec_module(_arch_mod)

                try:
                    _arch_cls = next(
                        v for v in vars(_arch_mod).values()
                        if isinstance(v, type) and issubclass(v, _nn2.Module) and v is not _nn2.Module
                    )
                except StopIteration:
                    raise ValueError(
                        "No nn.Module subclass found in arch.py. "
                        "Make sure your arch.py defines a class that inherits from torch.nn.Module."
                    )

                # Detect num_classes from the FULL population so labels seen only
                # in the test/audit split don't produce out-of-bounds model outputs.
                _all_labels = []
                for _, _lbl in DataLoader(dataset, batch_size=512, shuffle=False, num_workers=0):
                    _all_labels.append(_lbl.view(-1))
                _num_classes_data = int(torch.cat(_all_labels).max().item()) + 1
                log_q.put(f"[train] Detected {_num_classes_data} classes from dataset labels")

                # Detect num_features for tabular models
                _sample_x = train_subset[0][0]
                _num_features_data = int(_sample_x.shape[0]) if _sample_x.ndim == 1 else None

                # Binary tasks get a single-logit head trained with BCEWithLogitsLoss;
                # the kwarg only reaches constructors that accept num_classes.
                _model_num_classes = 1 if _num_classes_data == 2 else _num_classes_data

                # Instantiate model, passing num_classes and num_features if accepted
                def _make_model(cls, num_classes, num_features=None, dpsgd=False):
                    sig = _inspect2.signature(cls.__init__)
                    kwargs = {}
                    if "num_classes" in sig.parameters:
                        kwargs["num_classes"] = num_classes
                    if num_features is not None and "num_features" in sig.parameters:
                        kwargs["num_features"] = num_features
                    if dpsgd and "dpsgd" in sig.parameters:
                        kwargs["dpsgd"] = True
                    return cls(**kwargs)

                if params.dpsgd:
                    model = _make_model(_arch_cls, _model_num_classes, _num_features_data, dpsgd=True)
                    if not hasattr(model, "dpsgd") or not model.dpsgd:
                        from opacus.validators import ModuleValidator as _MV  # noqa: PLC0415
                        model = _MV.fix(model)
                        log_q.put(f"[train] Applied ModuleValidator.fix() to {_arch_cls.__name__} for DP-SGD")
                    else:
                        log_q.put(f"[train] Instantiated {_arch_cls.__name__}(dpsgd=True, num_classes={_model_num_classes})")
                else:
                    model = _make_model(_arch_cls, _model_num_classes, _num_features_data)
                # Check if arch uses pretrained weights
                _arch_src = (job_dir / "arch.py").read_text()
                _pretrained = (
                    ("ResNet18_Weights" in _arch_src and "weights=None" not in _arch_src) or
                    ("pretrained=True" in _arch_src) or
                    ('weights="IMAGENET' in _arch_src) or
                    ("weights='IMAGENET" in _arch_src)
                )
                _feat_info = f", num_features={_num_features_data}" if _num_features_data else ""
                log_q.put(f"[train] Model: {_arch_cls.__name__}(num_classes={_model_num_classes}{_feat_info}, pretrained={'yes' if _pretrained else 'no'})")
                if params.dpsgd:
                    log_q.put(f"[train] DP-SGD: epsilon={params.target_epsilon}, delta={params.target_delta}, max_grad_norm={params.max_grad_norm}, virtual_batch_size={params.virtual_batch_size or 16}")

            # A custom arch may ignore num_classes and keep a 2-logit head, so derive
            # binary-ness from the actual model output rather than the label count.
            _was_training = model.training
            with torch.no_grad():
                model.eval()
                _probe_out = model(_sample_x.unsqueeze(0))
            # Restore training mode: the DP-SGD path validates with Opacus before the
            # training loop runs, and Opacus rejects a model left in eval mode.
            model.train(_was_training)
            _is_binary = (_probe_out.ndim == 2 and _probe_out.shape[1] == 1)
            if _is_binary:
                criterion = nn.BCEWithLogitsLoss()
                log_q.put("[train] Loss: BCEWithLogitsLoss (binary, single-logit head)")
            else:
                criterion = nn.CrossEntropyLoss()
                log_q.put(f"[train] Loss: CrossEntropyLoss ({_num_classes_data} classes, {_probe_out.shape[1]} logits)")
            if params.optimizer == "sgd":
                optimizer = optim.SGD(model.parameters(), lr=params.learning_rate, momentum=0.9, weight_decay=5e-4)
            else:
                optimizer = optim.Adam(model.parameters(), lr=params.learning_rate)

            # Build dpsgd_config.json if training with DP-SGD
            _dpsgd_path = None
            _vbs = params.virtual_batch_size or 16
            if params.dpsgd:
                _accountant = params.accountant if params.accountant in ("prv", "rdp") else "prv"
                _dpsgd_meta = {
                    "target_epsilon":    params.target_epsilon or 5.0,
                    "target_delta":      params.target_delta if params.target_delta is not None else 1e-5,
                    "sample_rate":       1.0 / len(loader),
                    "epochs":            params.epochs,
                    "epsilon_tolerance": 0.01,
                    "accountant":        _accountant,
                    "eps_error":         0.01,
                    "max_grad_norm":     params.max_grad_norm or 1.0,
                }
                _dpsgd_path = target_folder / "dpsgd_config.json"
                save_json(_dpsgd_meta, _dpsgd_path)
                log_q.put(f"[train] DP-SGD config saved (ε={_dpsgd_meta['target_epsilon']}, δ={_dpsgd_meta['target_delta']}, max_grad_norm={_dpsgd_meta['max_grad_norm']})")

            # Monkey-patch tqdm to emit __PROGRESS__ markers (restored in the finally below)
            try:
                import tqdm as _tqdm_mod
                _OrigTqdm = _tqdm_mod.tqdm

                class _ProgressTqdm(_OrigTqdm):
                    def __init__(self, *a, **kw):
                        super().__init__(*a, **kw)
                        # Parse "Epoch X/Y" from desc. The patch is process-wide, so only this
                        # training thread reports progress (an audit running meanwhile does not).
                        desc = kw.get("desc", "")
                        m = re.search(r"Epoch\s+(\d+)/(\d+)", desc or "")
                        if m and threading.get_ident() == _train_thread:
                            log_q.put(f"__PROGRESS__{params.name}|{m.group(1)}|{m.group(2)}")

                _tqdm_mod.tqdm = _ProgressTqdm
                _orig_tqdm = (_tqdm_mod, _OrigTqdm)
            except ImportError:
                pass

            _custom_handler_path = job_dir / "handler.py"
            if _custom_handler_path.exists():
                _hspec = importlib.util.spec_from_file_location("_custom_handler", _custom_handler_path)
                _hmod = importlib.util.module_from_spec(_hspec)
                _hspec.loader.exec_module(_hmod)
                _HandlerCls = next(
                    obj for name in dir(_hmod)
                    if isinstance(obj := getattr(_hmod, name), type)
                    and hasattr(obj, "train") and not inspect.isabstract(obj)
                    and name != "object"
                )
                _handler = _HandlerCls()
                _dpsgd_kwargs = ({"dpsgd_metadata_path": str(_dpsgd_path), "virtual_batch_size": _vbs}
                                 if _dpsgd_path else {})
                result = _handler.train(loader, model, criterion, optimizer,
                                        epochs=params.epochs, **_dpsgd_kwargs)
                test_eval = _handler.eval(test_loader, result.model, criterion)
            else:
                result = _default_train(
                    loader, model, criterion, optimizer, epochs=params.epochs,
                    dpsgd_metadata_path=str(_dpsgd_path) if _dpsgd_path else None,
                    virtual_batch_size=_vbs,
                    binary=_is_binary,
                )
                test_eval = _default_eval(test_loader, result.model, criterion, binary=_is_binary)

            # Save trained model
            import json as _json
            from leakpro import LeakPro  # noqa: PLC0415
            LeakPro.save_target_model(result.model, target_folder)

            # Evaluate on test set and save MIA metadata
            try:
                metadata = LeakPro.make_mia_metadata(
                    train_result=result,
                    optimizer=optimizer,
                    loss_fn=criterion,
                    dataloader=loader,
                    test_result=test_eval,
                    epochs=params.epochs,
                    train_indices=train_indices_list,
                    test_indices=test_indices_list,
                    dataset_name="cifar10",
                )
                LeakPro.save_mia_metadata(metadata, target_folder)
                log_q.put(f"[train] {TARGET_METADATA_FILE} saved  (train={len(train_indices_list)}, test={len(test_indices_list)})")
            except Exception as _meta_err:  # noqa: BLE001
                # The log stream gets the cleaned error; train.log on disk keeps the full traceback.
                log_q.put("[train] WARNING: " + client_error(
                    _meta_err, f"could not save {TARGET_METADATA_FILE}", job_dir))
                _write_train_log_only(_train_log_file, traceback.format_exc())
            train_acc = None
            test_acc = None
            loss_history: list = []
            acc_history: list = []
            val_loss_history: list = []
            val_acc_history: list = []
            if result.metrics:
                train_acc = float(result.metrics.accuracy)
                extra = result.metrics.extra or {}
                loss_history = [float(x) for x in extra.get("loss_history", [])]
                acc_history = [float(x) for x in extra.get("accuracy_history", [])]
                val_loss_history = [float(x) for x in extra.get("val_loss_history", [])]
                val_acc_history = [float(x) for x in extra.get("val_acc_history", [])]
            try:
                test_acc = float(test_eval.accuracy)
                test_loss = float(test_eval.loss) if test_eval.loss is not None else None
            except Exception:
                test_acc = None
                test_loss = None
            model_entry["status"] = "ready"
            model_entry["train_accuracy"] = train_acc
            model_entry["test_accuracy"] = test_acc
            _save_job(job_id)
            log_q.put(f"[train] Done: {params.name}  accuracy={test_acc:.4f}" if test_acc else f"[train] Done: {params.name}")
            # Emit metrics for frontend chart
            log_q.put("__METRICS__" + _json.dumps({
                "model": params.name,
                "loss_history": loss_history,
                "accuracy_history": acc_history,
                "val_loss_history": val_loss_history,
                "val_acc_history": val_acc_history,
                "test_acc_final": test_acc,
                "test_loss_final": test_loss,
            }))

        # BaseException: a sys.exit() in uploaded code must not leave the model "training" for good.
        except BaseException as e:  # noqa: BLE001
            model_entry["status"] = "error"
            _save_job(job_id)
            # The log stream shows only the frames in the operator's own code (arch.py, handler.py);
            # train.log on disk and the server log keep the full traceback.
            report = user_code_traceback(e, _job_dir(job_id), f"[train] FAILED {params.name}")
            for line in report.splitlines():
                log_q.put(line)
            _write_train_log_only(_train_log_file, traceback.format_exc())
            if not isinstance(e, (Exception, SystemExit)):
                raise
        finally:
            joblog.set_sink(None)
            if _orig_tqdm:
                _orig_tqdm[0].tqdm = _orig_tqdm[1]
            log_q.file = None
            if _train_log_file is not None:
                _train_log_file.close()
            # The model name and outcome let the UI settle each model of a batch on its own.
            log_q.put(f"__TRAIN_DONE__{params.name}|{model_entry.get('status', 'error')}")

    # Register the model as queued before submitting, so the worker always finds its entry.
    previous_models = job.get("models", [])
    job["models"] = [m for m in previous_models if m["name"] != params.name] + [model_entry]
    # Every line of this training comes after log_seq: the UI streams from there (?since=).
    log_seq = _job_logs[job_id].seq
    try:
        position = _submit("train", key, _train)
    except HTTPException:
        job["models"] = previous_models
        raise
    await _save_job_async(job_id)
    return {"ok": True, "model_name": params.name, "status": "queued", "queue_position": position,
            "log_seq": log_seq}


class _TrainLog:
    """A training's log writer: every line goes to the job's log stream, plain lines also to train.log."""

    def __init__(self, q: JobLog) -> None:
        self._q = q
        self.file: Any = None  # the open train.log, once the model folder exists

    def put(self, msg: str) -> None:
        self._q.put(msg)
        if self.file is not None and not msg.startswith("__"):
            try:
                self.file.write(msg + "\n")
                self.file.flush()
            except (OSError, ValueError):
                pass  # an unwritable train.log must not stop the training


@app.post("/jobs/{job_id}/models/{model_name}/cancel")
async def cancel_training(job_id: str, model_name: str) -> dict:
    """Cancel a training that is still waiting for the training worker (409 once it has started)."""
    job = _get_job(job_id)
    model_name = safe_name(model_name, "model_name")
    cancelled = _cancel_waiting("train", f"{job_id}/{model_name}")
    if cancelled is False:
        raise HTTPException(status_code=409, detail="Already running; running jobs cannot be cancelled.")
    if cancelled is None:
        raise HTTPException(status_code=409, detail=f"Model {model_name} is not queued for training.")
    for model in job.get("models", []):
        if model["name"] == model_name:
            model["status"] = "error"
            model["error"] = "cancelled"
    await _save_job_async(job_id)
    log_q = _job_logs[job_id]
    log_q.put(f"[train] Cancelled before it started: {model_name}")
    log_q.put(f"__TRAIN_DONE__{model_name}|cancelled")
    return {"ok": True, "model_name": model_name, "status": "error"}


# ---------------------------------------------------------------------------
# Step 5 — Attack config per model
# ---------------------------------------------------------------------------

@app.post("/jobs/{job_id}/attack-config")
async def set_attack_config(job_id: str, configs: list[ModelAttackConfig]) -> dict:
    job = _get_job(job_id)
    # model_name is persisted as target_folder and joined into paths by the worker.
    cfg_map = {safe_name(c.model_name, "model_name"): c.attacks for c in configs}
    existing_names = {m["name"] for m in job.get("models", [])}

    # Upsert any model the frontend knows about that isn't in the backend state yet
    for model_name in cfg_map:
        if model_name not in existing_names:
            job.setdefault("models", []).append({
                "name": model_name,
                "source": "uploaded",
                "target_folder": str(_job_dir(job_id) / "models" / model_name),
                "status": "ready",
                "dpsgd": False,
            })
            existing_names.add(model_name)

    for model in job.get("models", []):
        if model["name"] in cfg_map:
            model["attacks"] = [a.model_dump() for a in cfg_map[model["name"]]]
    await _save_job_async(job_id)
    return {"ok": True}


# ---------------------------------------------------------------------------
# Step 6 — Run audit
# ---------------------------------------------------------------------------

@app.post("/jobs/{job_id}/start")
async def start_audit(job_id: str) -> dict:
    job = _get_job(job_id)
    status = _job_status(job)
    if status in (JobStatus.queued, JobStatus.running):
        raise HTTPException(status_code=409, detail=f"Audit already {status.value}")
    # Claim the job synchronously as queued: the worker sets `running` when it actually
    # starts, so repeat calls in between get 409 instead of queuing a second audit.
    previous = job.get("status", JobStatus.pending), job.pop("error", None)
    job["status"] = JobStatus.queued
    log_q = _job_logs[job_id]
    # Every line of this audit comes after log_seq: the UI streams from there (?since=).
    log_seq = log_q.seq
    try:
        position = _submit("audit", job_id,
                           lambda: run_audit_job(job_id, _job_dir(job_id), job, log_q, _save_job))
    except HTTPException:
        # Not queued (429): the job is as it was, including the reason an earlier run failed.
        job["status"], error = previous
        if error is not None:
            job["error"] = error
        raise
    await _save_job_async(job_id)
    return {"ok": True, "status": JobStatus.queued.value, "queue_position": position, "log_seq": log_seq}


@app.post("/jobs/{job_id}/cancel")
async def cancel_audit(job_id: str) -> dict:
    """Cancel an audit that is still waiting for a worker (409 once it has started)."""
    job = _get_job(job_id)
    status = _job_status(job)
    if status == JobStatus.running:
        raise HTTPException(status_code=409, detail="Already running; running jobs cannot be cancelled.")
    if status != JobStatus.queued:
        raise HTTPException(status_code=409, detail=f"Audit is not queued (status: {status.value}).")
    if _cancel_waiting("audit", job_id) is False:
        raise HTTPException(status_code=409, detail="Already running; running jobs cannot be cancelled.")
    # The line before the status change: an open log stream reports the status and may then close.
    _job_logs[job_id].put("[worker] Audit cancelled before it started")
    job["status"] = JobStatus.pending
    await _save_job_async(job_id)
    return {"ok": True, "status": JobStatus.pending.value}


# ---------------------------------------------------------------------------
# Step 7 — Results
# ---------------------------------------------------------------------------

# Operating points the results view offers before a use case is declared. Must match ALPHAS in
# frontend/src/components/results/Summary.tsx, which looks the blocks up by str(alpha).
MEASURED_ALPHAS = (0.01, 0.001, 0.0001)


def _train_test_gap(model: dict) -> float | None:
    """Train accuracy minus test accuracy for a stored model result, when both are known."""
    if model.get("train_accuracy") is None or model.get("test_accuracy") is None:
        return None
    return float(model["train_accuracy"]) - float(model["test_accuracy"])


def _measured_blocks(model: dict, job_dir: Path | None = None) -> dict[str, dict]:
    """The measured block per operating point for one stored model, through the library's own path.

    This is what the results view shows before a use case is declared, and it is computed by
    leakpro.risk.measure_strongest, the same function assess_risk uses, so the pre-assessment and
    assessed views cannot disagree about the attack or its TPR. Computed on request rather than
    stored, so jobs that finished before this existed get it too.

    Each value is ``{"measured": MiaVulnerability, "skipped": [reasons], "below_chance": [warnings]}``,
    or ``{"error": reason}``
    when no attack can be measured at that operating point (for example, every one is inverted).
    """
    from leakpro.risk import measure_strongest, result_from_mapping  # noqa: PLC0415

    results = [result_from_mapping(a) for a in model.get("attacks", [])]
    blocks: dict[str, dict] = {}
    for alpha in MEASURED_ALPHAS:
        if not results:
            blocks[str(alpha)] = {"error": "no attack results"}
            continue
        try:
            measured, skipped, below_chance, _ = measure_strongest(results, alpha=alpha, strict=False,
                                                                   train_test_gap=_train_test_gap(model),
                                                                   dp_epsilon=model.get("target_epsilon"))
            blocks[str(alpha)] = {"measured": measured.model_dump(), "skipped": skipped,
                                  "below_chance": below_chance}
        except ValueError as e:
            # Routine: no attack reaches this operating point (inverted, unresolvable, ...). The message
            # is the whole story, so no traceback in the server log on every results request.
            _logger.debug("Cannot measure at alpha=%s: %s", alpha, e)
            blocks[str(alpha)] = {"error": f"Cannot measure at alpha={alpha}: {describe_exception(e, job_dir)}"}
        except Exception as e:  # noqa: BLE001 - surfaced per operating point rather than failing the request
            blocks[str(alpha)] = {"error": client_error(e, f"Cannot measure at alpha={alpha}", job_dir)}
    return blocks


@app.get("/jobs/{job_id}/results")
async def get_results(job_id: str) -> dict:
    job = _get_job(job_id)
    if job["status"] != JobStatus.done:
        raise HTTPException(status_code=425, detail=f"Job status: {job['status']}")
    results = job.get("results", [])
    # Tag each result with its originating job_id so the frontend can fetch
    # sample images from the correct dataset even in cross-session comparisons.
    for r in results:
        r["job_id"] = job_id
    # The measured blocks go on copies: they are derived, so they are never persisted with the job.
    # Computing them walks every attack's ROC data: in a worker thread, not on the event loop.
    measured = await run_in_threadpool(lambda: [_measured_blocks(r, _job_dir(job_id)) for r in results])
    return {"job_id": job_id, "results": [{**r, "measured": m} for r, m in zip(results, measured)]}


@app.post("/jobs/{job_id}/risk", response_model=RiskResponse)
async def assess_job_risk(job_id: str, req: RiskRequest) -> RiskResponse:
    """Assess use-case risk for a finished job's attack results.

    All scoring lives in leakpro.risk: this endpoint adapts the stored results, calls the library once
    per model, and returns the assessments untouched. Nothing here decides what is risky.
    """
    from leakpro.risk import UseCaseProfile, assess_risk, result_from_mapping  # noqa: PLC0415

    job = _get_job(job_id)
    if job["status"] != JobStatus.done:
        raise HTTPException(status_code=425, detail=f"Job status: {job['status']}")

    # req was validated as a UseCaseProfile on the way in; strip model_name so the profile echoed into
    # the assessment is exactly the library type.
    profile = UseCaseProfile(**req.model_dump(exclude={"model_name"}))

    assessments: dict[str, dict] = {}
    unassessable: dict[str, str] = {}
    models = list(job.get("results", []))

    def assess_all() -> None:
        # Pure computation over the stored results: runs in a worker thread, off the event loop.
        for model in models:
            name = model.get("model_name", "?")
            if req.model_name is not None and name != req.model_name:
                continue
            results = [result_from_mapping(a) for a in model.get("attacks", [])]
            if not results:
                unassessable[name] = "no attack results"
                continue
            try:
                assessment = assess_risk(
                    results,
                    profile,
                    num_train=model.get("num_train"),
                    train_test_gap=_train_test_gap(model),
                    dp_epsilon=model.get("target_epsilon"),
                    strict=False,
                )
                assessments[name] = assessment.model_dump()
            except Exception as e:  # noqa: BLE001 - surfaced per model rather than failing the request
                unassessable[name] = client_error(e, "Cannot assess risk", _job_dir(job_id))

    await run_in_threadpool(assess_all)
    if not assessments and not unassessable:
        raise HTTPException(status_code=404, detail="No models found for this job")
    return RiskResponse(job_id=job_id, assessments=assessments, unassessable=unassessable)


def _sample_path(job_id: str) -> Path:
    """The job's dataset file, or 404."""
    data_path = _get_job(job_id).get("data_path")
    if not data_path or not Path(data_path).exists():
        raise HTTPException(status_code=404, detail="Dataset not found")
    return Path(data_path)


async def _read_sample_or_404(job_id: str, render: Any) -> Any:
    """Run ``render`` (which reads one row with read_sample) in a worker thread; bad index -> 404."""
    try:
        return await run_in_threadpool(render)
    except IndexError as e:
        raise HTTPException(status_code=404, detail=f"No such sample: {e}") from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500,
                            detail=client_error(e, "Cannot read sample", _job_dir(job_id))) from e


@app.get("/jobs/{job_id}/sample_data/{index}")
async def get_sample_data(job_id: str, index: int):
    """Return tabular feature values for a single sample as JSON.

    Reads only that row (memory-mapped), in a worker thread, never the whole dataset.
    """
    data_path = _sample_path(job_id)

    def render() -> dict:
        import numpy as np
        import torch

        row, label, feature_names = read_sample(data_path, index)
        row = row.tolist() if isinstance(row, torch.Tensor) else np.asarray(row, dtype=float).tolist()
        if hasattr(label, "item"):
            label = label.item()
        if feature_names is not None and not isinstance(feature_names, list):
            feature_names = list(feature_names)
        return {"index": index, "label": int(label), "features": row, "feature_names": feature_names}

    return await _read_sample_or_404(job_id, render)


@app.get("/jobs/{job_id}/sample_image/{index}")
async def get_sample_image(job_id: str, index: int):
    """Return a single sample image from the job's dataset as PNG.

    Reads only that row (memory-mapped) and encodes it in a worker thread.
    """
    from fastapi.responses import Response

    data_path = _sample_path(job_id)

    def render() -> bytes:
        import io

        import numpy as np
        import torch
        from PIL import Image

        img, _, _ = read_sample(data_path, index)
        img = img.numpy() if isinstance(img, torch.Tensor) else np.asarray(img)
        if img.dtype != np.uint8:
            img = (np.array(img, dtype=np.float32) * 255).clip(0, 255).astype(np.uint8)
        # C×H×W → H×W×C
        if img.ndim == 3 and img.shape[0] in (1, 3, 4) and img.shape[1] > 4:
            img = img.transpose(1, 2, 0)
        if img.ndim == 3 and img.shape[2] == 1:
            img = img[:, :, 0]
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        return buf.getvalue()

    return Response(content=await _read_sample_or_404(job_id, render), media_type="image/png")


# ---------------------------------------------------------------------------
# WebSocket — live log stream
# ---------------------------------------------------------------------------

@app.websocket("/jobs/{job_id}/logs")
async def log_stream(websocket: WebSocket, job_id: str) -> None:
    # WebSockets bypass CORS entirely and browsers cannot set an Authorization
    # header on them, so both checks have to happen here, before accept().
    if not origin_is_allowed(websocket.headers.get("origin")):
        await websocket.close(code=4403)
        return
    if not token_is_valid(websocket.query_params.get("token")):
        await websocket.close(code=4401)
        return
    if job_id not in _jobs:
        await websocket.close(code=4004)
        return
    await websocket.accept()
    log = _job_logs[job_id]
    # Every client keeps its own cursor into the job's log, so several tabs all get every line.
    # ?since=<log_seq> (returned by /train and /start) skips older history, e.g. control lines of
    # an earlier run; without it the whole buffered history is replayed first.
    try:
        cursor = max(0, int(websocket.query_params.get("since", "0")))
    except ValueError:
        cursor = 0
    # ?kind=train: a training socket. Training never changes the job (audit) status, so such a
    # socket follows the log only and stays open until the client closes it (after its batch's
    # last __TRAIN_DONE__), even on a job whose audit is done or failed.
    follow_status = websocket.query_params.get("kind") != "train"
    disconnected = asyncio.ensure_future(_wait_for_disconnect(websocket))
    last_status: JobStatus | None = None

    async def send_new_lines() -> None:
        nonlocal cursor
        lines, cursor, dropped = log.read(cursor)
        if dropped:
            await websocket.send_text(f"… {dropped} earlier lines dropped")
        for line in lines:
            await websocket.send_text(line)

    try:
        while True:
            await send_new_lines()
            job = _jobs.get(job_id)
            if job is None:  # deleted while streaming
                await websocket.close(code=4004)
                return
            status = _job_status(job) if follow_status else None
            if status in (JobStatus.done, JobStatus.failed):
                await send_new_lines()  # lines written between the read and the status change
                await websocket.send_text(f"__STATUS__{status.value}")
                break
            # queued -> running, or back to pending when a queued audit is cancelled
            if status is not None and status != last_status:
                await websocket.send_text(f"__STATUS__{status.value}")
                last_status = status
            # Wake on the next line; the timeout re-checks the status. Never busy-polls the loop.
            waiter = asyncio.ensure_future(log.wait_async(cursor, timeout=1.0))
            done, _ = await asyncio.wait({waiter, disconnected}, return_when=asyncio.FIRST_COMPLETED)
            if disconnected in done:
                waiter.cancel()
                return
    except (WebSocketDisconnect, RuntimeError):
        pass  # the client went away while we were sending
    finally:
        disconnected.cancel()


async def _wait_for_disconnect(websocket: WebSocket) -> None:
    """Return when the client disconnects (the log stream never expects client messages)."""
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            return


# ---------------------------------------------------------------------------
# Serve React SPA (in production; dev uses Vite dev server)
# ---------------------------------------------------------------------------

_FRONTEND_DIST = Path(__file__).parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="static")
