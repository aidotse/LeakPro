"""Model compatibility check: runs the uploaded arch.py in a separate subprocess.

Not a sandbox (see :func:`run_check`): a timeout plus a process-group kill, and an environment
without the webapp's settings or credentials.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import logging
import os
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import uuid
from pathlib import Path
from typing import BinaryIO

from .errors import client_error, new_error_id
from .models import CompatResult

logger = logging.getLogger("leakpro.webapp.checker")


_RUNNER_SCRIPT = textwrap.dedent("""
import sys, json, importlib.util, traceback, pathlib
import torch
import torch.nn.functional as F

arch_path    = sys.argv[1]
weights_path = sys.argv[2]
shape_json   = sys.argv[3]
data_path    = sys.argv[4]
job_dir      = sys.argv[5]

data_shape = json.loads(shape_json)

# Client-visible errors keep only the frames in the operator's own files (relative to the job
# directory) and redact every other path; the full traceback goes to stderr, which the server logs.
try:
    from leakpro.webapp.backend.errors import clean_message, format_user_traceback
except Exception as _ie:
    # Without leakpro there is no path cleaning: report only the type and the missing module name.
    traceback.print_exc()
    _missing = getattr(_ie, "name", None)
    print(json.dumps({"ok": False, "error": (
        f"The compatibility check could not import leakpro ({type(_ie).__name__}"
        + (f": {_missing}" if _missing else "")
        + "); install leakpro in the Python environment the webapp backend runs in.")}))
    sys.exit(0)

try:
    spec = importlib.util.spec_from_file_location("user_arch", arch_path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    import torch.nn as nn
    import inspect
    candidates = [
        v for v in vars(mod).values()
        if isinstance(v, type) and issubclass(v, nn.Module) and v is not nn.Module
    ]
    if not candidates:
        raise ValueError("No nn.Module subclass found in arch file")

    # --- Priority 1: init_params from model_metadata.json (plain JSON, never unpickled) ---
    init_params = {}
    if weights_path != "none":
        meta_path = pathlib.Path(weights_path).parent / "model_metadata.json"
        if meta_path.exists():
            try:
                # Decode tagged entries (tensors, dtypes, torch.nn classes) the way MIAMetaDataSchema does,
                # so the constructor gets the same arguments as in the audit.
                from leakpro.utils.safe_io import normalize_param
                init_params = normalize_param(
                    json.loads(meta_path.read_text()).get("init_params") or {}, "init_params")
            except Exception:
                init_params = {}

    # --- Priority 2: auto-detect from state dict (no metadata yet) ---
    # weights_only=True only: a file holding anything but tensors is rejected, never unpickled.
    _cached_state = None
    if not init_params and weights_path != "none":
        try:
            _cached_state = torch.load(weights_path, map_location="cpu", weights_only=True)
        except Exception:
            pass
        if isinstance(_cached_state, dict) and "state_dict" in _cached_state:
            _cached_state = _cached_state["state_dict"]
        if isinstance(_cached_state, dict):
            _sd = _cached_state
            _auto = {}
            for _key in ("fc.weight", "classifier.weight", "head.weight"):
                if _key in _sd:
                    _auto["num_classes"] = int(_sd[_key].shape[0])
                    break
            # WideResNet: fc.weight shape = [num_classes, 64 * widen_factor]
            if "block1.layer.0.conv1.weight" in _sd and "fc.weight" in _sd:
                _last_ch = int(_sd["fc.weight"].shape[1])
                _auto["widen_factor"] = max(1, _last_ch // 64)
                _n = len(set(k.split(".")[2] for k in _sd if k.startswith("block1.layer.")))
                _auto["depth"] = _n * 6 + 4
                _auto.setdefault("dropRate", 0.0)
            if _auto:
                init_params = _auto

    # --- Pick the class that accepts all detected init_params keys ---
    cls = candidates[-1]
    if init_params:
        for _cls in candidates:
            _sig = set(inspect.signature(_cls.__init__).parameters) - {"self"}
            if set(init_params.keys()).issubset(_sig):
                cls = _cls
                break

    # --- Instantiate: try init_params, fill missing required args with common defaults ---
    def _try_init(c, params):
        try:
            return c(**params)
        except TypeError:
            return None

    model = _try_init(cls, init_params)
    if model is None:
        _COMMON = {"num_classes": 10, "depth": 28, "widen_factor": 2, "dropRate": 0.0, "in_channels": 3}
        kwargs = dict(init_params)
        for _name, _param in inspect.signature(cls.__init__).parameters.items():
            if _name == "self":
                continue
            if _param.default is inspect.Parameter.empty and _name not in kwargs:
                kwargs[_name] = _COMMON.get(_name, 10)
        model = cls(**kwargs)
    model.eval()

    if weights_path != "none":
        # Reuse cached state dict if already loaded during auto-detection
        if _cached_state is not None:
            state = _cached_state
        else:
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
        if isinstance(state, dict):
            model.load_state_dict(state, strict=False)

    dummy = torch.randn(1, *data_shape)
    with torch.no_grad():
        out = model(dummy)

    param_count = sum(p.numel() for p in model.parameters())
    result = {
        "ok": True,
        "input_shape": list(data_shape),
        "output_shape": list(out.shape[1:]),
        "param_count": param_count,
    }

    # Optional: run 2 real data samples through the model. The dataset is loaded
    # and normalised by the same code the training path uses (dataio.load_dataset),
    # so this check sees exactly the tensors the model will be trained on.
    if data_path != "none":
        try:
            from leakpro.webapp.backend.dataio import load_dataset
            dataset = load_dataset(pathlib.Path(data_path))
            sample_outputs = []
            for i in range(min(2, len(dataset))):
                x, y = dataset[i]
                x = torch.as_tensor(x, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    logits = model(x)
                probs = F.softmax(logits, dim=1)
                top1 = int(probs.argmax(dim=1).item())
                conf = round(float(probs.max(dim=1).values.item()), 4)
                true_label = int(y) if y is not None else None
                sample_outputs.append({
                    "sample": i,
                    "top1_class": top1,
                    "confidence": conf,
                    "true_label": true_label,
                })
            result["sample_outputs"] = sample_outputs
        except Exception as _se:
            # The main check passed; report why the sample pass did not, never hide it.
            traceback.print_exc()
            result["sample_outputs"] = None
            _msg = clean_message(str(_se), job_dir)
            result["sample_error"] = f"{type(_se).__name__}: {_msg}" if _msg else type(_se).__name__
    print(json.dumps(result))
except Exception as _e:
    traceback.print_exc()
    _user_tb = format_user_traceback(_e, job_dir, exclude=[__file__])
    if _user_tb is None:
        _msg = clean_message(str(_e), job_dir)
        _user_tb = f"{type(_e).__name__}: {_msg}" if _msg else type(_e).__name__
    print(json.dumps({"ok": False, "error": _user_tb}))
""")


#: Wall-clock limit for one compatibility check, in seconds.
CHECK_TIMEOUT_S = 60

# Environment variables never passed to the check subprocess: the webapp's own settings (the token
# among them) and anything that looks like a credential or a URL that may embed one (DATABASE_URL).
# Case-insensitive. A denylist, so that the CUDA, threading and Python settings torch needs still
# reach the check; a credential under an unusual name can still get through.
_SECRET_ENV = re.compile(
    r"^LEAKPRO_WEBAPP_|^AWS_|^AZURE_|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|API_?KEY|_KEY$|_KEY_ID$"
    r"|_PAT$|_DSN$|_URL$|_URI$|_PASS$|_PWD$|CONNECTION_STRING",
    re.IGNORECASE,
)
# Proxy settings (HTTP_PROXY, https_proxy, ...) stay, since a check may need them to download weights,
# unless their value embeds a user name and password ("http://user:pass@proxy:3128").
_PROXY_ENV = re.compile(r"_PROXY$", re.IGNORECASE)
_HAS_USERINFO = re.compile(r"^(?:[a-z][a-z0-9+.-]*://)?[^/@\s]+@", re.IGNORECASE)


def _child_env() -> dict[str, str]:
    """This process's environment minus webapp settings and credentials (PATH, HOME, CUDA_* stay).

    The check therefore also lacks credentials that training and audits have, such as ``HF_TOKEN``:
    an ``arch.py`` that downloads gated weights while it is imported fails the check.
    """
    return {k: v for k, v in os.environ.items()
            if not _SECRET_ENV.search(k) and not (_PROXY_ENV.search(k) and _HAS_USERINFO.search(v))}


def _kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL the subprocess's whole process group, so processes it spawned die with it."""
    if hasattr(os, "killpg"):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    else:  # pragma: no cover - no process groups on Windows
        proc.kill()


def _has_exited(proc: subprocess.Popen) -> bool:
    """True once the subprocess has exited, *without* reaping it where the platform allows.

    While the exited leader is unreaped its pid, which is also the process group id, cannot be
    reused, so a following :func:`_kill_group` cannot hit an unrelated process group.
    """
    if hasattr(os, "waitid"):
        try:
            return os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is not None
        except ChildProcessError:  # already reaped
            return True
    return proc.poll() is not None  # pragma: no cover - no waitid (Windows)


def _wait_and_kill_group(proc: subprocess.Popen) -> None:
    """Wait for the check, then kill its process group, so no process it started outlives it.

    Waits for the check process itself, not for its output pipes to close: output goes to files, so
    a background process that inherited them cannot hold the check open. Raises
    ``subprocess.TimeoutExpired`` after CHECK_TIMEOUT_S, once the group is killed and reaped.
    """
    deadline = time.monotonic() + CHECK_TIMEOUT_S
    timed_out = False
    while not _has_exited(proc):
        if time.monotonic() >= deadline:
            timed_out = True
            break
        time.sleep(0.05)
    try:
        # Kill before reaping: until proc.wait() the leader's pid (= the group id) stays allocated.
        _kill_group(proc)
        if timed_out:
            proc.kill()  # in case the check moved itself into another process group
    finally:
        proc.wait()
    if timed_out:
        raise subprocess.TimeoutExpired(proc.args, CHECK_TIMEOUT_S)


def _read_output(stream: BinaryIO) -> str:
    """Return everything the check wrote to ``stream`` (a temporary file), decoded as UTF-8."""
    stream.seek(0)
    return stream.read().decode("utf-8", errors="replace")


# Checks whose subprocess is running, so their process groups can be killed when the backend stops:
# with start_new_session=True a Ctrl+C on the backend no longer reaches them.
_running: set[subprocess.Popen] = set()
_running_lock = threading.Lock()


def kill_running_checks() -> None:
    """Kill the process group of every check that is still running (called when the backend stops)."""
    with _running_lock:
        procs = list(_running)
    for proc in procs:
        _kill_group(proc)


# Also on interpreter exit, for a backend that stops without running its shutdown hooks (a second Ctrl+C).
atexit.register(kill_running_checks)


def run_check(
    arch_path: Path,
    weights_path: Path | None,
    data_shape: list[int],
    data_path: Path | None = None,
) -> CompatResult:
    """Run the compatibility check in a separate subprocess and return its result.

    The subprocess runs the uploaded ``arch.py``. It is **not a sandbox**: it runs as the same user
    with the same file system and network access. What it does provide: its own process group
    (killed as a whole after CHECK_TIMEOUT_S, and after the check ends, so processes ``arch.py``
    starts do not linger, unless they leave the group with ``setsid``), and an environment without
    the webapp's settings or other credentials.
    """
    job_dir = Path(arch_path).parent
    # One runner file per call: checks run in worker threads, so two on one job can overlap, and
    # each deletes its own runner when it is done.
    runner = job_dir / f"_leakpro_check_runner_{uuid.uuid4().hex}.py"
    runner.write_text(_RUNNER_SCRIPT)
    cmd = [
        sys.executable,
        str(runner),
        str(arch_path),
        str(weights_path) if weights_path else "none",
        json.dumps(data_shape),
        str(data_path) if data_path is not None else "none",
        str(job_dir),
    ]
    try:
        # Output goes to temporary files, not pipes: the check is over when its process exits, even
        # if a process it started still holds the inherited stdout/stderr.
        with tempfile.TemporaryFile() as out_file, tempfile.TemporaryFile() as err_file:
            proc = subprocess.Popen(  # noqa: S603
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=out_file,
                stderr=err_file,
                env=_child_env(),
                start_new_session=True,  # own process group, so the whole tree can be killed
            )
            with _running_lock:
                _running.add(proc)
            try:
                _wait_and_kill_group(proc)
                timed_out = False
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                with _running_lock:
                    _running.discard(proc)
            stdout, stderr = _read_output(out_file), _read_output(err_file)
        if timed_out:
            # What the check printed before it was killed shows where it hung: server log only.
            eid = new_error_id()
            logger.error("Compatibility check timed out after %ss (error id %s); subprocess stderr:\n%s",
                         CHECK_TIMEOUT_S, eid, stderr)
            return CompatResult(ok=False, error=f"Compatibility check timed out (>{CHECK_TIMEOUT_S}s) (error id {eid})")
        raw = stdout.strip()
        data = json.loads(raw) if raw else None
        if data is None or not data.get("ok") or data.get("sample_error"):
            # The subprocess's stderr holds the full traceback: server log only, tied to the client
            # message by the error id.
            eid = new_error_id()
            logger.error("Compatibility check failed (error id %s); subprocess stderr:\n%s", eid, stderr)
            if data is None:
                return CompatResult(ok=False, error=f"The compatibility check produced no result (error id {eid})")
            for key in ("error", "sample_error"):
                if data.get(key):
                    data[key] = f"{data[key]} (error id {eid})"
        return CompatResult(**data)
    except Exception as e:
        return CompatResult(ok=False, error=client_error(e, "Compatibility check failed", job_dir))
    finally:
        runner.unlink(missing_ok=True)
