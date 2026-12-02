#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Blast-radius limits for code the webapp runs (red-team findings F-08, F-24).

The /check subprocess gets no credentials and cannot leave processes behind, the token can come from
a file and never stays in the environment, and runtime downloads go to the cache dir instead of the
(read-only in the container) source tree.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Iterator

import pytest

pytest.importorskip("fastapi", reason="webapp extras (fastapi) not installed")

from leakpro.utils.import_helper import Self  # noqa: E402

if TYPE_CHECKING:
    from leakpro.webapp.backend.models import CompatResult


def _process_gone(pid: int) -> bool:
    """True once ``pid`` has exited (a zombie waiting for its reaper counts as exited)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    try:
        return Path(f"/proc/{pid}/status").read_text().split("State:")[1].split()[0] == "Z"
    except (OSError, IndexError):
        return False


def _wait_gone(pid: int, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _process_gone(pid):
            return True
        time.sleep(0.1)
    return False


class TestCheckerSubprocess:
    """run_check: scrubbed environment, process-group kill."""

    def _run(self: Self, tmp_path: Path, arch_source: str) -> CompatResult:
        from leakpro.webapp.backend.checker import run_check

        arch = tmp_path / "arch.py"
        arch.write_text(arch_source)
        return run_check(arch_path=arch, weights_path=None, data_shape=[4])

    def test_environment_has_no_credentials(self: Self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The token and anything credential-like is not passed on; PATH, CUDA and thread settings are."""
        secrets = ("LEAKPRO_WEBAPP_TOKEN", "FOO_TOKEN", "AWS_SECRET_ACCESS_KEY", "MY_API_KEY", "DB_PASSWORD",
                   "GOOGLE_APPLICATION_CREDENTIALS", "DATABASE_URL", "GH_PAT", "OPENAI_APIKEY",
                   "AZURE_STORAGE_CONNECTION_STRING", "SSH_AUTH_SOCK", "MINIO_ACCESS_KEY_ID",
                   "MONGO_URI", "MLFLOW_TRACKING_URI", "SMTP_PASS", "MYSQL_PWD", "HF_TOKEN")
        for name in secrets:
            monkeypatch.setenv(name, "x")
        # Proxy settings stay unless they carry a user name and password.
        monkeypatch.setenv("HTTPS_PROXY", "http://alice:s3cret@proxy.internal:3128")
        monkeypatch.setenv("all_proxy", "bob:pw@socks.internal:1080")
        monkeypatch.setenv("HTTP_PROXY", "http://proxy.internal:3128")
        monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        monkeypatch.setenv("OMP_NUM_THREADS", "2")
        monkeypatch.setenv("PYTHONNOUSERSITE", "1")
        dump = tmp_path / "env.json"
        result = self._run(tmp_path, f"import json, os\njson.dump(dict(os.environ), open({str(dump)!r}, 'w'))\n")
        assert result.ok is False  # no nn.Module in this arch.py; the environment dump is what matters
        env = json.loads(dump.read_text())
        for leaked in (*secrets, "HTTPS_PROXY", "all_proxy"):
            assert leaked not in env, leaked
        assert env.get("PATH") and env.get("CUDA_VISIBLE_DEVICES") == "0" and env.get("OMP_NUM_THREADS") == "2"
        assert env.get("HTTP_PROXY") == "http://proxy.internal:3128" and env.get("NO_PROXY")
        assert env.get("PYTHONNOUSERSITE") == "1"  # the image's protection reaches the check too

    def test_timeout_kills_grandchildren(self: Self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         caplog: pytest.LogCaptureFixture) -> None:
        """A check that spawns a process and hangs: on timeout the whole process group is killed.

        What it wrote to stderr is logged server-side under the error id the message shows.
        """
        import logging

        from leakpro.webapp.backend import checker

        # Long enough for the runner to import torch and arch.py to write the PID file on a slow runner.
        monkeypatch.setattr(checker, "CHECK_TIMEOUT_S", 15)
        pid_file = tmp_path / "grandchild.pid"
        with caplog.at_level(logging.ERROR, logger="leakpro.webapp.checker"):
            result = self._run(tmp_path, (
                "import subprocess, sys, time\n"
                f"p = subprocess.Popen([{sys.executable!r}, '-c', 'import time; time.sleep(120)'])\n"
                f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
                "print('HANGING-IN-ARCH', file=sys.stderr, flush=True)\n"
                "time.sleep(120)\n"))
        assert result.ok is False and "timed out" in result.error
        assert pid_file.exists(), "the check timed out before arch.py ran; CHECK_TIMEOUT_S is too short"
        assert _wait_gone(int(pid_file.read_text())), "the grandchild survived the timeout"
        eid = result.error.split("error id ")[1].rstrip(")")
        logged = [r.getMessage() for r in caplog.records if eid in r.getMessage()]
        assert logged and "HANGING-IN-ARCH" in logged[0]

    def test_shutdown_kills_running_checks(self: Self, tmp_path: Path) -> None:
        """kill_running_checks (run when the backend stops) ends a check that is still running."""
        import threading

        from leakpro.webapp.backend import checker

        pid_file = tmp_path / "child.pid"
        results = []
        worker = threading.Thread(target=lambda: results.append(self._run(tmp_path, (
            "import subprocess, sys, time\n"
            f"p = subprocess.Popen([{sys.executable!r}, '-c', 'import time; time.sleep(120)'])\n"
            f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
            "time.sleep(120)\n"))))
        worker.start()
        deadline = time.monotonic() + 60
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert pid_file.exists(), "the check did not start"
        checker.kill_running_checks()
        worker.join(30)
        assert not worker.is_alive() and results and results[0].ok is False
        assert _wait_gone(int(pid_file.read_text())), "the check's child survived the shutdown"
        assert not checker._running

    def test_finished_check_leaves_no_background_process(self: Self, tmp_path: Path) -> None:
        """A process left running by a check that completed is killed with the group too.

        The background process inherits the check's stdout and stderr: the check still ends when its
        own process exits, not when the last holder of its output closes it.
        """
        pid_file = tmp_path / "background.pid"
        started = time.monotonic()
        result = self._run(tmp_path, (
            "import subprocess, sys\n"
            f"p = subprocess.Popen([{sys.executable!r}, '-c', 'import time; time.sleep(120)'])\n"
            f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
            "import torch.nn as nn\n"
            "class Net(nn.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n"
            "        self.fc = nn.Linear(4, 2)\n"
            "    def forward(self, x):\n"
            "        return self.fc(x)\n"))
        assert result.ok is True, result.error
        assert time.monotonic() - started < 30, "the check waited for the background process"
        assert _wait_gone(int(pid_file.read_text())), "the background process outlived the check"


class TestTokenConfiguration:
    """Token sources and environment scrubbing (read at import time, so the module is reloaded)."""

    @pytest.fixture(autouse=True)
    def _restore_security_module(self: Self) -> Iterator[None]:
        from leakpro.webapp.backend import security

        self.security = security
        # reload() re-runs the module in its own namespace: put the original objects back afterwards,
        # so later tests see the token and settings that main.py imported, not a fresh random token.
        saved = dict(vars(security))
        yield
        vars(security).clear()
        vars(security).update(saved)

    def _load(self: Self, monkeypatch: pytest.MonkeyPatch, **env: str) -> ModuleType:
        for key in [k for k in os.environ if k.startswith("LEAKPRO_WEBAPP_")]:
            monkeypatch.delenv(key)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        return importlib.reload(self.security)

    def test_token_file_wins(self: Self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        token_file = tmp_path / "token"
        token_file.write_text("  from-the-file\n")
        security = self._load(monkeypatch, LEAKPRO_WEBAPP_TOKEN_FILE=str(token_file),
                              LEAKPRO_WEBAPP_TOKEN="from-the-env")
        assert security.API_TOKEN == "from-the-file" and security.TOKEN_WAS_GENERATED is False

    def test_env_token_and_generated_token(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert self._load(monkeypatch, LEAKPRO_WEBAPP_TOKEN="from-the-env").API_TOKEN == "from-the-env"
        security = self._load(monkeypatch)
        assert security.TOKEN_WAS_GENERATED is True and len(security.API_TOKEN) >= 32

    def test_token_file_with_byte_order_mark(self: Self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A UTF-8 BOM (PowerShell's Out-File -Encoding utf8) is not part of the token."""
        token_file = tmp_path / "token"
        token_file.write_bytes(b"\xef\xbb\xbfwith-a-bom\r\n")
        assert self._load(monkeypatch, LEAKPRO_WEBAPP_TOKEN_FILE=str(token_file)).API_TOKEN == "with-a-bom"

    def test_blank_token_file_setting_stops_startup(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A token-file setting of only whitespace is an error, not a silent fallback; empty means unset."""
        with pytest.raises(RuntimeError, match="set but blank"):
            self._load(monkeypatch, LEAKPRO_WEBAPP_TOKEN_FILE="   ", LEAKPRO_WEBAPP_TOKEN="fallback")
        assert self._load(monkeypatch, LEAKPRO_WEBAPP_TOKEN_FILE="", LEAKPRO_WEBAPP_TOKEN="env").API_TOKEN == "env"

    @pytest.mark.parametrize("problem", ["empty", "missing", "directory"])
    def test_bad_token_file_stops_startup(self: Self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                          problem: str) -> None:
        path = tmp_path / "token"
        if problem == "empty":
            path.write_text(" \n")
        elif problem == "directory":
            path.mkdir()
        with pytest.raises(RuntimeError, match="LEAKPRO_WEBAPP_TOKEN_FILE"):
            self._load(monkeypatch, LEAKPRO_WEBAPP_TOKEN_FILE=str(path), LEAKPRO_WEBAPP_TOKEN="fallback")

    def test_settings_are_removed_from_the_environment(self: Self, tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
        """After import no LEAKPRO_WEBAPP_* variable is left for child processes to inherit."""
        security = self._load(monkeypatch, LEAKPRO_WEBAPP_TOKEN="secret-token",
                              LEAKPRO_WEBAPP_MAX_QUEUED="3", LEAKPRO_WEBAPP_JOBS_DIR=str(tmp_path))
        assert not [k for k in os.environ if k.startswith("LEAKPRO_WEBAPP_")]
        assert security.API_TOKEN == "secret-token" and security.MAX_QUEUED == 3
        assert security.JOBS_ROOT == tmp_path


def _train_fallback_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data_path: str | None = None,
                        corrupt_legacy: bool = False) -> tuple[list[tuple[str, bool]], list[str]]:
    """Train a model on a fresh job with CIFAR10 replaced by a recorder; ``(CIFAR10 calls, log lines)``.

    The fake accepts the dataset location (then stops the training with a ValueError, as there is no
    real data) unless ``corrupt_legacy``: then opening a copy without downloading fails the way
    torchvision fails on a partial copy.
    """
    import torchvision
    from fastapi.testclient import TestClient

    from leakpro.webapp.backend import main as backend_main
    from leakpro.webapp.backend import security

    calls = []

    def fake_cifar(root: str, download: bool = False, **_kwargs: object) -> None:
        calls.append((root, download))
        if corrupt_legacy and not download:
            raise RuntimeError("Dataset not found or corrupted. You can use download=True to download it")
        raise ValueError("stop: no real dataset in tests")

    monkeypatch.setattr(torchvision.datasets, "CIFAR10", fake_cifar)
    monkeypatch.setattr(backend_main, "JOBS_ROOT", tmp_path / "jobs")
    (tmp_path / "jobs").mkdir()
    monkeypatch.setattr(backend_main, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(backend_main, "_jobs", {})
    client = TestClient(backend_main.app)
    auth = {"Authorization": f"Bearer {security.API_TOKEN}"}
    job_id = client.post("/jobs", headers=auth).json()["job_id"]
    if data_path is not None:
        backend_main._jobs[job_id]["data_path"] = data_path
    res = client.post(f"/jobs/{job_id}/train", headers=auth, json={"name": "m1", "epochs": 1})
    assert res.status_code == 200, res.text

    log, cursor, lines = backend_main._job_logs[job_id], res.json()["log_seq"], []
    deadline = time.monotonic() + 60
    while not (lines and lines[-1].startswith("__TRAIN_DONE__")):
        assert time.monotonic() < deadline, "\n".join(lines)
        log.wait(cursor, timeout=1)
        new, cursor, _ = log.read(cursor)
        lines += new
    return calls, lines


def test_cifar_download_goes_to_cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The built-in CIFAR-10 fallback downloads into LEAKPRO_WEBAPP_CACHE_DIR, not the source tree."""
    from leakpro.webapp.backend import main as backend_main

    monkeypatch.setattr(backend_main, "_LEGACY_CIFAR_DIR", tmp_path / "no-legacy-copy")
    calls, _ = _train_fallback_job(tmp_path, monkeypatch)
    assert calls == [(str(tmp_path / "cache" / "cifar"), True)]
    assert (tmp_path / "cache" / "cifar").is_dir()


def test_cifar_reuses_copy_in_examples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A complete CIFAR-10 copy where earlier versions downloaded it is used read-only, without a download."""
    from leakpro.webapp.backend import main as backend_main

    legacy = tmp_path / "examples-data"
    (legacy / "cifar-10-batches-py").mkdir(parents=True)
    monkeypatch.setattr(backend_main, "_LEGACY_CIFAR_DIR", legacy)
    calls, _ = _train_fallback_job(tmp_path, monkeypatch)
    assert calls == [(str(legacy), False)]
    assert not (tmp_path / "cache" / "cifar").exists()


def test_partial_cifar_copy_falls_back_to_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A partial old copy (fails torchvision's check) is skipped: the dataset is downloaded into the cache."""
    from leakpro.webapp.backend import main as backend_main

    legacy = tmp_path / "examples-data"
    (legacy / "cifar-10-batches-py").mkdir(parents=True)
    monkeypatch.setattr(backend_main, "_LEGACY_CIFAR_DIR", legacy)
    calls, lines = _train_fallback_job(tmp_path, monkeypatch, corrupt_legacy=True)
    assert calls == [(str(legacy), False), (str(tmp_path / "cache" / "cifar"), True)]
    assert any("incomplete" in line for line in lines), "\n".join(lines)


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root can write anywhere")
def test_unwritable_jobs_dir_stops_startup(tmp_path: Path) -> None:
    """A jobs folder the backend cannot write (a volume left owned by root) stops startup with the fix."""
    from leakpro.webapp.backend.main import _require_writable

    jobs = tmp_path / "jobs"
    jobs.mkdir()
    jobs.chmod(0o500)
    try:
        with pytest.raises(RuntimeError, match="not writable.*Upgrading an existing deployment"):
            _require_writable(jobs, "LEAKPRO_WEBAPP_JOBS_DIR")
    finally:
        jobs.chmod(0o700)
    _require_writable(jobs, "LEAKPRO_WEBAPP_JOBS_DIR")  # writable again: no error, nothing left behind
    assert list(jobs.iterdir()) == []


def test_missing_dataset_fails_instead_of_cifar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A job whose dataset file is gone fails; it is never trained on CIFAR-10 instead."""
    calls, lines = _train_fallback_job(tmp_path, monkeypatch, data_path=str(tmp_path / "gone" / "dataset.pkl"))
    assert calls == []
    assert any("FAILED m1" in line for line in lines), "\n".join(lines)
    assert any("dataset is missing" in line for line in lines), "\n".join(lines)
