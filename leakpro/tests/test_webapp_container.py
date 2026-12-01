#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Blast-radius limits for code the webapp runs (red-team findings F-08, F-24).

The /check subprocess gets no credentials and cannot leave processes behind, the token can come from
a file and never stays in the environment, and runtime downloads go to the cache dir instead of the
(read-only in the container) source tree.
"""

import importlib
import json
import os
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi", reason="webapp extras (fastapi) not installed")

from leakpro.utils.import_helper import Self  # noqa: E402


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

    def _run(self: Self, tmp_path: Path, arch_source: str):  # noqa: ANN202
        from leakpro.webapp.backend.checker import run_check

        arch = tmp_path / "arch.py"
        arch.write_text(arch_source)
        return run_check(arch_path=arch, weights_path=None, data_shape=[4])

    def test_environment_has_no_credentials(self: Self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The token and anything credential-like is not passed on; PATH and CUDA settings are."""
        for name, value in [("LEAKPRO_WEBAPP_TOKEN", "t0ken"), ("FOO_TOKEN", "x"), ("AWS_SECRET_ACCESS_KEY", "x"),
                            ("MY_API_KEY", "x"), ("DB_PASSWORD", "x"), ("CUDA_VISIBLE_DEVICES", "0")]:
            monkeypatch.setenv(name, value)
        dump = tmp_path / "env.json"
        result = self._run(tmp_path, f"import json, os\njson.dump(dict(os.environ), open({str(dump)!r}, 'w'))\n")
        assert result.ok is False  # no nn.Module in this arch.py; the environment dump is what matters
        env = json.loads(dump.read_text())
        for leaked in ("LEAKPRO_WEBAPP_TOKEN", "FOO_TOKEN", "AWS_SECRET_ACCESS_KEY", "MY_API_KEY", "DB_PASSWORD"):
            assert leaked not in env, leaked
        assert env.get("PATH") and env.get("CUDA_VISIBLE_DEVICES") == "0"

    def test_timeout_kills_grandchildren(self: Self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A check that spawns a process and hangs: on timeout the whole process group is killed."""
        from leakpro.webapp.backend import checker

        monkeypatch.setattr(checker, "CHECK_TIMEOUT_S", 2)
        pid_file = tmp_path / "grandchild.pid"
        result = self._run(tmp_path, (
            "import subprocess, sys, time\n"
            f"p = subprocess.Popen([{sys.executable!r}, '-c', 'import time; time.sleep(120)'])\n"
            f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
            "time.sleep(120)\n"))
        assert result.ok is False and "timed out" in result.error
        assert _wait_gone(int(pid_file.read_text())), "the grandchild survived the timeout"

    def test_finished_check_leaves_no_background_process(self: Self, tmp_path: Path) -> None:
        """A process left running by a check that completed is killed with the group too."""
        pid_file = tmp_path / "background.pid"
        result = self._run(tmp_path, (
            "import subprocess, sys\n"
            f"p = subprocess.Popen([{sys.executable!r}, '-c', 'import time; time.sleep(120)'],\n"
            "                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
            "import torch.nn as nn\n"
            "class Net(nn.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n"
            "        self.fc = nn.Linear(4, 2)\n"
            "    def forward(self, x):\n"
            "        return self.fc(x)\n"))
        assert result.ok is True, result.error
        assert _wait_gone(int(pid_file.read_text())), "the background process outlived the check"


class TestTokenConfiguration:
    """Token sources and environment scrubbing (read at import time, so the module is reloaded)."""

    @pytest.fixture(autouse=True)
    def _restore_security_module(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        from leakpro.webapp.backend import security

        self.security = security
        yield
        # Reload with no LEAKPRO_WEBAPP_* set, so later tests see the default configuration again.
        for key in [k for k in os.environ if k.startswith("LEAKPRO_WEBAPP_")]:
            monkeypatch.delenv(key)
        importlib.reload(security)

    def _load(self: Self, monkeypatch: pytest.MonkeyPatch, **env: str):  # noqa: ANN202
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


def test_cifar_download_goes_to_cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The built-in CIFAR-10 fallback downloads into LEAKPRO_WEBAPP_CACHE_DIR, not the source tree."""
    import torchvision
    from fastapi.testclient import TestClient

    from leakpro.webapp.backend import main as backend_main
    from leakpro.webapp.backend import security

    roots = []

    def fake_cifar(root: str, **_kwargs: object) -> None:
        roots.append(root)
        raise RuntimeError("no download in tests")

    monkeypatch.setattr(torchvision.datasets, "CIFAR10", fake_cifar)
    monkeypatch.setattr(backend_main, "JOBS_ROOT", tmp_path / "jobs")
    (tmp_path / "jobs").mkdir()
    monkeypatch.setattr(backend_main, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(backend_main, "_jobs", {})
    client = TestClient(backend_main.app)
    auth = {"Authorization": f"Bearer {security.API_TOKEN}"}
    job_id = client.post("/jobs", headers=auth).json()["job_id"]  # no dataset: the CIFAR fallback
    res = client.post(f"/jobs/{job_id}/train", headers=auth, json={"name": "m1", "epochs": 1})
    assert res.status_code == 200, res.text

    log, cursor, lines = backend_main._job_logs[job_id], res.json()["log_seq"], []
    deadline = time.monotonic() + 60
    while not (lines and lines[-1].startswith("__TRAIN_DONE__")):
        assert time.monotonic() < deadline, "\n".join(lines)
        log.wait(cursor, timeout=1)
        new, cursor, _ = log.read(cursor)
        lines += new
    assert roots == [str(tmp_path / "cache" / "cifar")]
    assert (tmp_path / "cache" / "cifar").is_dir()
