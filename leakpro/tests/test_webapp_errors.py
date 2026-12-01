#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Client-visible errors never carry tracebacks or server paths (red-team finding F-09).

Errors keep the exception type and the user-relevant message, with paths inside the job directory
made relative and every other absolute path redacted. The full traceback is logged server-side
under an error id that the client sees too.
"""

import io
import json
import logging
import queue
import re
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi", reason="webapp extras (fastapi) not installed")

from leakpro.utils.import_helper import Self  # noqa: E402

SECRET = "/home/someone/secret/x.py"
# An absolute path anywhere in client-visible text (URLs such as https://... are not paths).
_ABS_PATH = re.compile(r"(?<![\w.:/])/(?:home|usr|srv|tmp|opt|var|root|app|data|site-packages)\b|site-packages")
_ERROR_ID = re.compile(r"error id ([0-9a-f]{6})")


def _library_failure() -> None:
    """Raise from inside library code with an absolute server path in the message."""
    Path(SECRET).read_text()  # FileNotFoundError raised in pathlib's frames, naming SECRET


def _assert_client_safe(text: str, caplog: pytest.LogCaptureFixture, exc_type: str = "FileNotFoundError") -> None:
    """No path or traceback in ``text``; it names the type and an id whose server record has the traceback."""
    assert SECRET not in text and not _ABS_PATH.search(text), text
    assert "Traceback (most recent call last)" not in text, text
    assert exc_type in text, text
    match = _ERROR_ID.search(text)
    assert match, text
    records = [r for r in caplog.records if match.group(1) in r.getMessage()]
    assert records and any(r.exc_info for r in records), "no server log record carries the traceback"


class TestRedaction:
    """Unit tests for the path cleaning behind every client-visible error."""

    def test_paths_inside_job_dir_become_relative(self: Self, tmp_path: Path) -> None:
        """A path in the job directory is shown relative to it, so the operator can find the file."""
        from leakpro.webapp.backend.errors import redact_paths

        job = tmp_path / "jobs" / "abc"
        assert redact_paths(f"failed in {job}/models/m1/arch.py", job) == "failed in models/m1/arch.py"
        assert redact_paths(f"cwd is {job}", job) == "cwd is ."

    def test_other_absolute_paths_are_redacted(self: Self) -> None:
        """Server paths outside the job, POSIX or Windows-looking, become '<server path>'."""
        from leakpro.webapp.backend.errors import redact_paths

        assert redact_paths(f"No such file: '{SECRET}'") == "No such file: '<server path>'"
        assert redact_paths("in /usr/lib/python3.11/site-packages/torch/nn/x.py, line 3") == \
            "in <server path>, line 3"
        assert redact_paths(r"open C:\Users\bob\model.pt failed") == "open <server path> failed"
        assert redact_paths("path=/srv/data/x.npz") == "path=<server path>"

    def test_ordinary_text_is_untouched(self: Self) -> None:
        """URLs, relative paths and fractions are not paths to hide."""
        from leakpro.webapp.backend.errors import redact_paths

        text = "see https://github.com/aidotse/LeakPro/blob/main/MIGRATING_FROM_PICKLE.md; a/b and 1/2"
        assert redact_paths(text) == text
        # The division operators in Python's own error messages are not paths.
        for text in ("unsupported operand type(s) for /: 'str' and 'int'",
                     "unsupported operand type(s) for //: 'int' and 'str'", "a / b", "a // b"):
            assert redact_paths(text) == text
        assert redact_paths("//host/share/x.pt") == "<server path>"

    def test_truncation_and_newlines(self: Self) -> None:
        """Messages are one line and bounded."""
        from leakpro.webapp.backend.errors import MAX_MESSAGE_CHARS, clean_message

        assert clean_message("line one\n  line two") == "line one line two"
        long = clean_message("x" * 5000)
        assert len(long) == MAX_MESSAGE_CHARS and long.endswith("…")

    def test_empty_message_is_omitted(self: Self, caplog: pytest.LogCaptureFixture) -> None:
        """An exception without a message gives '<context>: <Type> (error id ...)'."""
        from leakpro.webapp.backend.errors import client_error

        with caplog.at_level(logging.ERROR, logger="leakpro.webapp"):
            text = client_error(ValueError(), "Something failed")
        assert re.fullmatch(r"Something failed: ValueError \(error id [0-9a-f]{6}\)", text), text

    def test_client_error_logs_full_traceback(self: Self, caplog: pytest.LogCaptureFixture) -> None:
        """The client gets type + cleaned message + id; the server log gets the traceback under that id."""
        from leakpro.webapp.backend.errors import client_error

        with caplog.at_level(logging.ERROR, logger="leakpro.webapp"):
            try:
                _library_failure()
            except FileNotFoundError as e:
                text = client_error(e, "Could not read")
        assert text.startswith("Could not read: FileNotFoundError: ")
        assert "<server path>" in text
        _assert_client_safe(text, caplog)

    def test_user_code_traceback_keeps_only_job_frames(self: Self, tmp_path: Path,
                                                       caplog: pytest.LogCaptureFixture) -> None:
        """Only frames in the job directory are shown, relative, with line numbers and source."""
        from leakpro.webapp.backend.errors import user_code_traceback

        arch = tmp_path / "arch.py"
        arch.write_text("import json\n\ndef build():\n    return json.loads('{not json')\n")
        namespace: dict = {}
        exec(compile(arch.read_text(), str(arch), "exec"), namespace)  # noqa: S102 - test fixture
        with caplog.at_level(logging.ERROR, logger="leakpro.webapp"):
            try:
                namespace["build"]()
            except json.JSONDecodeError as e:
                text = user_code_traceback(e, tmp_path, "Training failed")
        assert 'File "arch.py", line 4, in build' in text
        assert "return json.loads('{not json')" in text
        assert "JSONDecodeError" in text
        assert str(tmp_path) not in text and "json/decoder.py" not in text and "/json/" not in text
        assert _ERROR_ID.search(text)

    def test_user_code_traceback_falls_back_without_user_frames(self: Self, tmp_path: Path,
                                                                caplog: pytest.LogCaptureFixture) -> None:
        """A failure entirely in library code gets the one-line client_error form."""
        from leakpro.webapp.backend.errors import user_code_traceback

        with caplog.at_level(logging.ERROR, logger="leakpro.webapp"):
            try:
                _library_failure()
            except FileNotFoundError as e:
                text = user_code_traceback(e, tmp_path, "Audit failed")
        assert "\n" not in text and text.startswith("Audit failed: FileNotFoundError")
        _assert_client_safe(text, caplog)


def test_job_log_handler_drops_tracebacks() -> None:
    """Library records reach the job log stream without traceback text; server diagnostics not at all."""
    from leakpro.webapp.backend import joblog

    lines: list[str] = []
    handler = joblog.JobLogHandler()
    lib_logger, server_logger = logging.getLogger("leakpro.test_lib"), logging.getLogger("leakpro.webapp")
    lib_logger.addHandler(handler)
    server_logger.addHandler(handler)
    joblog.set_sink(lines.append)  # this thread acts as a job's worker
    try:
        try:
            _library_failure()
        except FileNotFoundError:
            lib_logger.exception("library step failed")
            server_logger.exception("server-side diagnostic")
    finally:
        joblog.set_sink(None)
        lib_logger.removeHandler(handler)
        server_logger.removeHandler(handler)
    assert len(lines) == 1 and "library step failed" in lines[0], lines
    assert "Traceback" not in lines[0] and SECRET not in lines[0]


class _WithClient:
    """A test client against an isolated job store."""

    @pytest.fixture(autouse=True)
    def _isolated_jobs(self: Self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                       caplog: pytest.LogCaptureFixture) -> None:
        from fastapi.testclient import TestClient

        from leakpro.webapp.backend import main as backend_main
        from leakpro.webapp.backend import security

        monkeypatch.setattr(backend_main, "JOBS_ROOT", tmp_path)
        monkeypatch.setattr(backend_main, "_jobs", {})
        caplog.set_level(logging.ERROR, logger="leakpro.webapp")
        self.main = backend_main
        self.jobs_root = tmp_path
        self.client = TestClient(backend_main.app)
        self.auth = {"Authorization": f"Bearer {security.API_TOKEN}"}

    def _new_job(self: Self) -> str:
        return self.client.post("/jobs", headers=self.auth).json()["job_id"]

    def _upload_npz(self: Self, job_id: str, n: int = 6) -> None:
        buf = io.BytesIO()
        np.savez(buf, data=np.random.rand(n, 4).astype(np.float32), targets=np.arange(n) % 2)
        buf.seek(0)
        res = self.client.post(f"/jobs/{job_id}/upload/data", headers=self.auth,
                               files={"file": ("d.npz", buf, "application/octet-stream")})
        assert res.status_code == 200, res.text


class TestEndpointErrors(_WithClient):
    """Every endpoint from the F-09 table returns cleaned errors."""

    def _done_job(self: Self) -> str:
        from leakpro.webapp.backend.models import JobStatus

        job_id = self._new_job()
        attack = {"attack_name": "rmia", "roc_auc": 0.6, "tpr_at_fpr": {}, "fpr": [0.0, 1.0],
                  "tpr": [0.0, 1.0], "signal_values": [0.1, 0.9], "true_labels": [0, 1], "audit_indices": None}
        self.main._jobs[job_id].update(status=JobStatus.done, results=[
            {"model_name": "target", "source": "upload", "dpsgd": False, "num_train": 10, "attacks": [attack]}])
        return job_id

    def test_sample_data(self: Self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        """/sample_data: a read failure is a cleaned 500."""
        job_id = self._new_job()
        self._upload_npz(job_id)
        monkeypatch.setattr(self.main, "read_sample", lambda _p, _i: _library_failure())
        res = self.client.get(f"/jobs/{job_id}/sample_data/0", headers=self.auth)
        assert res.status_code == 500
        _assert_client_safe(res.json()["detail"], caplog)

    def test_results(self: Self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        """/results: per-operating-point errors are cleaned."""
        import leakpro.risk

        job_id = self._done_job()
        monkeypatch.setattr(leakpro.risk, "measure_strongest", lambda *a, **k: _library_failure())
        res = self.client.get(f"/jobs/{job_id}/results", headers=self.auth)
        assert res.status_code == 200, res.text
        for block in res.json()["results"][0]["measured"].values():
            _assert_client_safe(block["error"], caplog)

    def test_results_routine_errors_are_not_logged_as_errors(self: Self, monkeypatch: pytest.MonkeyPatch,
                                                            caplog: pytest.LogCaptureFixture) -> None:
        """/results: an operating point no attack reaches is reported, without an ERROR record per request."""
        import leakpro.risk
        from leakpro.risk.vulnerability import UnresolvableOperatingPointError

        def unresolvable(*_a: object, **_k: object) -> None:
            raise UnresolvableOperatingPointError(f"no attack reaches this FPR (see {SECRET})")

        job_id = self._done_job()
        monkeypatch.setattr(leakpro.risk, "measure_strongest", unresolvable)
        caplog.set_level(logging.DEBUG, logger="leakpro.webapp")
        res = self.client.get(f"/jobs/{job_id}/results", headers=self.auth)
        assert res.status_code == 200, res.text
        for alpha, block in res.json()["results"][0]["measured"].items():
            assert block["error"] == (f"Cannot measure at alpha={alpha}: UnresolvableOperatingPointError: "
                                      "no attack reaches this FPR (see <server path>)")
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING], caplog.text

    def test_risk(self: Self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        """/risk: per-model errors are cleaned."""
        import leakpro.risk

        job_id = self._done_job()
        monkeypatch.setattr(leakpro.risk, "assess_risk", lambda *a, **k: _library_failure())
        res = self.client.post(f"/jobs/{job_id}/risk", headers=self.auth, json={"tolerated_fpr": 0.01})
        assert res.status_code == 200, res.text
        _assert_client_safe(res.json()["unassessable"]["target"], caplog)

    def test_csv_parse_error(self: Self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        """Data upload: pandas errors are cleaned, the context text is kept."""
        import pandas as pd

        job_id = self._new_job()
        monkeypatch.setattr(pd, "read_csv", lambda *_a, **_k: _library_failure())
        res = self.client.post(f"/jobs/{job_id}/upload/data", headers=self.auth,
                               files={"file": ("d.csv", b"a,b\n1,2\n", "text/csv")})
        assert res.status_code == 400
        detail = res.json()["detail"]
        assert detail.startswith("Could not parse .csv file: FileNotFoundError")
        _assert_client_safe(detail, caplog)

    def test_status_after_audit_failure(self: Self, monkeypatch: pytest.MonkeyPatch,
                                        caplog: pytest.LogCaptureFixture) -> None:
        """/status and the audit log stream: a library failure is cleaned, the traceback stays server-side."""
        from leakpro.webapp.backend import worker

        job_id = self._new_job()
        job_dir = self.jobs_root / job_id
        (job_dir / "models" / "m").mkdir(parents=True)
        (job_dir / "models" / "m" / "model_metadata.json").write_text("{}")
        job = self.main._jobs[job_id]
        job["models"] = [{"name": "m"}]
        monkeypatch.setattr(worker.yaml, "dump", lambda *_a, **_k: _library_failure())
        log_q: queue.Queue = queue.Queue()
        worker.run_audit_job(job_id, job_dir, job, log_q)

        assert job["status"] == "failed"
        status = self.client.get(f"/jobs/{job_id}/status", headers=self.auth).json()
        _assert_client_safe(status["error"], caplog)
        lines = list(log_q.queue)
        failure = [ln for ln in lines if "FAILED" in ln]
        assert failure, lines
        for line in lines:
            assert SECRET not in line and not _ABS_PATH.search(line), line
        # /status and the log stream refer to the same server log record.
        assert _ERROR_ID.search(status["error"]).group(1) in failure[0]


class TestUserCodeErrors(_WithClient):
    """Failures in uploaded code show the operator's own frames, relative, and nothing else."""

    def test_check_reports_arch_line(self: Self, caplog: pytest.LogCaptureFixture) -> None:
        """/check with an arch.py that raises on line 3: arch.py, line 3 and the message; no server path."""
        job_id = self._new_job()
        arch = b"import torch.nn as nn\n\nraise ValueError('bad width in " + SECRET.encode() + b"')\n"
        res = self.client.post(f"/jobs/{job_id}/upload/arch", headers=self.auth,
                               files={"file": ("arch.py", arch, "text/x-python")})
        assert res.status_code == 200
        caplog.set_level(logging.ERROR, logger="leakpro.webapp.checker")
        res = self.client.post(f"/jobs/{job_id}/check", params={"model_name": "m"}, headers=self.auth)
        assert res.status_code == 200, res.text
        error = res.json()["error"]
        assert res.json()["ok"] is False
        assert 'File "arch.py", line 3' in error and "ValueError: bad width in <server path>" in error
        assert str(self.jobs_root) not in error and "_leakpro_check_runner" not in error
        assert SECRET not in error and not _ABS_PATH.search(error), error
        # The full traceback (with the runner's absolute path) is in the server log under the same id.
        eid = _ERROR_ID.search(error).group(1)
        logged = [r.getMessage() for r in caplog.records if eid in r.getMessage()]
        assert logged and "Traceback (most recent call last)" in logged[0]
        assert "_leakpro_check_runner.py" in logged[0]

    def test_training_failure_log(self: Self) -> None:
        """Training: the log stream shows the arch.py frame only; train.log keeps the full traceback."""
        job_id = self._new_job()
        self._upload_npz(job_id, n=24)
        arch = (b"import torch.nn as nn\n\nclass Net(nn.Module):\n    def __init__(self, num_classes=2):\n"
                b"        super().__init__()\n        raise RuntimeError('cannot open " + SECRET.encode() + b"')\n")
        assert self.client.post(f"/jobs/{job_id}/upload/arch", headers=self.auth,
                                files={"file": ("arch.py", arch, "text/x-python")}).status_code == 200
        res = self.client.post(f"/jobs/{job_id}/train", headers=self.auth,
                               json={"name": "m1", "epochs": 1, "batch_size": 8})
        assert res.status_code == 200, res.text

        job_log = self.main._job_logs[job_id]
        lines, cursor = [], res.json()["log_seq"]
        deadline = time.monotonic() + 120
        while not (lines and lines[-1].startswith("__TRAIN_DONE__")):
            if time.monotonic() > deadline:
                pytest.fail("training did not finish; log so far:\n" + "\n".join(lines))
            job_log.wait(cursor, timeout=1)
            new, cursor, _ = job_log.read(cursor)
            lines += new
        text = "\n".join(lines)
        assert "[train] FAILED m1" in text
        assert 'File "arch.py", line 6, in __init__' in text
        assert "RuntimeError: cannot open <server path>" in text
        assert SECRET not in text and not _ABS_PATH.search(text) and str(self.jobs_root) not in text, text
        assert "Traceback (most recent call last)" not in text

        train_log = (self.jobs_root / job_id / "models" / "m1" / "train.log").read_text()
        assert "Traceback (most recent call last)" in train_log and str(self.jobs_root / job_id) in train_log


def test_check_runner_without_leakpro_reports_it(tmp_path: Path) -> None:
    """The /check subprocess cannot import leakpro: a clear JSON error, not 'produced no result'."""
    import subprocess
    import sys

    from leakpro.webapp.backend.checker import _RUNNER_SCRIPT

    runner = tmp_path / "_leakpro_check_runner.py"
    runner.write_text(_RUNNER_SCRIPT)
    # Hide leakpro from the subprocess, as when the backend runs from a checkout that is not installed.
    launcher = (
        "import runpy, sys\n"
        "class _NoLeakpro:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'leakpro' or name.startswith('leakpro.'):\n"
        "            raise ModuleNotFoundError(\"No module named 'leakpro'\", name='leakpro')\n"
        "sys.meta_path.insert(0, _NoLeakpro())\n"
        "sys.argv = sys.argv[1:]\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )
    out = subprocess.run([sys.executable, "-c", launcher, str(runner), str(tmp_path / "arch.py"), "none", "[2]",  # noqa: S603
                          "none", str(tmp_path)], capture_output=True, text=True, timeout=120)
    result = json.loads(out.stdout.strip())
    assert result["ok"] is False
    assert "could not import leakpro (ModuleNotFoundError: leakpro)" in result["error"], result
    assert str(tmp_path) not in result["error"]
