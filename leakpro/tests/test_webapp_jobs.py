#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Job scheduling in the webapp backend (red-team finding F-05).

Training and audits use separate worker pools, so queued trainings cannot starve an audit. Work that
waits for a worker is ``queued`` (cancellable), the number of waiting tasks is bounded (429), and
each worker thread's ``print`` output goes to its own job's log.
"""

import json
import threading
import time
from pathlib import Path
from typing import Callable

import pytest

pytest.importorskip("fastapi", reason="webapp extras (fastapi) not installed")

from leakpro.utils.import_helper import Self  # noqa: E402


def _wait_for(cond: Callable[[], bool], timeout: float = 30.0, what: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return
        time.sleep(0.02)
    pytest.fail(f"timed out waiting for {what}")


def _drain(q: object) -> list[str]:
    """Every line currently buffered in a job's log."""
    return q.read(0)[0]  # type: ignore[attr-defined]


class _Jobs:
    """A test client against an isolated job store, with worker bodies held at a gate.

    ``gate`` blocks the patched training and audit bodies until the test releases it, so tests can
    observe queued/running states. Teardown always releases it and waits for the pools to drain.
    """

    @pytest.fixture(autouse=True)
    def _setup(self: Self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from fastapi.testclient import TestClient

        from leakpro.webapp.backend import main as backend_main
        from leakpro.webapp.backend import security, worker

        monkeypatch.setattr(backend_main, "JOBS_ROOT", tmp_path)
        monkeypatch.setattr(backend_main, "_jobs", {})
        self.main = backend_main
        self.jobs_root = tmp_path
        self.gate = threading.Event()
        self.auth = {"Authorization": f"Bearer {security.API_TOKEN}"}
        self.train_marker: str | None = None
        self.audit_marker: str | None = None

        def slow_load_dataset(_path: Path) -> None:
            # Training body: runs in the training worker right after it starts.
            if self.train_marker:
                print(self.train_marker)  # noqa: T201 - routed to this job's log
            self.gate.wait(60)
            raise RuntimeError("stopped by test")

        def slow_handler_cls(*_a: object) -> None:
            # Audit body: runs in the audit worker after it set the job to running.
            if self.audit_marker:
                print(self.audit_marker)  # noqa: T201 - routed to this job's log
            self.gate.wait(60)
            raise RuntimeError("stopped by test")

        monkeypatch.setattr(backend_main, "load_dataset", slow_load_dataset)
        monkeypatch.setattr(worker, "_get_handler_cls", slow_handler_cls)
        with TestClient(backend_main.app) as client:  # runs lifespan: installs the stdout router
            self.client = client
            yield
            self.gate.set()
            _wait_for(lambda: not backend_main._futures, what="worker pools to drain")

    # -- helpers -------------------------------------------------------------------------------
    def new_job(self: Self) -> str:
        """A job with a (dummy) dataset and one model ready for audit."""
        job_id = self.client.post("/jobs", headers=self.auth).json()["job_id"]
        job_dir = self.jobs_root / job_id
        data = job_dir / "data_converted.npz"
        data.write_bytes(b"not read: load_dataset is patched")
        (job_dir / "models" / "m").mkdir(parents=True)
        (job_dir / "models" / "m" / "model_metadata.json").write_text("{}")
        job = self.main._jobs[job_id]
        job["data_path"] = str(data)
        job["models"] = [{"name": "m", "status": "ready"}]
        return job_id

    def train(self: Self, job_id: str, name: str):  # noqa: ANN201
        return self.client.post(f"/jobs/{job_id}/train", headers=self.auth,
                                json={"name": name, "epochs": 1, "batch_size": 8})

    def start(self: Self, job_id: str):  # noqa: ANN201
        return self.client.post(f"/jobs/{job_id}/start", headers=self.auth)

    def status(self: Self, job_id: str) -> str:
        return self.client.get(f"/jobs/{job_id}/status", headers=self.auth).json()["status"]

    def model_status(self: Self, job_id: str, name: str) -> str:
        return next(m["status"] for m in self.main._jobs[job_id]["models"] if m["name"] == name)


class TestNoStarvation(_Jobs):
    """The F-05 repro: four trainings must not keep an audit from starting."""

    def test_audit_starts_while_trainings_are_queued(self: Self) -> None:
        """4 slow trainings + 1 /start: the audit runs while trainings are still running/queued."""
        train_job = self.new_job()
        for i in range(4):
            assert self.train(train_job, f"t{i}").status_code == 200
        _wait_for(lambda: self.model_status(train_job, "t0") == "training", what="first training")

        audit_job = self.new_job()
        res = self.start(audit_job)
        assert res.status_code == 200, res.text
        _wait_for(lambda: self.status(audit_job) == "running", what="audit to start")

        statuses = [self.model_status(train_job, f"t{i}") for i in range(4)]
        assert statuses == ["training", "queued", "queued", "queued"]


class TestQueuedStatus(_Jobs):
    """/start and /train report queued; queued work can be cancelled, running work cannot."""

    def test_audit_queued_then_running_and_cancel(self: Self) -> None:
        """Queued audit: 409 on a second /start, cancellable (-> pending); running audit: 409 on cancel."""
        first, second = self.new_job(), self.new_job()
        assert self.start(first).json()["status"] == "queued"
        _wait_for(lambda: self.status(first) == "running", what="first audit to start")

        res = self.start(second)
        assert res.status_code == 200
        assert {k: res.json()[k] for k in ("ok", "status", "queue_position")} == \
            {"ok": True, "status": "queued", "queue_position": 1}
        assert self.status(second) == "queued"
        assert self.client.get(f"/jobs/{second}/status", headers=self.auth).json()["queue_position"] == 1
        assert self.start(second).status_code == 409
        assert self.start(first).status_code == 409

        res = self.client.post(f"/jobs/{second}/cancel", headers=self.auth)
        assert res.status_code == 200 and res.json()["status"] == "pending"
        assert self.status(second) == "pending"
        assert json.loads((self.jobs_root / second / "state.json").read_text())["status"] == "pending"

        res = self.client.post(f"/jobs/{first}/cancel", headers=self.auth)
        assert res.status_code == 409 and "cannot be cancelled" in res.json()["detail"]

    def test_training_queued_and_cancel(self: Self) -> None:
        """Queued training is cancellable (-> error 'cancelled'); a running one is not."""
        job_id = self.new_job()
        assert self.train(job_id, "a").json()["status"] == "queued"
        _wait_for(lambda: self.model_status(job_id, "a") == "training", what="training to start")
        res = self.train(job_id, "b")
        assert {k: res.json()[k] for k in ("ok", "model_name", "status", "queue_position")} == \
            {"ok": True, "model_name": "b", "status": "queued", "queue_position": 1}
        assert self.model_status(job_id, "b") == "queued"
        assert self.train(job_id, "b").status_code == 409  # already queued

        res = self.client.post(f"/jobs/{job_id}/models/b/cancel", headers=self.auth)
        assert res.status_code == 200
        model_b = next(m for m in self.main._jobs[job_id]["models"] if m["name"] == "b")
        assert model_b["status"] == "error" and model_b["error"] == "cancelled"
        assert "__TRAIN_DONE__b|cancelled" in _drain(self.main._job_logs[job_id])

        res = self.client.post(f"/jobs/{job_id}/models/a/cancel", headers=self.auth)
        assert res.status_code == 409 and "cannot be cancelled" in res.json()["detail"]

    def test_queue_limit(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        """More waiting tasks than LEAKPRO_WEBAPP_MAX_QUEUED get 429; the job is left as it was."""
        monkeypatch.setattr(self.main, "MAX_QUEUED", 2)
        running = self.new_job()
        self.start(running)
        _wait_for(lambda: self.status(running) == "running", what="audit to start")
        waiting = [self.new_job() for _ in range(3)]
        assert self.start(waiting[0]).status_code == 200
        assert self.start(waiting[1]).status_code == 200
        res = self.start(waiting[2])
        assert res.status_code == 429
        assert self.status(waiting[2]) == "pending"

        train_job = self.new_job()
        assert self.train(train_job, "a").status_code == 200
        _wait_for(lambda: self.model_status(train_job, "a") == "training", what="training to start")
        assert [self.train(train_job, n).status_code for n in ("b", "c", "d")] == [200, 200, 429]
        assert [m["name"] for m in self.main._jobs[train_job]["models"]] == ["m", "a", "b", "c"]


class TestAuditEnd(_Jobs):
    """How an audit ends: final lines before the final status, and every way out fails the job."""

    def test_failure_lines_come_before_failed_status(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When the job turns failed (and the log stream would close), its traceback is already logged."""
        job_id = self.new_job()
        real_save = self.main._save_job
        log_at_failure: list[str] = []

        def save(jid: str) -> None:
            if jid == job_id and self.main._jobs[jid].get("status") == "failed" and not log_at_failure:
                log_at_failure.extend(_drain(self.main._job_logs[jid]))
            real_save(jid)

        monkeypatch.setattr(self.main, "_save_job", save)
        self.start(job_id)
        self.gate.set()
        _wait_for(lambda: self.status(job_id) == "failed", what="audit to fail")
        assert any(line.startswith("[worker] FAILED") for line in log_at_failure), log_at_failure

    def test_sys_exit_in_uploaded_code_fails_the_job(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        """sys.exit() in handler.py: the job fails (not 'running' forever) and can be restarted and deleted."""
        from leakpro.webapp.backend import worker

        def exiting_handler_cls(*_a: object) -> None:
            raise SystemExit(3)

        monkeypatch.setattr(worker, "_get_handler_cls", exiting_handler_cls)
        job_id = self.new_job()
        self.start(job_id)
        _wait_for(lambda: self.status(job_id) == "failed", what="audit to fail")
        status = self.client.get(f"/jobs/{job_id}/status", headers=self.auth).json()
        assert "SystemExit" in status["error"]
        _wait_for(lambda: not self.main._futures, what="the audit worker to finish")
        assert self.start(job_id).status_code == 200  # can be started again
        _wait_for(lambda: self.status(job_id) == "failed", what="second audit to fail")
        _wait_for(lambda: not self.main._futures, what="the audit worker to finish")
        assert self.client.delete(f"/jobs/{job_id}", headers=self.auth).status_code == 200

    def test_sys_exit_in_training_marks_the_model_failed(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        def exiting_load_dataset(_path: Path) -> None:
            raise SystemExit(1)

        monkeypatch.setattr(self.main, "load_dataset", exiting_load_dataset)
        job_id = self.new_job()
        self.train(job_id, "a")
        _wait_for(lambda: self.model_status(job_id, "a") == "error", what="training to fail")
        _wait_for(lambda: "__TRAIN_DONE__a|error" in _drain(self.main._job_logs[job_id]), what="__TRAIN_DONE__")

    def test_rejected_start_keeps_the_earlier_error(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        """/start answered 429: the failed job keeps its status and the reason it failed."""
        monkeypatch.setattr(self.main, "MAX_QUEUED", 1)
        running, waiting, failed = self.new_job(), self.new_job(), self.new_job()
        self.start(running)
        _wait_for(lambda: self.status(running) == "running", what="audit to start")
        assert self.start(waiting).status_code == 200
        self.main._jobs[failed].update(status="failed", error="Audit failed: earlier reason")
        assert self.start(failed).status_code == 429
        status = self.client.get(f"/jobs/{failed}/status", headers=self.auth).json()
        assert status["status"] == "failed" and status["error"] == "Audit failed: earlier reason"


class TestStdoutRouting(_Jobs):
    """print() output goes to the job whose worker thread printed it."""

    def test_training_and_audit_logs_stay_separate(self: Self) -> None:
        """A training and an audit running at once: each job's log holds only its own marker."""
        from leakpro.webapp.backend import joblog

        # The lifespan installs the router at startup, but pytest swaps its own capture stream into
        # sys.stdout at the start of every test phase, so install it again for the test body.
        joblog.install()
        try:
            self.train_marker, self.audit_marker = "TRAIN-MARKER-7f3", "AUDIT-MARKER-9c1"
            train_job, audit_job = self.new_job(), self.new_job()
            self.train(train_job, "a")
            self.start(audit_job)
            _wait_for(lambda: self.train_marker in _drain(self.main._job_logs[train_job])
                      and self.audit_marker in _drain(self.main._job_logs[audit_job]), what="both markers")
            print("MAIN-THREAD-MARKER")  # noqa: T201 - not a job thread: reaches neither job
            assert self.audit_marker not in _drain(self.main._job_logs[train_job])
            assert self.train_marker not in _drain(self.main._job_logs[audit_job])
            for job_id in (train_job, audit_job):
                assert "MAIN-THREAD-MARKER" not in _drain(self.main._job_logs[job_id])
            # The training's print also lands in its train.log on disk.
            train_log = self.jobs_root / train_job / "models" / "a" / "train.log"
            assert self.train_marker in train_log.read_text()
        finally:
            joblog.uninstall()

    def test_other_threads_print_normally(self: Self, capsys: pytest.CaptureFixture) -> None:
        """Outside a job, stdout still reaches the real console."""
        print("plain server output")  # noqa: T201
        assert "plain server output" in capsys.readouterr().out


def test_restart_restores_queued_as_pending(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A persisted queued audit comes back pending; queued/training models come back as errors."""
    from leakpro.webapp.backend import main as backend_main
    from leakpro.webapp.backend.models import JobStatus

    monkeypatch.setattr(backend_main, "JOBS_ROOT", tmp_path)
    monkeypatch.setattr(backend_main, "_jobs", {})
    job_dir = tmp_path / "abc"
    job_dir.mkdir()
    (job_dir / "state.json").write_text(json.dumps({
        "status": "queued", "created_at": "2026-01-01T00:00:00+00:00",
        "models": [{"name": "q", "status": "queued"}, {"name": "t", "status": "training"},
                   {"name": "r", "status": "ready"}]}))
    backend_main._load_jobs()
    job = backend_main._jobs["abc"]
    assert job["status"] == JobStatus.pending
    assert [m["status"] for m in job["models"]] == ["error", "error", "ready"]
