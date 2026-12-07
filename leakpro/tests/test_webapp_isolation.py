#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Job isolation in the webapp backend (red-team finding F-10).

The path endpoints cannot read the job store, each job's log only gets that job's output, and every
WebSocket on a job gets every line (with history) instead of competing for one queue.
"""

import io
import logging
import os
import threading
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi", reason="webapp extras (fastapi) not installed")

from fastapi import HTTPException  # noqa: E402

from leakpro.utils.import_helper import Self  # noqa: E402


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated job store at tmp/jobs, with tmp/ as the only data root."""
    from leakpro.webapp.backend import main as backend_main
    from leakpro.webapp.backend import security

    jobs = tmp_path / "jobs"
    jobs.mkdir()
    for module in (backend_main, security):
        monkeypatch.setattr(module, "JOBS_ROOT", jobs)
    monkeypatch.setattr(security, "SPOOL_DIR", jobs / ".tmp")
    monkeypatch.setattr(security, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(security, "DATA_ROOTS", [tmp_path.resolve()])
    monkeypatch.setattr(backend_main, "_jobs", {})
    return tmp_path


class TestDataRoots:
    """confine() keeps the path endpoints out of the job store, whatever DATA_ROOTS says."""

    def test_job_store_spool_and_cache_are_denied(self: Self, store: Path) -> None:
        """Paths in the job store, spool or cache are refused even though a data root contains them."""
        from leakpro.webapp.backend.security import confine

        targets = [store / "jobs" / "B" / "data_converted.npz", store / "jobs" / ".tmp" / "upload",
                   store / "cache" / "cifar" / "x.npz"]
        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x")
            with pytest.raises(HTTPException) as err:
                confine(str(target))
            assert err.value.status_code == 400
        allowed = store / "examples" / "d.npz"
        allowed.parent.mkdir()
        allowed.write_bytes(b"x")
        assert confine(str(allowed)) == allowed.resolve()

    def test_symlink_into_job_store_is_denied(self: Self, store: Path) -> None:
        """A symlink from an allowed directory into the job store is resolved and refused."""
        from leakpro.webapp.backend.security import confine

        victim = store / "jobs" / "B"
        victim.mkdir()
        (victim / "data_converted.npz").write_bytes(b"x")
        link_dir = store / "examples"
        link_dir.mkdir()
        os.symlink(victim, link_dir / "innocent")
        with pytest.raises(HTTPException):
            confine(str(link_dir / "innocent" / "data_converted.npz"))

    def test_default_data_root_is_examples(self: Self) -> None:
        """Default DATA_ROOTS is <repo>/examples, so e.g. <repo>/.git/config is out of reach."""
        from leakpro.webapp.backend import security

        if os.environ.get("LEAKPRO_WEBAPP_DATA_ROOTS"):
            pytest.skip("LEAKPRO_WEBAPP_DATA_ROOTS is set in this environment")
        assert security.DATA_ROOTS == [(security._REPO_ROOT / "examples").resolve()]
        with pytest.raises(HTTPException):
            security.confine(str(security._REPO_ROOT / ".git" / "config"))
        with pytest.raises(HTTPException):
            security.confine(str(security._REPO_ROOT / "pyproject.toml"))

    def test_cross_job_dataset_read_is_refused(self: Self, store: Path) -> None:
        """The report's PoC: job A's data-path pointing at job B's converted dataset gets 400."""
        from fastapi.testclient import TestClient

        from leakpro.webapp.backend import security
        from leakpro.webapp.backend.main import app

        client = TestClient(app)
        auth = {"Authorization": f"Bearer {security.API_TOKEN}"}
        job_a = client.post("/jobs", headers=auth).json()["job_id"]
        job_b = client.post("/jobs", headers=auth).json()["job_id"]
        buf = io.BytesIO()
        np.savez(buf, data=np.random.rand(4, 3).astype(np.float32), targets=np.arange(4) % 2)
        buf.seek(0)
        assert client.post(f"/jobs/{job_b}/upload/data", headers=auth,
                           files={"file": ("d.npz", buf, "application/octet-stream")}).status_code == 200
        victim = store / "jobs" / job_b / "data_converted.npz"
        assert victim.exists()

        res = client.post(f"/jobs/{job_a}/data-path", headers=auth, json={"path": str(victim)})
        assert res.status_code == 400
        assert "job store" in res.json()["detail"]
        assert client.get(f"/jobs/{job_a}/sample_data/0", headers=auth).status_code == 404


class TestLogRouting:
    """Each job's log gets only its own print() output and leakpro log records."""

    def test_two_jobs_and_a_server_thread(self: Self) -> None:
        """Two worker threads print and log; each JobLog holds only its own lines, the server thread's neither."""
        from leakpro.webapp.backend import joblog

        logs = {name: joblog.JobLog(100) for name in ("a", "b")}
        barrier = threading.Barrier(2)

        def job(name: str) -> None:
            joblog.set_sink(logs[name].put)
            try:
                barrier.wait(5)  # both jobs are "running" at once
                print(f"print from {name}")  # noqa: T201
                logging.getLogger("leakpro.some.module").info("record from %s", name)
            finally:
                joblog.set_sink(None)

        joblog.install()  # pytest swaps sys.stdout per test phase, so install inside the test body
        try:
            threads = [threading.Thread(target=job, args=(n,)) for n in logs]
            for t in threads:
                t.start()
            for t in threads:
                t.join(10)
            print("print from the server")  # noqa: T201
            logging.getLogger("leakpro.some.module").info("record from the server")
        finally:
            joblog.uninstall()

        for name, other in (("a", "b"), ("b", "a")):
            lines = logs[name].read(0)[0]
            assert f"print from {name}" in lines
            assert any(line.endswith(f"record from {name}") for line in lines), lines
            assert not any(other in line.split()[-1] for line in lines), lines
            assert not any("server" in line for line in lines), lines


class TestRoutedStream:
    """The stdout router sends whole lines to a job's log and behaves like stdout otherwise."""

    def test_print_with_several_arguments_is_one_line(self: Self) -> None:
        """print() writes each argument separately; the job log still gets one line per print."""
        from leakpro.webapp.backend import joblog

        stream = joblog.ThreadRoutedStream(io.StringIO())
        lines: list[str] = []
        joblog.set_sink(lines.append)
        try:
            print("epoch", 3, "loss", 0.12, file=stream)  # noqa: T201
            print("progress", end="", file=stream, flush=True)  # noqa: T201
            print(" 50%", file=stream)  # noqa: T201
            print("no newline yet", end="", file=stream)  # noqa: T201
            assert lines == ["epoch 3 loss 0.12", "progress 50%"]
        finally:
            joblog.set_sink(None)
        assert lines == ["epoch 3 loss 0.12", "progress 50%", "no newline yet"]  # flushed when the sink goes

    def test_other_attributes_come_from_the_original_stream(self: Self) -> None:
        """buffer, reconfigure, line_buffering, ... are the real stdout's."""
        from leakpro.webapp.backend import joblog

        original = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        stream = joblog.ThreadRoutedStream(original)
        assert stream.buffer is original.buffer
        stream.reconfigure(line_buffering=True)
        assert stream.line_buffering is True
        with pytest.raises(AttributeError):
            stream.no_such_attribute  # noqa: B018


class TestBroadcast:
    """Every WebSocket on a job gets every line, in order, with history."""

    @pytest.fixture(autouse=True)
    def _client(self: Self, store: Path) -> None:
        from fastapi.testclient import TestClient

        from leakpro.webapp.backend import main as backend_main
        from leakpro.webapp.backend import security

        self.main = backend_main
        self.token = security.API_TOKEN
        with TestClient(backend_main.app) as client:
            self.client = client
            yield

    def _new_job(self: Self) -> str:
        return self.client.post("/jobs", headers={"Authorization": f"Bearer {self.token}"}).json()["job_id"]

    def _connect(self: Self, job_id: str, since: int | None = None, kind: str | None = None):  # noqa: ANN202
        query = (f"?token={self.token}" + (f"&since={since}" if since is not None else "")
                 + (f"&kind={kind}" if kind else ""))
        return self.client.websocket_connect(f"/jobs/{job_id}/logs{query}")

    @staticmethod
    def _receive_until(ws: object, last: str) -> list[str]:
        """Log lines received up to and including ``last`` (status messages left out)."""
        lines = []
        while True:
            msg = ws.receive_text()  # type: ignore[attr-defined]
            if msg.startswith("__STATUS__"):
                continue
            lines.append(msg)
            if msg == last:
                return lines

    def test_two_clients_get_every_line_and_late_client_gets_history(self: Self) -> None:
        """Two sockets both receive all lines in order; a socket that connects later gets the history."""
        job_id = self._new_job()
        log = self.main._job_logs[job_id]
        log.append("line 1")
        with self._connect(job_id) as ws1, self._connect(job_id) as ws2:
            for i in range(2, 6):
                log.append(f"line {i}")
            expected = [f"line {i}" for i in range(1, 6)]
            assert self._receive_until(ws1, "line 5") == expected
            assert self._receive_until(ws2, "line 5") == expected
        with self._connect(job_id) as late:
            assert self._receive_until(late, "line 5") == expected

    def test_since_skips_older_history(self: Self) -> None:
        """?since=<log_seq> starts the stream at that point (e.g. a new training batch)."""
        job_id = self._new_job()
        log = self.main._job_logs[job_id]
        log.append("__TRAIN_DONE__old|ready")
        since = log.seq
        log.append("new line")
        with self._connect(job_id, since=since) as ws:
            assert self._receive_until(ws, "new line") == ["new line"]

    def test_overflow_reports_dropped_lines(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A client behind the ring buffer gets one 'N earlier lines dropped' marker, then the rest."""
        monkeypatch.setattr(self.main, "LOG_LINES", 3)
        job_id = self._new_job()
        log = self.main._job_logs[job_id]
        for i in range(1, 6):
            log.append(f"line {i}")
        with self._connect(job_id) as ws:
            assert self._receive_until(ws, "line 5") == ["… 2 earlier lines dropped", "line 3", "line 4", "line 5"]

    def test_finished_job_sends_status_and_closes(self: Self) -> None:
        """When the job is done, the stream ends with __STATUS__done after the remaining lines."""
        from leakpro.webapp.backend.models import JobStatus

        job_id = self._new_job()
        self.main._job_logs[job_id].append("last line")
        self.main._jobs[job_id]["status"] = JobStatus.done
        with self._connect(job_id) as ws:
            assert ws.receive_text() == "last line"
            assert ws.receive_text() == "__STATUS__done"

    @pytest.mark.parametrize("status", ["done", "failed"])
    def test_training_socket_streams_on_finished_job(self: Self, status: str) -> None:
        """?kind=train follows the log only: training after a finished audit still streams."""
        from leakpro.webapp.backend.models import JobStatus

        job_id = self._new_job()
        self.main._jobs[job_id]["status"] = JobStatus(status)
        log = self.main._job_logs[job_id]
        since = log.seq
        with self._connect(job_id, since=since, kind="train") as ws:
            log.append("__TRAIN_START__m1")
            log.append("__TRAIN_DONE__m1|ready")
            assert ws.receive_text() == "__TRAIN_START__m1"
            assert ws.receive_text() == "__TRAIN_DONE__m1|ready"


def test_job_log_redacts_server_paths(tmp_path: Path) -> None:
    """A job's log is client-visible: paths in the job become relative, other absolute paths hidden."""
    from leakpro.webapp.backend import joblog

    log = joblog.JobLog(10, job_dir=tmp_path / "job1")
    log.put(f"Loaded population dataset from {tmp_path}/job1/data_converted.npz")
    log.put("cannot open /srv/secret/weights.pt; see https://example.org/a/b (epoch 1/3)")
    lines, _, _ = log.read(0)
    assert lines == ["Loaded population dataset from data_converted.npz",
                     "cannot open <server path>; see https://example.org/a/b (epoch 1/3)"]


def test_startup_banner_states_trust_model() -> None:
    """The banner tells the operator that the token grants access to every job."""
    from leakpro.webapp.backend.security import startup_banner

    banner = startup_banner()
    assert "every job" in banner and "do not share the token" in banner
