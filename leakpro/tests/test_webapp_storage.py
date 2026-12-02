#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Upload limits and storage management in the webapp backend (red-team findings F-06, F-25).

The upload cap is enforced while the body is received (before it is spooled to disk), uploads and
copies keep a free-space reserve, jobs can be deleted (and optionally expire), and an oversized
re-upload never destroys the previous file.
"""

import asyncio
import collections
import json
import tempfile
from concurrent.futures import Future
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("fastapi", reason="webapp extras (fastapi) not installed")

from fastapi import HTTPException  # noqa: E402

from leakpro.utils.import_helper import Self  # noqa: E402

MiB = 1024 * 1024
_Usage = collections.namedtuple("_Usage", "total used free")


class _WithClient:
    @pytest.fixture(autouse=True)
    def _isolated_jobs(self: Self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from fastapi.testclient import TestClient

        from leakpro.webapp.backend import main as backend_main
        from leakpro.webapp.backend import security

        jobs = tmp_path / "jobs"
        jobs.mkdir()
        monkeypatch.setattr(backend_main, "JOBS_ROOT", jobs)
        monkeypatch.setattr(backend_main, "_jobs", {})
        # A 1 MiB cap keeps the oversized bodies in these tests small.
        monkeypatch.setattr(security, "MAX_UPLOAD_BYTES", MiB)
        self.main, self.security = backend_main, security
        self.tmp, self.jobs_root = tmp_path, jobs
        self.client = TestClient(backend_main.app)
        self.auth = {"Authorization": f"Bearer {security.API_TOKEN}"}

    def new_job(self: Self) -> str:
        return self.client.post("/jobs", headers=self.auth).json()["job_id"]

    def upload_arch(self: Self, job_id: str, content: bytes, auth: bool = True):  # noqa: ANN201
        return self.client.post(f"/jobs/{job_id}/upload/arch", headers=self.auth if auth else {},
                                files={"file": ("arch.py", content, "text/x-python")})

    def free_space(self: Self, monkeypatch: pytest.MonkeyPatch, free_bytes: int) -> None:
        import shutil

        monkeypatch.setattr(shutil, "disk_usage", lambda _p: _Usage(10 ** 13, 0, free_bytes))


class TestStreamingCap(_WithClient):
    """The cap is enforced before the body reaches the endpoint (or the spool)."""

    def test_content_length_over_cap_rejected_before_handler(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Oversized upload with Content-Length: 413, and the endpoint never runs."""
        job_id = self.new_job()

        def must_not_run(*_a: object, **_k: object) -> None:
            pytest.fail("the upload endpoint ran for an oversized request")

        monkeypatch.setattr(self.main, "save_upload", must_not_run)
        res = self.upload_arch(job_id, b"x" * (3 * MiB))
        assert res.status_code == 413
        assert "limit" in res.json()["detail"]

    def test_chunked_upload_stops_at_cap(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Oversized chunked upload (no Content-Length): 413, and no more than about the cap is spooled."""
        import httpx
        import starlette.formparsers

        spooled: list[int] = []

        class RecordingSpool(starlette.formparsers.SpooledTemporaryFile):
            def __init__(self, *a: object, **k: object) -> None:
                super().__init__(*a, **k)
                spooled.append(0)
                self._slot = len(spooled) - 1

            def write(self, data: bytes) -> int:
                spooled[self._slot] += len(data)
                return super().write(data)

        monkeypatch.setattr(starlette.formparsers, "SpooledTemporaryFile", RecordingSpool)
        job_id = self.new_job()
        sent = 0

        async def body():  # noqa: ANN202
            nonlocal sent
            yield (b'--XyZ\r\nContent-Disposition: form-data; name="file"; filename="arch.py"\r\n'
                   b"Content-Type: application/octet-stream\r\n\r\n")
            for _ in range(80):  # 20 MiB of payload, 20x the cap
                chunk = b"x" * (256 * 1024)
                sent += len(chunk)
                yield chunk
            yield b"\r\n--XyZ--\r\n"

        async def scenario() -> httpx.Response:
            transport = httpx.ASGITransport(app=self.main.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post(f"/jobs/{job_id}/upload/arch", content=body(), headers={
                    **self.auth, "Content-Type": "multipart/form-data; boundary=XyZ"})

        res = asyncio.run(scenario())
        assert res.status_code == 413, res.text
        limit = self.security.MAX_UPLOAD_BYTES + self.security.MULTIPART_OVERHEAD
        assert sent <= limit + 256 * 1024, f"the server read {sent} bytes past a {limit}-byte limit"
        assert max(spooled, default=0) <= limit, spooled
        assert not (self.jobs_root / job_id / "arch.py").exists()

    def test_unauthenticated_oversized_upload_is_401(self: Self) -> None:
        """Authentication runs first: an oversized request without a token is 401, not 413."""
        job_id = self.new_job()
        assert self.upload_arch(job_id, b"x" * (3 * MiB), auth=False).status_code == 401

    def test_upload_within_cap_still_works(self: Self) -> None:
        """A normal upload is unaffected."""
        job_id = self.new_job()
        assert self.upload_arch(job_id, b"import torch\n").status_code == 200
        assert (self.jobs_root / job_id / "arch.py").read_bytes() == b"import torch\n"


class TestFreeSpaceReserve(_WithClient):
    """Uploads and server-side copies keep LEAKPRO_WEBAPP_MIN_FREE_GB free (507 otherwise)."""

    def test_upload_507(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        job_id = self.new_job()
        self.free_space(monkeypatch, self.security.MIN_FREE_BYTES + 100)
        res = self.upload_arch(job_id, b"x" * 1000)
        assert res.status_code == 507 and "free disk space" in res.json()["detail"]
        assert not (self.jobs_root / job_id / "arch.py").exists()

    def test_path_copy_507(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        source = self.tmp / "data" / "arch.py"
        source.parent.mkdir()
        source.write_bytes(b"x" * 1000)
        monkeypatch.setattr(self.security, "DATA_ROOTS", [source.parent.resolve()])
        job_id = self.new_job()
        self.free_space(monkeypatch, self.security.MIN_FREE_BYTES + 100)
        res = self.client.post(f"/jobs/{job_id}/arch-path", headers=self.auth, json={"path": str(source)})
        assert res.status_code == 507
        self.free_space(monkeypatch, self.security.MIN_FREE_BYTES + 10 ** 9)
        res = self.client.post(f"/jobs/{job_id}/arch-path", headers=self.auth, json={"path": str(source)})
        assert res.status_code == 200

    def test_separate_tmpdir_needs_room_only_for_the_upload(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        """TMPDIR on another volume: not held to the reserve, and never checked for copies."""
        spool = Path(tempfile.gettempdir())
        roomy = _Usage(10 ** 13, 0, self.security.MIN_FREE_BYTES + 10 ** 9)

        def volumes(spool_free: int):  # noqa: ANN202
            # The jobs volume (device 1) has room; the temp directory (device 2) has spool_free bytes.
            return lambda path: (2, _Usage(10 ** 13, 0, spool_free)) if Path(path) == spool else (1, roomy)

        source = self.tmp / "data" / "arch.py"
        source.parent.mkdir()
        source.write_bytes(b"x" * 1000)
        monkeypatch.setattr(self.security, "DATA_ROOTS", [source.parent.resolve()])
        job_id = self.new_job()

        # Far below the 5 GB reserve, but room for the upload: uploads and copies both work.
        monkeypatch.setattr(self.security, "_volume", volumes(10 ** 6))
        assert self.upload_arch(job_id, b"x" * 1000).status_code == 200
        assert self.client.post(f"/jobs/{job_id}/arch-path", headers=self.auth,
                                json={"path": str(source)}).status_code == 200

        # No room for the upload itself: 507 for the upload, the copy does not use the temp directory.
        monkeypatch.setattr(self.security, "_volume", volumes(500))
        res = self.upload_arch(job_id, b"x" * 1000)
        assert res.status_code == 507 and "TMPDIR" in res.json()["detail"]
        assert self.client.post(f"/jobs/{job_id}/arch-path", headers=self.auth,
                                json={"path": str(source)}).status_code == 200

    def test_uploads_spool_on_the_jobs_volume(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        """While the app runs (TMPDIR unset), multipart temp files go to <jobs>/.tmp."""
        from fastapi.testclient import TestClient

        monkeypatch.delenv("TMPDIR", raising=False)
        before = tempfile.tempdir
        with TestClient(self.main.app):
            assert tempfile.tempdir == str(self.jobs_root / ".tmp")
            assert (self.jobs_root / ".tmp").is_dir()
        assert tempfile.tempdir == before
        assert ".tmp" not in self.main._jobs  # never mistaken for a job


class TestDeleteJob(_WithClient):
    """DELETE /jobs/{id} removes the job and its directory."""

    def test_delete_removes_directory_and_job(self: Self) -> None:
        job_id = self.new_job()
        self.upload_arch(job_id, b"import torch\n")
        assert (self.jobs_root / job_id).is_dir()
        res = self.client.delete(f"/jobs/{job_id}", headers=self.auth)
        assert res.status_code == 200
        assert not (self.jobs_root / job_id).exists()
        assert job_id not in self.main._jobs and job_id not in self.main._job_logs
        assert job_id not in [j["job_id"] for j in self.client.get("/jobs", headers=self.auth).json()]

    def test_delete_unknown_is_404(self: Self) -> None:
        assert self.client.delete("/jobs/doesnotexist", headers=self.auth).status_code == 404

    @pytest.mark.parametrize("status", ["queued", "running"])
    def test_delete_busy_audit_is_409(self: Self, status: str) -> None:
        job_id = self.new_job()
        self.main._jobs[job_id]["status"] = status
        assert self.client.delete(f"/jobs/{job_id}", headers=self.auth).status_code == 409
        assert (self.jobs_root / job_id).is_dir()

    def test_delete_while_training_is_409(self: Self) -> None:
        job_id = self.new_job()
        pending: Future = Future()  # a training that has not finished
        self.main._futures[f"{job_id}/m1"] = pending
        try:
            assert self.client.delete(f"/jobs/{job_id}", headers=self.auth).status_code == 409
        finally:
            del self.main._futures[f"{job_id}/m1"]
        assert self.client.delete(f"/jobs/{job_id}", headers=self.auth).status_code == 200


    def test_failed_removal_never_brings_the_job_back(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        """rmtree fails part-way: the job is gone anyway, is not restored at restart, and is cleaned up then."""
        import shutil

        job_id = self.new_job()

        def failing_rmtree(path: object, *a: object, **k: object) -> None:
            raise OSError(39, "Directory not empty", str(path))

        with monkeypatch.context() as patch:
            patch.setattr(shutil, "rmtree", failing_rmtree)
            assert self.client.delete(f"/jobs/{job_id}", headers=self.auth).status_code == 200
        assert job_id not in self.main._jobs and not (self.jobs_root / job_id).exists()
        tombstones = [p for p in self.jobs_root.iterdir() if p.name.startswith(".deleted-")]
        assert len(tombstones) == 1 and (tombstones[0] / "state.json").exists()

        self.main._load_jobs()  # the next startup
        assert job_id not in self.main._jobs
        assert not tombstones[0].exists()

    def test_failed_rename_keeps_the_job(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When the directory cannot even be renamed, nothing changes and the error propagates."""
        job_id = self.new_job()

        def failing_rename(self: Path, target: object) -> None:
            raise PermissionError(13, "Permission denied")

        with monkeypatch.context() as patch, pytest.raises(PermissionError):
            patch.setattr(Path, "rename", failing_rename)
            asyncio.run(self.main._delete_job(job_id))
        assert job_id in self.main._jobs and (self.jobs_root / job_id / "state.json").exists()


class TestSaveJob(_WithClient):
    """state.json is replaced atomically, so concurrent saves never leave a corrupt file."""

    def test_concurrent_saves_leave_valid_json(self: Self) -> None:
        import threading

        job_id = self.new_job()
        job = self.main._jobs[job_id]
        job["models"] = [{"name": f"m{i}", "status": "queued", "blob": "x" * 5000} for i in range(20)]
        start = threading.Barrier(8)

        def saver(n: int) -> None:
            start.wait(5)
            for i in range(30):
                job["note"] = f"{n}-{i}" * (n + 1)  # files of different lengths, as with real saves
                self.main._save_job(job_id)

        threads = [threading.Thread(target=saver, args=(n,)) for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        state = json.loads((self.jobs_root / job_id / "state.json").read_text())
        assert len(state["models"]) == 20
        assert not list((self.jobs_root / job_id).glob(".state.*"))  # no temporary files left

    def test_older_snapshot_never_replaces_newer(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A slow save does not hold the lock while it writes, and its older state never wins."""
        import threading

        job_id = self.new_job()
        job = self.main._jobs[job_id]
        real_mkstemp = tempfile.mkstemp
        serialised, release = threading.Event(), threading.Event()

        def mkstemp(*a: object, **k: object) -> tuple:
            if threading.current_thread().name == "old-save":
                serialised.set()  # the old state is serialised; hold its write back
                release.wait(10)
            return real_mkstemp(*a, **k)

        monkeypatch.setattr(tempfile, "mkstemp", mkstemp)
        job["note"] = "old"
        old = threading.Thread(target=self.main._save_job, args=(job_id,), name="old-save")
        old.start()
        assert serialised.wait(10)
        job["note"] = "new"
        new = threading.Thread(target=self.main._save_job, args=(job_id,))
        new.start()
        new.join(10)
        assert not new.is_alive(), "a save waited for another save's serialisation"
        release.set()
        old.join(10)
        assert json.loads((self.jobs_root / job_id / "state.json").read_text())["note"] == "new"
        assert not list((self.jobs_root / job_id).glob(".state.*"))

    def test_conversions_on_one_job_run_one_at_a_time(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Two datasets set at once: never converted together, and the job describes the file on disk."""
        import threading
        import time

        import numpy as np

        from leakpro.utils.safe_io import load_population

        job_id = self.new_job()
        real_convert = self.main.convert_upload
        counter_lock = threading.Lock()
        active, peak = [0], [0]

        def convert(src: Path, out_dir: Path) -> object:
            with counter_lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            try:
                time.sleep(0.2)
                return real_convert(src, out_dir)
            finally:
                with counter_lock:
                    active[0] -= 1

        monkeypatch.setattr(self.main, "convert_upload", convert)
        sources = []
        for n in (10, 20):
            src = self.tmp / f"d{n}.npz"
            np.savez(src, data=np.zeros((n, 4), np.float32), targets=np.arange(n) % 2)
            sources.append(src)
        threads = [threading.Thread(target=self.main._convert_dataset, args=(job_id, src, "test"))
                   for src in sources]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert peak[0] == 1
        job = self.main._jobs[job_id]
        on_disk = len(load_population(job["data_path"]).data)
        assert job["data_meta"]["n_samples"] == on_disk
        assert json.loads((self.jobs_root / job_id / "state.json").read_text())["data_meta"]["n_samples"] == on_disk
        assert not list((self.jobs_root / job_id).glob(".data_converted.*"))  # temporary files renamed


class TestRemoveModel(_WithClient):
    """DELETE /jobs/{id}/models/{name} refuses a model that is still queued or training."""

    def test_queued_or_training_model_is_409(self: Self) -> None:
        job_id = self.new_job()
        self.main._jobs[job_id]["models"] = [{"name": "m1", "status": "queued"}]
        pending: Future = Future()  # a training that has not finished
        self.main._futures[f"{job_id}/m1"] = pending
        try:
            res = self.client.delete(f"/jobs/{job_id}/models/m1", headers=self.auth)
            assert res.status_code == 409, res.text
            assert [m["name"] for m in self.main._jobs[job_id]["models"]] == ["m1"]
        finally:
            del self.main._futures[f"{job_id}/m1"]
        assert self.client.delete(f"/jobs/{job_id}/models/m1", headers=self.auth).status_code == 200
        assert self.main._jobs[job_id]["models"] == []


class TestExpiry(_WithClient):
    """LEAKPRO_WEBAPP_JOB_TTL_DAYS deletes idle jobs not updated for that long (off by default)."""

    def _aged_job(self: Self, days: float, status: str = "done") -> str:
        job_id = self.new_job()
        job = self.main._jobs[job_id]
        job["status"] = status
        job["updated_at"] = (datetime.now(tz=timezone.utc) - timedelta(days=days)).isoformat()
        return job_id

    def test_old_idle_jobs_expire(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(self.main, "JOB_TTL_DAYS", 1)
        old, fresh, busy = self._aged_job(2), self._aged_job(0.1), self._aged_job(2, status="running")
        assert asyncio.run(self.main._expire_jobs()) == [old]
        assert not (self.jobs_root / old).exists() and old not in self.main._jobs
        for kept in (fresh, busy):
            assert (self.jobs_root / kept).is_dir() and kept in self.main._jobs

    def test_disabled_by_default(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(self.main, "JOB_TTL_DAYS", 0)
        old = self._aged_job(400)
        assert asyncio.run(self.main._expire_jobs()) == []
        assert (self.jobs_root / old).is_dir()

    def test_updated_at_is_recorded_and_restored(self: Self) -> None:
        """Saving stamps updated_at; jobs saved without it fall back to state.json's mtime."""
        job_id = self.new_job()
        state = json.loads((self.jobs_root / job_id / "state.json").read_text())
        assert datetime.fromisoformat(state["updated_at"]) > datetime.now(tz=timezone.utc) - timedelta(minutes=1)
        del state["updated_at"]
        (self.jobs_root / job_id / "state.json").write_text(json.dumps(state))
        self.main._jobs.clear()
        self.main._load_jobs()
        assert self.main._jobs[job_id]["updated_at"]


class TestAtomicReplace(_WithClient):
    """F-25: an oversized or failed re-upload leaves the previous file intact."""

    def test_save_upload_keeps_previous_file(self: Self, tmp_path: Path) -> None:
        import io

        from leakpro.webapp.backend.security import save_upload

        folder = tmp_path / "job"
        folder.mkdir()
        dest = folder / "arch.py"
        dest.write_bytes(b"good version\n")
        with pytest.raises(HTTPException) as err:
            save_upload(io.BytesIO(b"x" * 5000), dest, max_bytes=1000)
        assert err.value.status_code == 413
        assert dest.read_bytes() == b"good version\n"
        assert sorted(p.name for p in folder.iterdir()) == ["arch.py"]  # no .part left behind

    def test_oversized_reupload_through_api(self: Self) -> None:
        job_id = self.new_job()
        good = b"import torch.nn as nn\n# the working version\n"
        assert self.upload_arch(job_id, good).status_code == 200
        assert self.upload_arch(job_id, b"x" * (3 * MiB)).status_code == 413
        assert (self.jobs_root / job_id / "arch.py").read_bytes() == good
