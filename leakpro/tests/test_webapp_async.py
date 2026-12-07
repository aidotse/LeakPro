#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Slow work never blocks the webapp's event loop (red-team finding F-04).

Blocking calls (the /check subprocess, uploads, conversions, result computations) run in worker
threads, and the sample endpoints read a single memory-mapped row instead of the whole dataset.
"""

import asyncio
import io
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi", reason="webapp extras (fastapi) not installed")

from leakpro.utils.import_helper import Self  # noqa: E402


class _WithClient:
    @pytest.fixture(autouse=True)
    def _isolated_jobs(self: Self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from fastapi.testclient import TestClient

        from leakpro.webapp.backend import main as backend_main
        from leakpro.webapp.backend import security

        monkeypatch.setattr(backend_main, "JOBS_ROOT", tmp_path)
        monkeypatch.setattr(backend_main, "_jobs", {})
        self.main = backend_main
        self.jobs_root = tmp_path
        self.client = TestClient(backend_main.app)
        self.auth = {"Authorization": f"Bearer {security.API_TOKEN}"}

    def _new_job(self: Self) -> str:
        return self.client.post("/jobs", headers=self.auth).json()["job_id"]

    def _upload(self: Self, job_id: str, data: np.ndarray, targets: np.ndarray) -> None:
        buf = io.BytesIO()
        np.savez(buf, data=data, targets=targets)
        buf.seek(0)
        res = self.client.post(f"/jobs/{job_id}/upload/data", headers=self.auth,
                               files={"file": ("d.npz", buf, "application/octet-stream")})
        assert res.status_code == 200, res.text


class TestEventLoopStaysFree(_WithClient):
    """The F-04 repro: a slow /check must not freeze the rest of the API."""

    def test_slow_check_does_not_block_other_requests(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        """While /check runs for 2 s, GET /jobs answers in well under 1 s."""
        import httpx

        from leakpro.webapp.backend.models import CompatResult

        job_id = self._new_job()
        (self.jobs_root / job_id / "arch.py").write_text("import torch.nn as nn\n")

        def slow_check(**_kwargs: object) -> CompatResult:
            time.sleep(2)
            return CompatResult(ok=False, error="slow")

        monkeypatch.setattr(self.main, "run_check", slow_check)

        async def scenario() -> tuple[float, int, int]:
            transport = httpx.ASGITransport(app=self.main.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test", headers=self.auth) as client:
                check = asyncio.create_task(client.post(f"/jobs/{job_id}/check", params={"model_name": "m"}))
                await asyncio.sleep(0.2)  # let /check start and enter its slow part
                started = time.monotonic()
                listing = await client.get("/jobs")
                elapsed = time.monotonic() - started
                return elapsed, listing.status_code, (await check).status_code

        elapsed, list_status, check_status = asyncio.run(scenario())
        assert list_status == 200 and check_status == 200
        assert elapsed < 1.0, f"GET /jobs took {elapsed:.2f}s while /check was running"


class TestSampleEndpoints(_WithClient):
    """One sample is read from disk without loading the dataset; bad indices are 404 (F-30)."""

    @pytest.fixture(autouse=True)
    def _no_full_load(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Fail the test if a sample endpoint loads the whole dataset."""
        from leakpro.utils import safe_io
        from leakpro.webapp.backend import dataio

        def full_load(*_a: object, **_k: object) -> None:
            raise AssertionError("sample endpoint loaded the whole dataset")

        self.patch_full_load = lambda: (monkeypatch.setattr(safe_io, "load_population", full_load),
                                        monkeypatch.setattr(dataio, "load_population", full_load),
                                        monkeypatch.setattr(self.main, "load_dataset", full_load))

    def test_tabular_row(self: Self) -> None:
        """/sample_data returns exactly the requested row and label."""
        data = np.arange(30, dtype=np.float32).reshape(6, 5)
        job_id = self._new_job()
        self._upload(job_id, data, np.array([0, 1, 2, 0, 1, 2]))
        self.patch_full_load()
        res = self.client.get(f"/jobs/{job_id}/sample_data/4", headers=self.auth)
        assert res.status_code == 200, res.text
        assert res.json()["features"] == data[4].tolist() and res.json()["label"] == 1

    def test_image_row(self: Self) -> None:
        """/sample_image renders the requested image."""
        from PIL import Image

        images = np.zeros((3, 8, 8, 3), dtype=np.uint8)
        images[2, :, :, 0] = 200  # only image 2 is red
        job_id = self._new_job()
        self._upload(job_id, images, np.array([0, 1, 2]))
        self.patch_full_load()
        res = self.client.get(f"/jobs/{job_id}/sample_image/2", headers=self.auth)
        assert res.status_code == 200 and res.headers["content-type"] == "image/png"
        png = np.asarray(Image.open(io.BytesIO(res.content)))
        assert png.shape == (8, 8, 3) and (png[..., 0] == 200).all() and (png[..., 1] == 0).all()

    @pytest.mark.parametrize("endpoint", ["sample_data", "sample_image"])
    @pytest.mark.parametrize("index", [-1, 6, 10**12])
    def test_bad_index_is_404(self: Self, endpoint: str, index: int) -> None:
        """Negative and out-of-range indices are 404, not 500 (and never wrap around)."""
        job_id = self._new_job()
        self._upload(job_id, np.random.rand(6, 4).astype(np.float32), np.arange(6) % 2)
        self.patch_full_load()
        res = self.client.get(f"/jobs/{job_id}/{endpoint}/{index}", headers=self.auth)
        assert res.status_code == 404, res.text
        assert "out of range" in res.json()["detail"]


def test_overlapping_checks_use_their_own_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two /check runs on one job at once: each has its own runner file, which outlives its subprocess."""
    import json
    import threading

    from leakpro.webapp.backend import checker

    # Each check's arch.py records its runner (sys.argv[0]), whether that file still exists while the
    # check runs, and when it ran, so the test can see that the two checks overlapped.
    arch = tmp_path / "arch.py"
    arch.write_text(
        "import json, os, sys, time\n"
        "import torch.nn as nn\n"
        "t0 = time.time()\n"
        "time.sleep(1.5)\n"
        "with open(os.path.join(os.path.dirname(__file__), f'seen_{os.getpid()}.json'), 'w') as f:\n"
        "    json.dump({'runner': sys.argv[0], 'exists': os.path.exists(sys.argv[0]),\n"
        "               't0': t0, 't1': time.time()}, f)\n"
        "class Net(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.fc = nn.Linear(3, 2)\n"
        "    def forward(self, x):\n"
        "        return self.fc(x)\n")
    results = []
    threads = [threading.Thread(target=lambda: results.append(checker.run_check(arch, None, [3])))
               for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert [r.ok for r in results] == [True, True], [r.error for r in results]
    seen = [json.loads(p.read_text()) for p in tmp_path.glob("seen_*.json")]
    assert len(seen) == 2
    assert max(s["t0"] for s in seen) < min(s["t1"] for s in seen), "the two checks did not overlap"
    assert len({s["runner"] for s in seen}) == 2 and all(s["exists"] for s in seen)
    assert not list(tmp_path.glob("_leakpro_check_runner*"))  # each removed its own
