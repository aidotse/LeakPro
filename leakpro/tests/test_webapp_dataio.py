#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Tests for the webapp's safe dataset formats (.npz / Parquet / CSV).

Safe-format uploads must be converted into a server-generated population .npz
without ever unpickling the uploaded bytes, a safe-format file smuggling
pickled objects must be rejected, and pickled datasets are refused outright.
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi", reason="webapp extras (fastapi) not installed")

from fastapi import HTTPException  # noqa: E402

from leakpro.utils.import_helper import Self


class TestConvertUpload:
    """convert_upload turns safe formats into a server-generated dataset."""

    def test_npz_roundtrip(self: Self) -> None:
        """An .npz with data + targets becomes a loadable ArrayDataset."""
        from leakpro.webapp.backend.dataio import CONVERTED_NAME, convert_upload, load_dataset

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "up.npz"
            np.savez(src, data=np.random.rand(10, 3, 8, 8).astype(np.float32),
                     targets=np.arange(10) % 2)
            result = convert_upload(src, Path(tmp))
            assert result is not None
            path, meta = result
            assert path.name == CONVERTED_NAME
            assert meta.n_samples == 10
            assert meta.shape == [3, 8, 8]
            assert meta.data_type == "image"
            assert meta.n_classes == 2

            ds = load_dataset(path)
            assert len(ds) == 10
            x, y = ds[0]
            assert tuple(x.shape) == (3, 8, 8)
            assert int(y) in (0, 1)
            # Population interface used by LeakPro core
            assert ds.data[np.array([0, 1])].shape[0] == 2
            assert len(ds.targets) == 10

    def test_parquet_keeps_feature_names(self: Self) -> None:
        """Tabular columns survive as feature_names; label column is detected."""
        import pandas as pd

        from leakpro.webapp.backend.dataio import convert_upload, load_dataset

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "up.parquet"
            pd.DataFrame({"age": [1.0, 2.0], "bmi": [3.0, 4.0], "label": [0, 1]}).to_parquet(src)
            path, meta = convert_upload(src, Path(tmp))
            assert meta.data_type == "tabular"
            assert meta.shape == [2]
            ds = load_dataset(path)
            assert ds.feature_names == ["age", "bmi"]

    def test_npz_with_pickled_objects_rejected(self: Self) -> None:
        """Object arrays (pickle inside .npz) are refused, never pickle-loaded."""
        from leakpro.webapp.backend.dataio import convert_upload

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "up.npz"
            hostile = np.array([{"a": 1}], dtype=object)
            np.savez(src, data=hostile, targets=np.zeros(1))
            with pytest.raises(HTTPException) as exc:
                convert_upload(src, Path(tmp))
            assert exc.value.status_code == 400

    def test_npz_missing_targets_rejected(self: Self) -> None:
        """A clear 400, not a silent zero-label dataset, for missing targets."""
        from leakpro.webapp.backend.dataio import convert_upload

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "up.npz"
            np.savez(src, data=np.random.rand(4, 2))
            with pytest.raises(HTTPException) as exc:
                convert_upload(src, Path(tmp))
            assert exc.value.status_code == 400

    def test_corrupt_uploads_rejected_with_400(self: Self) -> None:
        """Truncated/empty/malformed files get a clean 400, never a raw error.

        These raise non-ValueError exceptions from the underlying readers
        (zipfile.BadZipFile for a truncated .npz, EOFError for an empty .npy,
        pandas parse errors for a bad table), and upload_data() has no
        surrounding try/except — so anything unhandled here is a 500 on the
        primary upload flow.
        """
        from leakpro.webapp.backend.dataio import convert_upload

        with tempfile.TemporaryDirectory() as tmp:
            # Truncated .npz (broken zip structure)
            whole = Path(tmp) / "ok.npz"
            np.savez(whole, data=np.random.rand(4, 2), targets=np.zeros(4))
            truncated = Path(tmp) / "trunc.npz"
            truncated.write_bytes(whole.read_bytes()[:40])
            # Empty .npy
            empty = Path(tmp) / "empty.npy"
            empty.write_bytes(b"")
            # Malformed parquet
            bad_parquet = Path(tmp) / "bad.parquet"
            bad_parquet.write_bytes(b"not parquet at all")

            for src in (truncated, empty, bad_parquet):
                with pytest.raises(HTTPException) as exc:
                    convert_upload(src, Path(tmp))
                assert exc.value.status_code == 400, src.name

    def test_scalar_arrays_rejected(self: Self) -> None:
        """0-d arrays load fine but len() would TypeError — must be a clean 400."""
        from leakpro.webapp.backend.dataio import convert_upload

        with tempfile.TemporaryDirectory() as tmp:
            scalar_npy = Path(tmp) / "s.npy"
            np.save(scalar_npy, np.array(5))
            scalar_npz = Path(tmp) / "s.npz"
            np.savez(scalar_npz, data=np.array(5), targets=np.array(1))
            for src in (scalar_npy, scalar_npz):
                with pytest.raises(HTTPException) as exc:
                    convert_upload(src, Path(tmp))
                assert exc.value.status_code == 400, src.name

    def test_unknown_format_returns_none(self: Self) -> None:
        """Unrecognised formats return None; the endpoints turn that into a 400."""
        from leakpro.webapp.backend.dataio import convert_upload

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "up.txt"
            src.write_bytes(b"x")
            assert convert_upload(src, Path(tmp)) is None

    def test_pickle_upload_is_refused(self: Self) -> None:
        """A .pkl is refused with a 400 naming the migration guide, without being read."""
        from leakpro.webapp.backend.dataio import convert_upload

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "up.pkl"
            src.write_bytes(b"x")
            with pytest.raises(HTTPException) as exc:
                convert_upload(src, Path(tmp))
            assert exc.value.status_code == 400
            assert "MIGRATING_FROM_PICKLE" in exc.value.detail

    def test_leakpro_population_npz_keeps_params(self: Self) -> None:
        """An uploaded LeakPro population .npz keeps its feature names."""
        from leakpro.utils.safe_io import save_population
        from leakpro.webapp.backend.dataio import convert_upload, load_dataset

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "pop.npz"
            save_population(src, np.ones((4, 2), np.float32), np.array([0, 1, 0, 1]), feature_names=["a", "b"])
            path, meta = convert_upload(src, Path(tmp))
            assert meta.data_type == "tabular"
            assert load_dataset(path).feature_names == ["a", "b"]

    def test_tensor_population_dtype_is_reported_like_numpy(self: Self) -> None:
        """A LeakPro .npz saved from tensors reports "float32", not "torch.float32"."""
        import torch

        from leakpro.utils.safe_io import save_population
        from leakpro.webapp.backend.dataio import convert_upload

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "pop.npz"
            save_population(src, torch.ones(4, 2), torch.tensor([0, 1, 0, 1]))
            _, meta = convert_upload(src, Path(tmp))
            assert meta.dtype == "float32"

    def test_population_params_are_only_the_users_own(self: Self) -> None:
        """The converted population carries no webapp-internal params.

        LeakPro core rebuilds it as ``UserDataset(data, targets, **params)``, so a custom
        dataset_handler.py UserDataset must get exactly the params the user saved (none for a
        plain upload), while the webapp still knows the column names.
        """
        import pandas as pd
        import torch

        from leakpro.utils.safe_io import load_population, save_population
        from leakpro.webapp.backend.dataio import convert_upload, load_dataset

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "up.csv"
            pd.DataFrame({"age": [1.0, 2.0], "bmi": [3.0, 4.0], "label": [0, 1]}).to_csv(src, index=False)
            path, _ = convert_upload(src, Path(tmp))
            assert load_population(path).params == {}
            assert load_dataset(path).feature_names == ["age", "bmi"]

            src = Path(tmp) / "pop.npz"
            save_population(src, torch.rand(4, 3, 8, 8), torch.arange(4), mean=torch.tensor([0.5, 0.5, 0.5]))
            path, _ = convert_upload(src, Path(tmp))
            params = load_population(path).params
            assert set(params) == {"mean"}
            assert load_dataset(path).feature_names is None  # previous upload's columns do not leak


class TestScalingDecidedPerDataset:
    """Pixel scaling follows the dataset's data_type, decided once, never per row."""

    def test_integer_time_series_is_not_scaled(self: Self) -> None:
        """Integer (N, T, F) is time_series at upload; it must not be treated as pixels."""
        from leakpro.webapp.backend.dataio import ArrayDataset

        data = np.full((3, 24, 5), 7, dtype=np.int64)
        ds = ArrayDataset(data, np.array([0, 1, 0]))
        assert ds.data_type == "time_series"
        assert ds.scale_to_unit is False
        assert float(ds[0][0].max()) == 7.0

    def test_flat_uint8_images_are_scaled(self: Self) -> None:
        """uint8 (N, 3072) is image at upload (flat CIFAR); it scales like any image."""
        from leakpro.webapp.backend.dataio import ArrayDataset

        ds = ArrayDataset(np.full((2, 3072), 255, dtype=np.uint8), np.array([0, 1]))
        assert ds.data_type == "image"
        assert ds.scale_to_unit is True
        assert float(ds[0][0].max()) == 1.0

    def test_upload_metadata_and_dataset_agree_on_data_type(self: Self) -> None:
        """convert_upload's DataMeta.data_type is the dataset's own decision, not a second one."""
        from leakpro.webapp.backend.dataio import convert_upload, load_dataset

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "up.npz"
            np.savez(src, data=np.zeros((4, 24, 5), dtype=np.int64), targets=np.arange(4) % 2)
            path, meta = convert_upload(src, Path(tmp))
            assert meta.data_type == load_dataset(path).data_type == "time_series"

    def test_tabular_rows_are_never_rescaled(self: Self) -> None:
        """A row whose max exceeds 1 must not be divided by 255 (the #474 review finding)."""
        from leakpro.webapp.backend.dataio import ArrayDataset

        data = np.array([[0.4, 0.9, 1.0], [0.4, 0.9, 1.5], [37.0, 0.9, 1.0]], dtype=np.float32)
        ds = ArrayDataset(data, np.array([0, 1, 0]), feature_names=["a", "b", "c"])
        assert ds.data_type == "tabular"
        assert ds.scale_to_unit is False
        for i in range(3):
            x, _ = ds[i]
            assert np.allclose(x.numpy(), data[i])

    def test_unnamed_feature_vectors_are_never_rescaled(self: Self) -> None:
        """Tabular .npz (no column names) is still tabular: 2-D data is left alone."""
        from leakpro.webapp.backend.dataio import ArrayDataset

        data = np.array([[0.5, 300.0], [2.0, 0.1]], dtype=np.float32)
        ds = ArrayDataset(data, np.array([0, 1]))
        assert ds.scale_to_unit is False
        assert np.allclose(ds[0][0].numpy(), data[0])

    def test_uint8_images_are_scaled_once(self: Self) -> None:
        """Raw pixels go to [0, 1]; the decision holds for rows whose max is below 1 too."""
        from leakpro.webapp.backend.dataio import ArrayDataset

        data = np.zeros((2, 3, 4, 4), dtype=np.uint8)
        data[0] = 255
        data[1] = 0  # a row that would not trip a per-row "max > 1" check
        ds = ArrayDataset(data, np.array([0, 1]))
        assert ds.scale_to_unit is True
        assert float(ds[0][0].max()) == 1.0
        assert float(ds[1][0].max()) == 0.0

    def test_float_images_are_taken_as_normalised(self: Self) -> None:
        """ImageNet-style floats outside [0, 1] are not rescaled."""
        from leakpro.webapp.backend.dataio import ArrayDataset

        data = np.full((2, 3, 4, 4), 2.1, dtype=np.float32)
        ds = ArrayDataset(data, np.array([0, 1]))
        assert ds.scale_to_unit is False
        assert float(ds[0][0].max()) == np.float32(2.1)

    def test_channels_last_images_are_presented_channels_first(self: Self) -> None:
        """(N, H, W, C) arrays come out as (C, H, W) tensors."""
        from leakpro.webapp.backend.dataio import ArrayDataset

        ds = ArrayDataset(np.zeros((2, 8, 8, 3), dtype=np.uint8), np.array([0, 1]))
        assert ds.channels_last is True
        assert tuple(ds[0][0].shape) == (3, 8, 8)


class TestLoadDataset:
    """One loader for every webapp path: the job's population .npz, read without pickle."""

    def test_converted_population_loads(self: Self) -> None:
        """The converter writes a population .npz; the training path reads it (#473)."""
        from leakpro.utils.safe_io import save_population
        from leakpro.webapp.backend.dataio import ArrayDataset, load_dataset

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data_converted.npz"
            save_population(path, np.zeros((3, 4), np.float32), np.arange(3), feature_names=None, data_type="tabular")
            ds = load_dataset(path)
            assert isinstance(ds, ArrayDataset)
            assert len(ds) == 3
            assert ds.data_type == "tabular"

    def test_legacy_pickle_is_refused(self: Self) -> None:
        """A job still pointing at an old .pkl gets the migration error, not an unpickle."""
        from leakpro.utils.safe_io import LegacyPickleFormatError
        from leakpro.webapp.backend.dataio import load_dataset

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data_converted.pkl"
            path.write_bytes(b"\x80\x04not read")
            with pytest.raises(LegacyPickleFormatError, match="MIGRATING_FROM_PICKLE"):
                load_dataset(path)

    def test_unreadable_file_reports_the_cause(self: Self) -> None:
        """A corrupt population raises a clear error."""
        from leakpro.webapp.backend.dataio import load_dataset

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "garbage.npz"
            path.write_bytes(b"\x02not an npz at all")
            with pytest.raises(ValueError, match="without pickle"):
                load_dataset(path)


class TestUploadEndpoint:
    """The upload endpoint converts safe formats at the trust boundary."""

    @pytest.fixture(autouse=True)
    def _isolated_jobs_root(self: Self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep test jobs out of the real webapp_jobs/ (and out of _load_jobs)."""
        from leakpro.webapp.backend import main as backend_main

        monkeypatch.setattr(backend_main, "JOBS_ROOT", tmp_path)

    def _client(self: Self) -> tuple:
        from fastapi.testclient import TestClient

        from leakpro.webapp.backend import security
        from leakpro.webapp.backend.main import app

        return TestClient(app), {"Authorization": f"Bearer {security.API_TOKEN}"}

    def test_npz_upload_converts_and_serves_samples(self: Self) -> None:
        """An .npz upload yields meta, a converted data_path, working samples."""
        import io

        client, auth = self._client()
        job_id = client.post("/jobs", headers=auth).json()["job_id"]

        buf = io.BytesIO()
        np.savez(buf, data=np.random.rand(6, 4).astype(np.float32),
                 targets=np.array([0, 1, 0, 1, 0, 1]))
        buf.seek(0)
        res = client.post(f"/jobs/{job_id}/upload/data",
                          files={"file": ("d.npz", buf, "application/octet-stream")},
                          headers=auth)
        assert res.status_code == 200, res.text
        meta = res.json()
        assert meta["n_samples"] == 6
        assert meta["data_type"] == "tabular"

        sample = client.get(f"/jobs/{job_id}/sample_data/0", headers=auth)
        assert sample.status_code == 200, sample.text
        assert len(sample.json()["features"]) == 4

    def test_npz_upload_trains(self: Self) -> None:
        """Regression for #473: /train must read the converted upload and write JSON metadata."""
        import io
        import time

        from leakpro.webapp.backend import main as backend_main

        client, auth = self._client()
        job_id = client.post("/jobs", headers=auth).json()["job_id"]

        rng = np.random.default_rng(0)
        buf = io.BytesIO()
        np.savez(buf, data=rng.normal(size=(24, 4)).astype(np.float32),
                 targets=np.arange(24) % 3)
        buf.seek(0)
        res = client.post(f"/jobs/{job_id}/upload/data",
                          files={"file": ("d.npz", buf, "application/octet-stream")},
                          headers=auth)
        assert res.status_code == 200, res.text
        assert client.post(f"/jobs/{job_id}/arch-config", headers=auth,
                           json={"preset": "tabular_mlp"}).status_code == 200

        res = client.post(f"/jobs/{job_id}/train", headers=auth,
                          json={"name": "m1", "epochs": 1, "learning_rate": 0.01,
                                "batch_size": 8, "optimizer": "adam",
                                "f_train": 0.5, "f_test": 0.5, "dpsgd": False})
        assert res.status_code == 200, res.text

        job_log = backend_main._job_logs[job_id]
        lines, cursor = [], res.json()["log_seq"]
        deadline = time.monotonic() + 120
        while not (lines and lines[-1].startswith("__TRAIN_DONE__")):
            if time.monotonic() > deadline:
                pytest.fail("training did not finish; log so far:\n" + "\n".join(lines))
            job_log.wait(cursor, timeout=1)
            new, cursor, _ = job_log.read(cursor)
            lines += new
        assert lines[-1] == "__TRAIN_DONE__m1|ready", "\n".join(lines)
        failed = [ln for ln in lines if ln.startswith("[train] FAILED")]
        assert not failed, "\n".join(lines)

        model = next(m for m in backend_main._jobs[job_id]["models"] if m["name"] == "m1")
        assert model["status"] == "ready", "\n".join(lines)
        assert (Path(model["target_folder"]) / "model_metadata.json").exists()
        assert (Path(model["target_folder"]) / "target_model.pt").exists()

    def test_check_reads_converted_upload(self: Self) -> None:
        """The compatibility check must produce sample outputs from a converted upload.

        Before #473 the checker could not read the converted upload and silently dropped them.
        """
        from leakpro.webapp.backend.checker import run_check
        from leakpro.webapp.backend.dataio import convert_upload
        from leakpro.webapp.backend.main import _PRESET_ARCHS

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "up.npz"
            # 10 features: the preset MLP's default input width.
            np.savez(src, data=np.random.rand(5, 10).astype(np.float32),
                     targets=np.arange(5) % 2)
            data_path, _ = convert_upload(src, Path(tmp))
            arch = Path(tmp) / "arch.py"
            arch.write_text(_PRESET_ARCHS["tabular_mlp"])

            result = run_check(arch_path=arch, weights_path=None,
                               data_shape=[10], data_path=data_path)
            assert result.ok, result.error
            assert result.sample_outputs is not None
            assert len(result.sample_outputs) == 2
            assert result.sample_outputs[0]["true_label"] in (0, 1)

    def test_truncated_npz_upload_rejected(self: Self) -> None:
        """A corrupt upload gets 400 through the endpoint, not an unhandled 500."""
        import io

        client, auth = self._client()
        job_id = client.post("/jobs", headers=auth).json()["job_id"]

        buf = io.BytesIO()
        np.savez(buf, data=np.random.rand(4, 2), targets=np.zeros(4))
        res = client.post(f"/jobs/{job_id}/upload/data",
                          files={"file": ("d.npz", buf.getvalue()[:40], "application/octet-stream")},
                          headers=auth)
        assert res.status_code == 400, res.text

    def test_unexpected_converter_error_becomes_400(self: Self) -> None:
        """An unforeseen converter exception is a 400, not an unhandled 500.

        upload_data guards convert_upload the same way set_data_path does.
        """
        from leakpro.webapp.backend import main as backend_main

        client, auth = self._client()
        job_id = client.post("/jobs", headers=auth).json()["job_id"]

        def _boom(*_a: object, **_k: object) -> None:
            raise RuntimeError("unforeseen converter failure in /srv/leakpro/internal/convert.py")

        original = backend_main.convert_upload
        backend_main.convert_upload = _boom
        try:
            res = client.post(f"/jobs/{job_id}/upload/data",
                              files={"file": ("d.npz", b"whatever", "application/octet-stream")},
                              headers=auth)
        finally:
            backend_main.convert_upload = original
        assert res.status_code == 400, res.text
        # client_error keeps the message for the operator but never a server path.
        detail = res.json()["detail"]
        assert "RuntimeError: unforeseen converter failure in <server path>" in detail
        assert "/srv/leakpro" not in detail and "error id" in detail

    def test_hostile_npz_upload_rejected(self: Self) -> None:
        """A pickled-object .npz is rejected with 400 at upload time."""
        import io

        client, auth = self._client()
        job_id = client.post("/jobs", headers=auth).json()["job_id"]

        buf = io.BytesIO()
        np.savez(buf, data=np.array([{"a": 1}], dtype=object), targets=np.zeros(1))
        buf.seek(0)
        res = client.post(f"/jobs/{job_id}/upload/data",
                          files={"file": ("d.npz", buf, "application/octet-stream")},
                          headers=auth)
        assert res.status_code == 400
