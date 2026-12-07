#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Regression tests for the webapp backend security controls.

These cover the vulnerabilities fixed in the webapp hardening pass:
unauthenticated access, cross-site requests, path traversal through
``model_name``, unconfined server-side paths, and code execution during
deserialization of uploaded datasets, weights and metadata.
"""

import os
import tempfile
from pathlib import Path

import pytest

# Webapp tests: run wherever the webapp extras are installed
# (pip install -e ".[webapp]"); skipped elsewhere.
pytest.importorskip("fastapi", reason="webapp extras (fastapi) not installed")

from fastapi import HTTPException  # noqa: E402

from leakpro.utils.import_helper import Self


class TestPathValidation:
    """safe_name and confine must reject traversal and absolute-path escapes."""

    def test_safe_name_rejects_escapes(self: Self) -> None:
        """Names that would escape the job directory are refused."""
        from leakpro.webapp.backend.security import safe_name

        # `Path("/a/b") / "/etc"` is `/etc`, so an absolute value is an escape.
        for bad in ["../../etc", "/etc/cron.d", "..", ".", "a/b", "a\\b", "", ".hidden", "x" * 65]:
            with pytest.raises(HTTPException):
                safe_name(bad, "model_name")

    def test_safe_name_accepts_ordinary_names(self: Self) -> None:
        """Names the UI actually produces are unaffected."""
        from leakpro.webapp.backend.security import safe_name

        for good in ["model1", "my_model", "resnet-18", "a.b", "uploaded_model"]:
            assert safe_name(good, "model_name") == good

    def test_confine_blocks_paths_outside_roots(self: Self) -> None:
        """A server-side path outside the permitted roots is refused."""
        from leakpro.webapp.backend.security import confine

        with tempfile.TemporaryDirectory() as root:
            inside = Path(root) / "data.pkl"
            inside.write_bytes(b"x")
            assert confine(str(inside), [Path(root)]) == inside.resolve()

            with pytest.raises(HTTPException):
                confine("/etc/passwd", [Path(root)])
            with pytest.raises(HTTPException):
                confine(f"{root}/../../etc/passwd", [Path(root)])

    def test_safe_suffix_ignores_hostile_filenames(self: Self) -> None:
        """Only a plain extension is ever taken from a client filename."""
        from leakpro.webapp.backend.security import safe_suffix

        assert safe_suffix("data.pkl") == ".pkl"
        assert safe_suffix("../../evil") == ""
        assert safe_suffix(None) == ""

    def test_trailing_newline_rejected(self: Self) -> None:
        """`$` under match() accepts a trailing newline; fullmatch must not."""
        from leakpro.webapp.backend.security import safe_name, safe_suffix

        with pytest.raises(HTTPException):
            safe_name("model1\n")
        assert safe_suffix("x.pkl\n") == ""

    def test_non_ascii_token_is_invalid_not_error(self: Self) -> None:
        """compare_digest raises TypeError on non-ASCII str; must return False."""
        from leakpro.webapp.backend.security import token_is_valid

        assert token_is_valid("\u00fc") is False


class _Canary:
    """Pickle payload that would run a command on a vulnerable loader (``torch.save`` pickles it)."""

    def __init__(self: Self, marker: str) -> None:
        self.marker = marker

    def __reduce__(self: Self) -> tuple:
        """Return the os.system call a vulnerable unpickler would execute."""
        return (os.system, (f"touch {self.marker}",))


class TestApiBoundary:
    """Every route except the static SPA requires a valid token and origin."""

    @pytest.fixture(autouse=True)
    def _isolated_jobs_root(self: Self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep test jobs out of the real webapp_jobs/ (and out of _load_jobs)."""
        from leakpro.webapp.backend import main as backend_main

        monkeypatch.setattr(backend_main, "JOBS_ROOT", tmp_path)
        self.jobs_root = tmp_path

    def _client(self: Self) -> tuple:
        from fastapi.testclient import TestClient

        from leakpro.webapp.backend import security
        from leakpro.webapp.backend.main import app

        return TestClient(app), {"Authorization": f"Bearer {security.API_TOKEN}"}

    def test_unauthenticated_requests_rejected(self: Self) -> None:
        """No token means no access to the API surface."""
        client, _ = self._client()
        assert client.get("/jobs").status_code == 401
        assert client.post("/jobs").status_code == 401
        assert client.post("/jobs", headers={"Authorization": "Bearer nope"}).status_code == 401

    def test_cross_site_origin_rejected(self: Self) -> None:
        """A valid token from a foreign origin is still refused."""
        client, auth = self._client()
        res = client.post("/jobs", headers={**auth, "Origin": "https://evil.example"})
        assert res.status_code == 403

    def test_traversal_in_model_name_rejected(self: Self) -> None:
        """model_name cannot redirect an upload outside the job directory."""
        client, auth = self._client()
        job_id = client.post("/jobs", headers=auth).json()["job_id"]

        escape_target = self.jobs_root.parent / "pwned_abs"
        for hostile in ["../../../../escaped/pwned", str(escape_target)]:
            res = client.post(
                f"/jobs/{job_id}/upload/weights",
                params={"model_name": hostile},
                files={"file": ("w.pt", b"data", "application/octet-stream")},
                headers=auth,
            )
            assert res.status_code == 400
        assert not escape_target.exists()

    def test_validate_metadata_reports_non_json_file(self: Self) -> None:
        """An uploaded pickle / truncated file is reported as not JSON, not as 'all fields present'."""
        client, auth = self._client()
        job_id = client.post("/jobs", headers=auth).json()["job_id"]

        def validate(content: bytes) -> dict:
            client.post(f"/jobs/{job_id}/upload/model-metadata", params={"model_name": "m"},
                        files={"file": ("model_metadata.json", content, "application/json")}, headers=auth)
            return client.post(f"/jobs/{job_id}/validate/model-metadata", params={"model_name": "m"},
                               headers=auth).json()

        res = validate(b"\x80\x04\x95pickle bytes")
        assert res["ok"] is False and res["present_fields"] == []
        assert "epochs" in res["missing_fields"] and "not valid JSON" in res["error"]

        res = validate(b"[1, 2]")  # JSON, but not an object
        assert res["ok"] is False and res["present_fields"] == [] and res["error"]

        res = validate(b'{"epochs": 1}')  # still reports the missing fields individually
        assert res["ok"] is False and "epochs" in res["present_fields"] and "train_indices" in res["missing_fields"]

    def test_query_token_not_accepted_on_http(self: Self) -> None:
        """?token= must not authenticate HTTP routes — it lands in access logs."""
        from leakpro.webapp.backend import security

        client, _ = self._client()
        assert client.get("/jobs", params={"token": security.API_TOKEN}).status_code == 401

    def test_non_ascii_credentials_get_401_not_500(self: Self) -> None:
        """Garbage credentials must be rejected, not crash the auth path."""
        client, _ = self._client()
        assert client.get("/jobs", params={"token": "\u00fc"}).status_code == 401

    def test_static_spa_paths_stay_public(self: Self) -> None:
        """Fail-closed auth must still leave the SPA shell reachable."""
        client, _ = self._client()
        for path in ["/", "/index.html", "/assets/anything.js"]:
            assert client.get(path).status_code not in (401, 403), path
        # Anything else is protected by default
        assert client.get("/some/future/route").status_code == 401

    def test_server_side_path_confined(self: Self) -> None:
        """An arbitrary absolute path cannot be read through data-path."""
        client, auth = self._client()
        job_id = client.post("/jobs", headers=auth).json()["job_id"]
        res = client.post(f"/jobs/{job_id}/data-path", json={"path": "/etc/passwd"}, headers=auth)
        assert res.status_code == 400

    def test_legitimate_upload_still_works(self: Self) -> None:
        """The hardening does not break the normal flow."""
        client, auth = self._client()
        job_id = client.post("/jobs", headers=auth).json()["job_id"]
        res = client.post(
            f"/jobs/{job_id}/upload/weights",
            params={"model_name": "good_model"},
            files={"file": ("w.pt", b"data", "application/octet-stream")},
            headers=auth,
        )
        assert res.status_code == 200


def _valid_metadata_json() -> str:
    """A minimal valid model_metadata.json."""
    from leakpro.schemas import DataLoaderConfig, EvalOutput, LossConfig, MIAMetaDataSchema, OptimizerConfig

    return MIAMetaDataSchema(
        train_indices=[0, 1], test_indices=[2, 3], num_train=2, init_params={"num_classes": 2},
        optimizer=OptimizerConfig(name="adam", params={"lr": 0.01}),
        criterion=LossConfig(name="crossentropyloss", params={}),
        data_loader=DataLoaderConfig(params={"batch_size": 2, "shuffle": True}),
        epochs=1, train_result=EvalOutput(accuracy=0.75, loss=0.5),
        test_result=EvalOutput(accuracy=0.5, loss=0.7), dataset="toy",
    ).model_dump_json()


class TestUploadsAreNeverUnpickled:
    """Datasets, weights and metadata are read in formats that cannot run code (F-01/F-02/F-03)."""

    @pytest.fixture(autouse=True)
    def _isolated_jobs_root(self: Self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from leakpro.webapp.backend import main as backend_main

        monkeypatch.setattr(backend_main, "JOBS_ROOT", tmp_path)
        self.marker = tmp_path / "EXECUTED"

    def _client(self: Self) -> tuple:
        from fastapi.testclient import TestClient

        from leakpro.webapp.backend import security
        from leakpro.webapp.backend.main import app

        client = TestClient(app)
        auth = {"Authorization": f"Bearer {security.API_TOKEN}"}
        return client, auth, client.post("/jobs", headers=auth).json()["job_id"]

    def _payload(self: Self) -> bytes:
        import io

        import torch

        buf = io.BytesIO()
        torch.save({"weight": torch.ones(1), "x": _Canary(str(self.marker))}, buf)
        return buf.getvalue()

    def test_pickled_dataset_upload_rejected(self: Self) -> None:
        """A .pkl dataset gets a 400 pointing at the migration guide and is never loaded."""
        client, auth, job_id = self._client()
        res = client.post(f"/jobs/{job_id}/upload/data", headers=auth,
                          files={"file": ("data.pkl", self._payload(), "application/octet-stream")})
        assert res.status_code == 400
        assert "MIGRATING_FROM_PICKLE" in res.text
        assert not self.marker.exists()

    def test_unknown_dataset_format_rejected(self: Self) -> None:
        """Only the safe formats are accepted."""
        client, auth, job_id = self._client()
        res = client.post(f"/jobs/{job_id}/upload/data", headers=auth,
                          files={"file": ("data.pt", self._payload(), "application/octet-stream")})
        assert res.status_code == 400
        assert not self.marker.exists()

    def test_pickle_disguised_as_metadata_is_not_executed(self: Self) -> None:
        """/validate and /check read model_metadata.json as JSON, so a pickle there is just invalid."""
        client, auth, job_id = self._client()
        params = {"model_name": "m"}
        res = client.post(f"/jobs/{job_id}/upload/model-metadata", params=params, headers=auth,
                          files={"file": ("model_metadata.json", self._payload(), "application/json")})
        assert res.status_code == 200
        res = client.post(f"/jobs/{job_id}/validate/model-metadata", params=params, headers=auth)
        assert res.status_code == 200
        assert res.json()["ok"] is False
        assert client.post(f"/jobs/{job_id}/arch-config", headers=auth,
                           json={"preset": "tabular_mlp"}).status_code == 200
        client.post(f"/jobs/{job_id}/check", params=params, headers=auth)
        assert not self.marker.exists()

    def test_pickled_weights_are_not_executed(self: Self) -> None:
        """The compatibility check loads weights with weights_only=True only."""
        client, auth, job_id = self._client()
        params = {"model_name": "m"}
        client.post(f"/jobs/{job_id}/upload/weights", params=params, headers=auth,
                    files={"file": ("w.pt", self._payload(), "application/octet-stream")})
        assert client.post(f"/jobs/{job_id}/arch-config", headers=auth,
                           json={"preset": "tabular_mlp"}).status_code == 200
        res = client.post(f"/jobs/{job_id}/check", params=params, headers=auth)
        assert res.status_code == 200
        assert res.json()["ok"] is False
        assert not self.marker.exists()

    def test_valid_metadata_json_validates(self: Self) -> None:
        """A model_metadata.json written by LeakPro passes validation."""
        client, auth, job_id = self._client()
        params = {"model_name": "m"}
        client.post(f"/jobs/{job_id}/upload/model-metadata", params=params, headers=auth,
                    files={"file": ("model_metadata.json", _valid_metadata_json().encode(), "application/json")})
        res = client.post(f"/jobs/{job_id}/validate/model-metadata", params=params, headers=auth)
        assert res.json() == {"ok": True, "present_fields": res.json()["present_fields"], "missing_fields": [],
                              "invalid_fields": []}

    def test_metadata_missing_fields_are_reported(self: Self) -> None:
        """Missing fields come from the pydantic ValidationError."""
        import json

        client, auth, job_id = self._client()
        params = {"model_name": "m"}
        meta = json.loads(_valid_metadata_json())
        del meta["epochs"], meta["dataset"]
        client.post(f"/jobs/{job_id}/upload/model-metadata", params=params, headers=auth,
                    files={"file": ("model_metadata.json", json.dumps(meta).encode(), "application/json")})
        res = client.post(f"/jobs/{job_id}/validate/model-metadata", params=params, headers=auth).json()
        assert res["ok"] is False
        assert set(res["missing_fields"]) == {"epochs", "dataset"}
        assert res["invalid_fields"] == []

    def test_metadata_invalid_fields_are_not_reported_as_missing(self: Self) -> None:
        """A present field with a bad nested value is invalid, not missing; unknown keys are invalid too."""
        import json

        client, auth, job_id = self._client()
        params = {"model_name": "m"}
        meta = json.loads(_valid_metadata_json())
        meta["train_result"]["accuracy"] = 1.2
        meta["unexpected"] = 1
        client.post(f"/jobs/{job_id}/upload/model-metadata", params=params, headers=auth,
                    files={"file": ("model_metadata.json", json.dumps(meta).encode(), "application/json")})
        res = client.post(f"/jobs/{job_id}/validate/model-metadata", params=params, headers=auth).json()
        assert res["ok"] is False
        assert res["missing_fields"] == []
        assert res["invalid_fields"] == ["train_result", "unexpected"]
        assert "train_result" in res["present_fields"]
