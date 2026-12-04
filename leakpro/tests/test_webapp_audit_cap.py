#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""LEAKPRO_WEBAPP_AUDIT_WORKERS above 1 is capped to 1 until audits run in their own process (F-13)."""

import importlib
import os
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from unittest import mock

import pytest

pytest.importorskip("fastapi", reason="webapp extras (fastapi) not installed")

from leakpro.utils.import_helper import Self  # noqa: E402


class TestAuditWorkerSetting:
    """The setting is read at import time, so the module is reloaded (and restored afterwards)."""

    @pytest.fixture(autouse=True)
    def _restore_security_module(self: Self) -> Iterator[None]:
        from leakpro.webapp.backend import security

        self.security = security
        saved = dict(vars(security))
        yield
        vars(security).clear()
        vars(security).update(saved)

    def _load(self: Self, monkeypatch: pytest.MonkeyPatch, **env: str) -> ModuleType:
        for key in [k for k in os.environ if k.startswith("LEAKPRO_WEBAPP_")]:
            monkeypatch.delenv(key)
        monkeypatch.setenv("LEAKPRO_WEBAPP_TOKEN", "test-token")
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        return importlib.reload(self.security)

    def test_values_above_one_are_capped_with_a_warning(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        security = self._load(monkeypatch, LEAKPRO_WEBAPP_AUDIT_WORKERS="4")
        assert security.AUDIT_WORKERS_REQUESTED == 4
        assert security.AUDIT_WORKERS == 1
        warning = security.audit_workers_warning()
        assert "LEAKPRO_WEBAPP_AUDIT_WORKERS=4 is capped to 1" in warning
        assert "own process" in warning
        assert warning in security.startup_banner()

    def test_default_has_no_warning(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        security = self._load(monkeypatch)
        assert (security.AUDIT_WORKERS_REQUESTED, security.AUDIT_WORKERS) == (1, 1)
        assert security.audit_workers_warning() is None
        assert "capped" not in security.startup_banner()

    def test_invalid_values_still_fail_at_startup(self: Self, monkeypatch: pytest.MonkeyPatch) -> None:
        for value in ("0", "many"):
            with pytest.raises(RuntimeError, match="LEAKPRO_WEBAPP_AUDIT_WORKERS"):
                self._load(monkeypatch, LEAKPRO_WEBAPP_AUDIT_WORKERS=value)


def test_audit_executor_has_one_worker_and_startup_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from leakpro.webapp.backend import main as backend_main
    from leakpro.webapp.backend import security

    assert backend_main._audit_executor._max_workers == 1
    monkeypatch.setattr(backend_main, "JOBS_ROOT", tmp_path)
    monkeypatch.setattr(backend_main, "_jobs", {})
    monkeypatch.setattr(security, "AUDIT_WORKERS_REQUESTED", 4)
    with mock.patch.object(backend_main._logger, "warning") as warning, TestClient(backend_main.app):
        pass
    assert any("LEAKPRO_WEBAPP_AUDIT_WORKERS=4 is capped to 1" in str(call.args[0]) for call in warning.call_args_list)
