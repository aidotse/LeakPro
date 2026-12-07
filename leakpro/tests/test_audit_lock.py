#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Audits in one process run one at a time; shadow model indices are checked per file (F-13)."""

import inspect
import os
import logging
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import yaml
from dotmap import DotMap

from leakpro import LeakPro
from leakpro.attacks.utils.shadow_model_handler import ShadowModelHandler
from leakpro.leakpro import _shared_handlers_generation
from leakpro.utils.logger import add_file_handler, logger
from leakpro.tests.constants import STORAGE_PATH, get_audit_config
from leakpro.tests.input_handler.tabular_input_handler import TabularInputHandler
from leakpro.tests.input_handler.tabular_utils import setup_tabular_test


@pytest.fixture
def config_path(manage_storage_directory: None) -> str:  # noqa: ARG001
    config = DotMap()
    config.target = setup_tabular_test()
    config.target.dpsgd_path = f"{STORAGE_PATH}/dummy_dpsgd_model.pt"
    config.audit = get_audit_config()  # LiRA + RMIA: both use the shared shadow model handler
    config.audit.data_modality = "tabular"
    path = f"{STORAGE_PATH}/audit_lock_test_config.yaml"
    with open(path, "w") as f:
        yaml.dump(config.toDict(), f)
    return path


def _leakpro(config_path: str, run_attacks: object = None) -> LeakPro:
    leakpro = LeakPro(TabularInputHandler, config_path)
    leakpro.attack_scheduler.run_attacks = run_attacks or (lambda use_optuna=False: [])  # noqa: ARG005
    return leakpro


def test_second_concurrent_audit_is_refused(config_path: str) -> None:
    started, release = threading.Event(), threading.Event()

    def blocking_run(use_optuna: bool = False) -> list:  # noqa: ARG001
        started.set()
        assert release.wait(60)
        return []

    first = _leakpro(config_path, blocking_run)
    errors: list = []
    thread = threading.Thread(target=lambda: errors.extend([first.run_audit()]))
    thread.start()
    try:
        assert started.wait(60)
        # Neither another run_audit nor building another audit (which re-initialises the shared
        # shadow model handler) may happen while the first audit runs.
        with pytest.raises(RuntimeError, match="already running in this process"):
            first.run_audit()
        with pytest.raises(RuntimeError, match="already running in this process"):
            LeakPro(TabularInputHandler, config_path)
    finally:
        release.set()
        thread.join(60)
    assert errors == [[]]

    # Once the first audit has finished, a new one works.
    assert _leakpro(config_path).run_audit() == []


def test_audit_refused_after_a_later_leakpro_replaced_the_handlers(config_path: str) -> None:
    first = _leakpro(config_path)
    second = _leakpro(config_path)
    with pytest.raises(RuntimeError, match="Another LeakPro object was created after this one"):
        first.run_audit()
    assert second.run_audit() == []
    assert second.run_audit() == []  # running the same audit again is fine


def test_only_audits_using_the_shared_handlers_are_refused_after_a_later_leakpro() -> None:
    """GIA/MINV audits and MIA attacks that need neither handler record no generation, so they still run."""
    no_handlers = SimpleNamespace(requires_shadow_models=False, requires_distillation_models=False)
    uses_handlers = SimpleNamespace()  # AbstractMIA's defaults: both handlers required
    mia_factory = SimpleNamespace(handlers_generation=7)
    assert _shared_handlers_generation(SimpleNamespace(attack_factory=mia_factory, attacks=[no_handlers])) is None
    assert _shared_handlers_generation(SimpleNamespace(attack_factory=mia_factory, attacks=[no_handlers, uses_handlers])) == 7
    assert _shared_handlers_generation(SimpleNamespace(attack_factory=object(), attacks=[uses_handlers])) is None


def test_audit_lock_released_after_a_failed_audit(config_path: str) -> None:
    def failing_run(use_optuna: bool = False) -> list:  # noqa: ARG001
        raise ValueError("attack failed")

    with pytest.raises(ValueError, match="attack failed"):
        _leakpro(config_path, failing_run).run_audit()
    assert _leakpro(config_path).run_audit() == []


def _audit_log_handlers(log: logging.Logger) -> list:
    return [h for h in log.handlers if getattr(h, "_leakpro_audit_log", False)]


def test_add_file_handler_replaces_the_previous_audit_log(tmp_path: Path) -> None:
    log = logging.getLogger("leakpro-test-add-file-handler")
    log.setLevel(logging.INFO)
    try:
        add_file_handler(log, str(tmp_path / "a" / "leakpro.log"))
        first = _audit_log_handlers(log)[0]
        add_file_handler(log, str(tmp_path / "b" / "leakpro.log"))
        add_file_handler(log, str(tmp_path / "b" / "leakpro.log"))  # same file: kept, not reopened
        (handler,) = _audit_log_handlers(log)
        assert handler.baseFilename == str(tmp_path / "b" / "leakpro.log")
        assert first.stream is None  # closed
        log.info("second audit")
        handler.flush()
        assert "second audit" in (tmp_path / "b" / "leakpro.log").read_text()
        assert "second audit" not in (tmp_path / "a" / "leakpro.log").read_text()
    finally:
        for handler in _audit_log_handlers(log):
            log.removeHandler(handler)
            handler.close()


def test_each_audit_logs_to_its_own_file(config_path: str, tmp_path: Path) -> None:
    with open(config_path) as f:
        config = yaml.safe_load(f)
    config["audit"]["output_dir"] = str(tmp_path / "second")
    second_config = tmp_path / "second.yaml"
    second_config.write_text(yaml.dump(config))

    first = _leakpro(config_path)
    first._handlers_generation = None  # as for an audit that does not use the shared handlers
    second = _leakpro(str(second_config))
    (handler,) = _audit_log_handlers(logger)
    assert handler.baseFilename == str(tmp_path / "second" / "leakpro.log")

    first.run_audit()
    (handler,) = _audit_log_handlers(logger)
    assert handler.baseFilename == os.path.abspath(first._log_path)
    second.run_audit()
    (handler,) = _audit_log_handlers(logger)
    assert handler.baseFilename == str(tmp_path / "second" / "leakpro.log")


def _bare_shadow_model_handler(storage_path: Path) -> object:
    """A ShadowModelHandler instance without the singleton or an input handler."""
    cls = inspect.getclosurevars(ShadowModelHandler).nonlocals["cls"]
    handler = object.__new__(cls)
    handler.storage_path = str(storage_path)
    handler.model_storage_name = "shadow_model"
    handler.metadata_storage_name = "metadata"
    return handler


def test_shadow_model_index_must_have_its_own_files(tmp_path: Path) -> None:
    # One stored model plus other files in the folder: the old len(os.listdir()) check let index 1 and 2 through.
    for name in ("shadow_model_0.pt", "metadata_0.json", "sm_0_abc.npz", "notes.txt"):
        (tmp_path / name).write_text("x")
    handler = _bare_shadow_model_handler(tmp_path)
    with mock.patch.object(type(handler), "_load_model", return_value=(torch.nn.Linear(1, 1), torch.nn.MSELoss())) as load_model, \
            mock.patch.object(type(handler), "_load_metadata", return_value={"meta": 0}) as load_metadata:
        handler._load_shadow_model(0)
        assert load_model.call_args.args[0] == str(tmp_path / "shadow_model_0.pt")
        assert handler._load_shadow_metadata(0) == {"meta": 0}
        assert load_metadata.call_args.args[0] == str(tmp_path / "metadata_0.json")
        for index in (1, 2, 3):
            with pytest.raises(ValueError, match=f"No shadow model with index {index} in "):
                handler._load_shadow_model(index)
            with pytest.raises(ValueError, match=f"No shadow model with index {index} in "):
                handler._load_shadow_metadata(index)
        with pytest.raises(ValueError, match="negative"):
            handler._load_shadow_model(-1)
