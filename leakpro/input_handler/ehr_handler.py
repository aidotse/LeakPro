#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Input handler for EHR (electronic health record) synthetic-data audits.

An EHR audit has no trained model to interrogate -- the artefact under test is
the dataset itself. The handler therefore plays a narrower role than the MIA and
MInvA handlers: it owns the audit configuration and loads the record sample once,
so every attack in the run reads the same in-memory data.

The sample is loaded through the hosted EHR attack engine
(``leakpro.ehr_engine``), which resolves records through a single canonical
schema. This module is the only place LeakPro hands engine config to it.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from torch.utils.data import Dataset

from leakpro.input_handler.abstract_input_handler import AbstractInputHandler
from leakpro.utils.logger import logger


class EHRHandler(AbstractInputHandler, role="data"):
    """Dataset-backed handler for synthetic-data (EHR) audits.

    Args:
    ----
        data_dir: Evaluation-artifact directory. When None the engine locates
            its configured simulation sample; attack-visible records come from PostgreSQL.
        engine_config: Overrides merged over the engine's default config.
            Keys must be ones the engine recognises -- it rejects unknown keys
            rather than silently ignoring them.

    """

    class UserDataset(Dataset):
        """Record-id view over the loaded sample.

        Synthetic-data attacks iterate records directly rather than in
        minibatches, so this exists to satisfy the handler protocol without
        pretending there is a tensor dataset here.
        """

        def __init__(self, record_ids: Any, targets: Any = None, **_kwargs: Any) -> None:  # noqa: ANN401
            self.data = list(record_ids)
            self.targets = list(record_ids) if targets is None else list(targets)

        def __len__(self) -> int:
            """Number of records in the dataset."""
            return len(self.data)

        def __getitem__(self, index: int) -> Any:  # noqa: ANN401
            """Record id at ``index``."""
            return self.data[index]

    def __init__(self, data_dir: Optional[str] = None, engine_config: Optional[Dict[str, Any]] = None) -> None:
        self._data_dir = data_dir
        self._engine_config_overrides = dict(engine_config or {})
        # Set by LeakPro.setup_handler() once the audit config has been read.
        self.configs: Any = None
        self.modality_extension: Any = None

        self._sample: Optional[Dict[str, Any]] = None
        self._ground_truth: Any = None
        self._engine_config: Optional[Dict[str, Any]] = None
        self.dataset: Optional[EHRHandler.UserDataset] = None

    # -- configuration ---------------------------------------------------

    @property
    def engine_config(self) -> Dict[str, Any]:
        """The engine config, resolved against its defaults on first access."""
        if self._engine_config is None:
            from leakpro.ehr_engine.runner import DEFAULT_CONFIG  # noqa: PLC0415

            config = dict(DEFAULT_CONFIG)
            config.update(self._engine_config_overrides)
            if self._data_dir is not None:
                config["data_dir"] = self._data_dir
            self._engine_config = config
        return self._engine_config

    def update_engine_config(self, overrides: Dict[str, Any]) -> None:
        """Merge further engine config overrides.

        Attack-level settings arrive here after the audit config is parsed, so
        they land on top of constructor-provided values.
        """
        unknown = set(overrides) - set(self.engine_config)
        if unknown:
            raise ValueError(f"unknown EHR engine config keys: {sorted(unknown)}")
        if overrides.get("source", self.engine_config.get("source")) != "postgres":
            raise ValueError("EHR audits require PostgreSQL as the attack-side record source.")
        self._engine_config_overrides.update(overrides)
        self._engine_config = {**self.engine_config, **overrides}

    # -- data ------------------------------------------------------------

    @property
    def sample(self) -> Dict[str, Any]:
        """Load the record sample once and share it across attacks."""
        if self._sample is None:
            from leakpro.ehr_engine.data.db import read_sample  # noqa: PLC0415

            if self.engine_config.get("source") != "postgres":
                raise ValueError("EHR audits require PostgreSQL as the attack-side record source.")
            logger.info("Loading EHR records from PostgreSQL")
            self._sample = read_sample()
            if "synthetic" not in self._sample or "mock" not in self._sample:
                raise FileNotFoundError("need both synthetic and mock records in PostgreSQL")
            self.dataset = EHRHandler.UserDataset(
                [record.record_id for record in self._sample["synthetic"]]
            )
        return self._sample

    @property
    def ground_truth(self) -> Any:  # noqa: ANN401
        """Lineage ground truth, loaded once."""
        if self._ground_truth is None:
            from leakpro.ehr_engine.data.lineage import load_ground_truth  # noqa: PLC0415
            from leakpro.ehr_engine.runner import resolve_data_dir  # noqa: PLC0415

            self._ground_truth = load_ground_truth(resolve_data_dir(self.engine_config))
        return self._ground_truth

    @property
    def data_dir(self) -> Any:  # noqa: ANN401
        """Resolved sample directory."""
        from leakpro.ehr_engine.runner import resolve_data_dir  # noqa: PLC0415

        return resolve_data_dir(self.engine_config)

    # -- protocol stubs --------------------------------------------------

    def train(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        """Not applicable: EHR audits train no model."""
        raise NotImplementedError("EHR audits are dataset-only; there is no model to train.")

    def eval(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        """Not applicable: EHR audits evaluate no model."""
        raise NotImplementedError("EHR audits are dataset-only; there is no model to evaluate.")
