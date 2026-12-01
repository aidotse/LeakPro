#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Common contract for EHR synthetic-data attacks.

LeakPro drives every attack through the same surface, configs,
optuna_params, prepare_attack(), run_attack() and a result whose
save() the scheduler calls, so EHR attacks implement that surface once
here and only decide *which* engine family to run.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict

from leakpro.attacks.ehr_attacks.ehr_result import EHRResult, _json_fallback
from leakpro.input_handler.ehr_handler import EHRHandler
from leakpro.utils.import_helper import Self
from leakpro.utils.logger import logger


class EHRAttackConfig(BaseModel):
    """Per-attack settings.

    Anything not reserved is forwarded to the EHR engine's own config, which
    rejects keys it does not recognise, so a typo fails loudly instead of
    silently running with defaults.
    """

    model_config = ConfigDict(extra="allow")

    def engine_overrides(self) -> Dict[str, Any]:
        """Return the settings the engine should be given."""
        return dict(self.model_dump())


class AbstractEHRAttack(ABC):
    """Base class for one EHR synthetic-data attack family."""

    # Config model used for this family.
    AttackConfig: type[EHRAttackConfig] = EHRAttackConfig
    # Stable name used in configs, filenames and report headings.
    attack_name: str = "ehr"

    needs_ground_truth: bool = True

    def __init__(self, handler: EHRHandler, attack_config: Optional[Dict[str, Any]] = None) -> None:
        """Store the handler and parse this family's configuration.

        Args:
        ----
            handler: The EHR handler carrying config, sample and ground truth.
            attack_config: Settings from the audit's attack_list entry.

        """
        self.handler = handler
        self.configs: EHRAttackConfig = self.AttackConfig(**(attack_config or {}))
        # EHR attacks are deterministic retrieval work, not tunable training
        # loops, so there isn't anything for Optuna to search.
        self.optuna_params = 0
        self.bayesian_optimization = False
        self._engine_config: Dict[str, Any] = {}

    # ------------ LeakPro attack surface -----------------

    def description(self) -> Dict[str, Any]:
        """Describe this attack for logs and metadata."""
        return {
            "name": self.attack_name,
            "type": "synthetic",
            "modality": "ehr",
            "config": self.configs.model_dump(),
        }

    def set_effective_optuna_metadata(self: Self, user_attack_config: Dict[str, Any]) -> int: # noqa: ARG002
        """Record that this family has no optimisable parameters.

        Returns
        -------
            0 -- the number of parameters Optuna would search.

        """
        self.optuna_params = 0
        return 0

    def _hash_attack(self) -> str:
        """Stable digest of this attack's configuration."""
        blob = json.dumps(self.description(), sort_keys=True, default=_json_fallback)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def prepare_attack(self) -> None:
        """Apply engine settings and warm the shared data before running."""
        overrides = self.configs.engine_overrides()
        if overrides:
            self.handler.update_engine_config(overrides)
        self._engine_config = dict(self.handler.engine_config)
        _ = self.handler.sample
        if self.needs_ground_truth:
            _ = self.handler.ground_truth
        logger.info(f"Prepared EHR attack: {self.attack_name}")

    @abstractmethod
    def run_attack(self) -> EHRResult:
        """Execute the attack family and return its findings."""
        raise NotImplementedError

    # --------------------- helpers for subclasses ----------------------------

    @property
    def engine_config(self) -> Dict[str, Any]:
        """Engine config, as resolved during :meth: prepare_attack."""
        if not self._engine_config:
            self._engine_config = dict(self.handler.engine_config)
        return self._engine_config

    def progress(self, message: str) -> None:
        """Forward engine progress into LeakPro's log, tagged with this family."""
        logger.info(f"  {self.attack_name}: {message}")

    def finish(self, payload: Dict[str, Any]) -> EHRResult:
        """Wrap an engine findings dict in a schedulable result.

        Args:
        ----
            payload: Findings as the engine produced them.

        Returns:
        -------
            A result the scheduler can save and the report can render.

        """
        # Cohort sizes the findings builders need when the report is assembled
        # from per-family results. Read from the already-loaded truth only
        # does not trigger a load here.
        ground_truth = getattr(self.handler, "_ground_truth", None)
        context = ground_truth.to_summary() if ground_truth is not None else {}
        return EHRResult.build(
            result_name=self.attack_name,
            payload=payload,
            config=self.description(),
            context=context,
        )
