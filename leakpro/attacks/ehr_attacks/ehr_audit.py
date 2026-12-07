#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Whole-audit entry point: run the EHR engine as its own CLI does.

This is the single-family form of the integration, one scheduler entry that
executes each configured engine attack and returns the complete findings dict.
Keeping it here means a LeakPro audit and an leakpro.ehr_engine CLI run are
the same computation, which is what makes their numbers comparable.
"""

from __future__ import annotations

from typing import Any, Dict

from leakpro.attacks.ehr_attacks.abstract_ehr import AbstractEHRAttack, EHRAttackConfig
from leakpro.attacks.ehr_attacks.ehr_result import EHRResult
from leakpro.utils.import_helper import Self
from leakpro.utils.logger import logger


class AttackEHRAudit(AbstractEHRAttack):
    """Run every configured EHR attack family in one scheduler entry."""

    attack_name = "ehr_audit"
    AttackConfig: type[EHRAttackConfig] = EHRAttackConfig

    def run_attack(self: Self) -> EHRResult:
        """Execute the engine's audit.

        Returns
        -------
            The engine's full findings dict, wrapped for LeakPro.

        """
        from leakpro.ehr_engine.runner import run as run_engine  # noqa: PLC0415

        def progress(message: str) -> None:
            logger.info(f"  ehr_audit: {message}")

        payload: Dict[str, Any] = run_engine(dict(self.engine_config), progress=progress)
        return self.finish(payload)
