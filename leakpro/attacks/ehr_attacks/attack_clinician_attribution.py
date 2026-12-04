#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Clinician attribution: can a synthetic note be traced to its clinician."""

from __future__ import annotations

from typing import List

from pydantic import ConfigDict, Field

from leakpro.attacks.ehr_attacks.abstract_ehr import AbstractEHRAttack, EHRAttackConfig
from leakpro.attacks.ehr_attacks.ehr_result import EHRResult
from leakpro.utils.import_helper import Self


class AttackClinicianAttribution(AbstractEHRAttack):
    """Can a synthetic note be attributed to the clinician behind its source?."""

    attack_name = "clinician_attribution"

    class AttackConfig(EHRAttackConfig):
        """Clinician-attribution settings."""

        model_config = ConfigDict(extra="forbid")

        clinician_backends: List[str] = Field(
            default=["word", "char", "ensemble"],
            description="Similarity backends used for attribution",
        )
        permutations: int = Field(
            default=1000,
            description="Permutations for the rank-significance test",
        )

    def run_attack(self: Self) -> EHRResult:
        """Run clinician attribution for every backend, with degree decomposition."""
        from leakpro.ehr_engine.runner import family_clinician_attribution  # noqa: PLC0415

        payload = family_clinician_attribution(
            self.handler.sample,
            self.handler.ground_truth,
            self.engine_config,
            progress=self.progress,
        )
        return self.finish({"clinician_attribution": payload})
