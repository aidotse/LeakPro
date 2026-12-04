#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Direct identity-token leakage: names, identity numbers, contact details."""

from __future__ import annotations

from pydantic import ConfigDict, Field

from leakpro.attacks.ehr_attacks.abstract_ehr import AbstractEHRAttack, EHRAttackConfig
from leakpro.attacks.ehr_attacks.ehr_result import EHRResult
from leakpro.utils.import_helper import Self


class AttackPII(AbstractEHRAttack):
    """Direct identity-token leakage: names, identity numbers, contact details.

    The one family that needs neither a model nor a similarity threshold and
    therefore the one whose zero a reader can check without trusting us.
    """

    attack_name = "pii"

    class AttackConfig(EHRAttackConfig):
        """PII-scan settings."""

        model_config = ConfigDict(extra="forbid")

        pii_enabled: bool = Field(
            default=True,
            description="Run the identity-token scan",
        )
        pii_top_per_query: int = Field(
            default=3,
            description="Closest source records consulted per synthetic note",
        )

    def run_attack(self: Self) -> EHRResult:
        """Scan synthetic text for identity tokens belonging to real cohort members."""
        from leakpro.ehr_engine.runner import family_pii  # noqa: PLC0415

        payload = family_pii(
            self.handler.sample,
            self.handler.ground_truth,
            self.engine_config,
            progress=self.progress,
        )
        return self.finish({"pii": payload})
