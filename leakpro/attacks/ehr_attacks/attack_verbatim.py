#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Copy leakage: character-for-character spans shared with the source."""

from __future__ import annotations

from pydantic import ConfigDict, Field

from leakpro.attacks.ehr_attacks.abstract_ehr import AbstractEHRAttack, EHRAttackConfig
from leakpro.attacks.ehr_attacks.ehr_result import EHRResult
from leakpro.utils.import_helper import Self


class AttackVerbatim(AbstractEHRAttack):
    """Character-for-character copying, with a boilerplate null control."""

    attack_name = "verbatim"

    class AttackConfig(EHRAttackConfig):
        """Verbatim-copy settings."""

        model_config = ConfigDict(extra="forbid")

        verbatim_enabled: bool = Field(
            default=True,
            description="Run the verbatim exact-copy attack",
        )
        verbatim_seed: int = Field(
            default=40,
            description="Seed for the span-sampling step",
        )
        verbatim_null_controls: int = Field(
            default=20,
            description="Null controls distinguishing boilerplate from evidence",
        )

    def run_attack(self: Self) -> EHRResult:
        """Run exact-copy leakage with its null control."""
        from leakpro.ehr_engine.runner import family_verbatim  # noqa: PLC0415

        payload = family_verbatim(
            self.handler.sample,
            self.handler.ground_truth,
            self.engine_config,
            progress=self.progress,
        )
        return self.finish({"verbatim": payload})
