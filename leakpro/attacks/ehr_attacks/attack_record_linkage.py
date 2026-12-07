#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Record-level linkage: can a synthetic record be linked to its source."""

from __future__ import annotations

from typing import List

from pydantic import ConfigDict, Field

from leakpro.attacks.ehr_attacks.abstract_ehr import AbstractEHRAttack, EHRAttackConfig
from leakpro.attacks.ehr_attacks.ehr_result import EHRResult
from leakpro.utils.import_helper import Self


class AttackRecordLinkage(AbstractEHRAttack):
    """Can a synthetic record be linked back to the source record it came from?."""

    attack_name = "record_linkage"

    class AttackConfig(EHRAttackConfig):
        """Record-linkage settings."""

        model_config = ConfigDict(extra="forbid")

        linkage_backends: List[str] = Field(
            default=["char", "word", "structural", "ensemble", "embed"],
            description="Similarity backends used for linkage",
        )
        linkage_routes: List[str] = Field(
            default=["profile", "story"],
            description="Linkage routes: full patient profile or story sequence",
        )
        linkage_k: List[int] = Field(
            default=[1, 5, 10],
            description="Top-k cutoffs at which hit rates are reported",
        )
        permutations: int = Field(
            default=1000,
            description="Permutations for the rank-significance test",
        )

    def run_attack(self: Self) -> EHRResult:
        """Run record-level linkage over every configured route and backend."""
        from leakpro.ehr_engine.runner import family_record_linkage  # noqa: PLC0415

        payload = family_record_linkage(
            self.handler.sample,
            self.handler.ground_truth,
            self.engine_config,
            progress=self.progress,
        )
        return self.finish({"record_linkage": payload})
