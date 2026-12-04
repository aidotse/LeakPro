#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Timing-only linkage: whether visit dates alone identify a record."""

from __future__ import annotations

from typing import List

from pydantic import ConfigDict, Field

from leakpro.attacks.ehr_attacks.abstract_ehr import AbstractEHRAttack, EHRAttackConfig
from leakpro.attacks.ehr_attacks.ehr_result import EHRResult
from leakpro.utils.import_helper import Self


class AttackTemporal(AbstractEHRAttack):
    """Timing-only linkage: whether visit dates alone identify a synthetic record.

    The relative-time experiment. It runs the same ranking task as record
    linkage with text, demographics and diagnoses withheld from the distance,
    so whatever it recovers is attributable to when the patient was seen. The
    representation x distance table is returned in full, including the cells
    that sit under their baseline, because a null reported as a single best
    number cannot be told apart from a real one.
    """

    attack_name = "temporal"

    class AttackConfig(EHRAttackConfig):
        """Temporal-linkage settings."""

        model_config = ConfigDict(extra="forbid")

        temporal_enabled: bool = Field(
            default=True,
            description="Run the timing-only linkage attack",
        )
        temporal_representations: List[str] = Field(
            default=["absolute", "elapsed", "gaps", "normalized", "summary", "events"],
            description="Time representations compared (kept separate, never fused)",
        )
        temporal_distances: List[str] = Field(
            default=["dtw", "msm"],
            description="Time-series distances evaluated per representation",
        )
        temporal_k: List[int] = Field(
            default=[1, 5, 10],
            description="Top-k cutoffs at which hit rates are reported",
        )
        permutations: int = Field(
            default=1000,
            description="Permutations for the rank-significance test",
        )

    def run_attack(self: Self) -> EHRResult:
        """Rank every candidate journal per synthetic record using visit timing alone."""
        from leakpro.ehr_engine.runner import family_temporal  # noqa: PLC0415

        payload = family_temporal(
            self.handler.sample,
            self.handler.ground_truth,
            self.engine_config,
            progress=self.progress,
        )
        return self.finish({"temporal": payload})
