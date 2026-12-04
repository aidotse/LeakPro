#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Linkage on compressed structural features: uncompressed vs PCA vs copula."""

from __future__ import annotations

from typing import List

from pydantic import ConfigDict, Field

from leakpro.attacks.ehr_attacks.abstract_ehr import AbstractEHRAttack, EHRAttackConfig
from leakpro.attacks.ehr_attacks.ehr_result import EHRResult
from leakpro.utils.import_helper import Self


class AttackAggregation(AbstractEHRAttack):
    """Linkage on compressed structural features: uncompressed vs PCA vs copula.

    Experiment 4 of the specification. The engine fits one PCA (or one
    Gaussian-copula rank transform) on the pooled query and candidate matrix,
    applies it to both sides and returns the before/after table, the
    uncompressed control beside every compressed number, because a drop after
    compression is evidence discarded, never privacy gained.
    """

    attack_name = "aggregation"

    class AttackConfig(EHRAttackConfig):
        """Aggregation-experiment settings."""

        model_config = ConfigDict(extra="forbid")

        aggregation_enabled: bool = Field(
            default=True,
            description="Run the aggregation (compression) experiment",
        )
        aggregation_routes: List[str] = Field(
            default=["profile", "story"],
            description="Structural routes whose features are compressed",
        )
        aggregation_pca_components: List[int] = Field(
            default=[5, 10, 25, 50],
            description="PCA component counts evaluated alongside the uncompressed control",
        )
        aggregation_include_copula: bool = Field(
            default=True,
            description="Include the Gaussian-copula rank transform variant",
        )
        permutations: int = Field(
            default=1000,
            description="Permutations for the rank-significance test",
        )

    def run_attack(self: Self) -> EHRResult:
        """Score candidate-pool linkage on the structural space, before and after compression."""
        from leakpro.ehr_engine.runner import family_aggregation  # noqa: PLC0415

        payload = family_aggregation(
            self.handler.sample,
            self.handler.ground_truth,
            self.engine_config,
            progress=self.progress,
        )
        return self.finish({"aggregation": payload})
