#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Section-level linkage against same-heading controls."""

from __future__ import annotations

from typing import List

from pydantic import ConfigDict, Field

from leakpro.attacks.ehr_attacks.abstract_ehr import AbstractEHRAttack, EHRAttackConfig
from leakpro.attacks.ehr_attacks.ehr_result import EHRResult
from leakpro.utils.import_helper import Self


class AttackSectionLinkage(AbstractEHRAttack):
    """Two-choice section linkage, judged against same-heading controls."""

    attack_name = "section_linkage"
    # This family reads lineage_pairs.parquet directly and does not consult the
    # ground-truth object, so do not pay to load it.
    needs_ground_truth = False

    class AttackConfig(EHRAttackConfig):
        """Section-linkage settings."""

        model_config = ConfigDict(extra="forbid")

        section_relations: List[str] = Field(
            default=["content_inspiration", "style_inspiration"],
            description="Section relations tested by the linkage",
        )
        section_backends: List[str] = Field(
            default=["char", "word"],
            description="Similarity backends used for section linkage",
        )
        section_max_pairs: int = Field(
            default=5000,
            description="Maximum number of section pairs evaluated",
        )
        permutations: int = Field(
            default=1000,
            description="Permutations for the rank-significance test",
        )

    def run_attack(self: Self) -> EHRResult:
        """Run section-level linkage for every relation and backend."""
        from leakpro.ehr_engine.runner import family_section_linkage  # noqa: PLC0415

        payload = family_section_linkage(
            self.handler.data_dir,
            self.engine_config,
            progress=self.progress,
        )
        return self.finish({"section_linkage": payload})
