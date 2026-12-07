#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Disclosure: distinctiveness, attribute inference and singling out."""

from __future__ import annotations

from typing import List

from pydantic import ConfigDict, Field

from leakpro.attacks.ehr_attacks.abstract_ehr import AbstractEHRAttack, EHRAttackConfig
from leakpro.attacks.ehr_attacks.ehr_result import EHRResult
from leakpro.utils.import_helper import Self


class AttackDisclosure(AbstractEHRAttack):
    """Distinctiveness, attribute inference and singling out.

    Wraps the seeded Anonymeter evaluators: each repetition draws from a
    distinct child seed derived from the engine's seed config, so two
    runs of the same code on the same data agree.
    """

    attack_name = "disclosure"

    class AttackConfig(EHRAttackConfig):
        """Disclosure-attack settings."""

        model_config = ConfigDict(extra="forbid")

        inference_secrets: List[str] = Field(
            default=["top_heading", "top_note_type", "sex", "top_profession"],
            description="Attributes the adversary tries to recover",
        )
        inference_aux: List[str] = Field(
            default=["sex", "age", "n_notes", "n_sections", "n_headings", "top_profession"],
            description="Attributes visible to the adversary (auxiliary information)",
        )
        inference_attacks: int = Field(
            default=200,
            description="Number of inference attacks per secret",
        )
        inference_reps: int = Field(
            default=10,
            description="Repetitions per secret (distinct child seeds); mean is reported",
        )
        singling_out_cols: List[int] = Field(
            default=[1, 2],
            description="Column counts searched by the singling-out attack",
        )
        singling_out_attacks: int = Field(
            default=50,
            description="Number of singling-out attacks per column count",
        )
        singling_out_reps: int = Field(
            default=10,
            description="Repetitions per column count (distinct child seeds)",
        )
        singling_out_max_attempts: int = Field(
            default=1_000_000,
            description="Cap on unique-predicate search attempts per repetition",
        )
        quasi_identifiers: List[str] = Field(
            default=["sex", "age", "top_profession", "top_note_type"],
            description="Columns counted for k-anonymity",
        )

    def run_attack(self: Self) -> EHRResult:
        """Run the disclosure family."""
        from leakpro.ehr_engine.runner import family_disclosure  # noqa: PLC0415

        payload = family_disclosure(
            self.handler.sample,
            self.engine_config,
            progress=self.progress,
        )
        return self.finish({"disclosure": payload})
