#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Factory that turns attack_list entries into EHR attack objects.

Mirrors AttackFactoryMIA: the scheduler asks for an attack by name and this
class decides which EHR family that is. New families register here and become
selectable from YAML with no scheduler changes.
"""

from __future__ import annotations

from typing import Dict

from leakpro.attacks.ehr_attacks.abstract_ehr import AbstractEHRAttack
from leakpro.attacks.ehr_attacks.attack_aggregation import AttackAggregation
from leakpro.attacks.ehr_attacks.attack_clinician_attribution import AttackClinicianAttribution
from leakpro.attacks.ehr_attacks.attack_disclosure import AttackDisclosure
from leakpro.attacks.ehr_attacks.attack_pii import AttackPII
from leakpro.attacks.ehr_attacks.attack_record_linkage import AttackRecordLinkage
from leakpro.attacks.ehr_attacks.attack_section_linkage import AttackSectionLinkage
from leakpro.attacks.ehr_attacks.attack_temporal import AttackTemporal
from leakpro.attacks.ehr_attacks.attack_verbatim import AttackVerbatim
from leakpro.attacks.ehr_attacks.ehr_audit import AttackEHRAudit
from leakpro.input_handler.ehr_handler import EHRHandler
from leakpro.utils.import_helper import Any


class AttackFactoryEHR:
    """Registry of available EHR synthetic-data attacks."""

    attack_classes: Dict[str, type[AbstractEHRAttack]] = {
        # Whole audit in one entry, every family, as the engine's
        # own CLI would run it.
        "ehr_audit": AttackEHRAudit,
        # The same work, one scheduler entry per family.
        "record_linkage": AttackRecordLinkage,
        "section_linkage": AttackSectionLinkage,
        "clinician_attribution": AttackClinicianAttribution,
        "disclosure": AttackDisclosure,
        "verbatim": AttackVerbatim,
        "pii": AttackPII,
        "temporal": AttackTemporal,
        "aggregation": AttackAggregation,
    }

    @classmethod
    def create_attack(
        cls,
        name: str,
        attack_config: Dict[str, Any],
        handler: EHRHandler,
    ) -> AbstractEHRAttack:
        """Instantiate an attack by name.

        Args:
        ----
            name (str): Entry in ``audit.attack_list``.
            attack_config (dict): Settings for that entry, without ``attack``.
            handler (EHRHandler): Handler supplying config, sample and truth.

        Returns:
        -------
            The configured attack object.

        Raises:
        ------
            ValueError: If no EHR family answers to name.

        """
        if name in cls.attack_classes:
            attack = cls.attack_classes[name](handler, attack_config)
            attack.set_effective_optuna_metadata(attack_config)
            return attack
        raise ValueError(f"Unknown attack type: {name}")
