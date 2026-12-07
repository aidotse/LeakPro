#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Module that contains the AttackFactory class which is responsible for creating the attack objects."""


from leakpro.attacks.mia_attacks.abstract_mia import AbstractMIA
from leakpro.attacks.mia_attacks.attack_p import AttackP
from leakpro.attacks.mia_attacks.base import AttackBASE
from leakpro.attacks.mia_attacks.dts import AttackDTS
from leakpro.attacks.mia_attacks.HSJ import AttackHopSkipJump
from leakpro.attacks.mia_attacks.lira import AttackLiRA
from leakpro.attacks.mia_attacks.llm.ez_mia import AttackEZMIA
from leakpro.attacks.mia_attacks.llm.wbc import AttackWBC
from leakpro.attacks.mia_attacks.loss_trajectory import AttackLossTrajectory
from leakpro.attacks.mia_attacks.multi_signal_lira import AttackMSLiRA
from leakpro.attacks.mia_attacks.oslo import AttackOSLO
from leakpro.attacks.mia_attacks.qmia import AttackQMIA
from leakpro.attacks.mia_attacks.ramia import AttackRaMIA
from leakpro.attacks.mia_attacks.rmia import AttackRMIA
from leakpro.attacks.mia_attacks.seq_mia import AttackSeqMIA
from leakpro.attacks.mia_attacks.yoqo import AttackYOQO
from leakpro.attacks.utils.distillation_model_handler import DistillationModelHandler
from leakpro.attacks.utils.shadow_model_handler import ShadowModelHandler
from leakpro.input_handler.mia_handler import MIAHandler
from leakpro.utils.logger import logger


class AttackFactoryMIA:
    """Class responsible for creating the attack objects."""

    attack_classes = {
        "population": AttackP,
        "rmia": AttackRMIA,
        "qmia": AttackQMIA,
        "loss_traj":AttackLossTrajectory,
        "seqmia":AttackSeqMIA,
        "lira": AttackLiRA,
        "HSJ" : AttackHopSkipJump,
        "yoqo": AttackYOQO,
        "base": AttackBASE,
        "ramia": AttackRaMIA,
        "multi_signal_lira": AttackMSLiRA,
        "dts": AttackDTS,
        "oslo": AttackOSLO,
        "ez_mia": AttackEZMIA,
        "wbc": AttackWBC,
    }

    # Shared variables for all attacks
    shadow_model_handler = None
    distillation_model_handler = None
    #: Incremented each time create_attack (re)initialises the shared handlers above. LeakPro
    #: compares it to detect that a later LeakPro object replaced the handlers its attacks use.
    handlers_generation = 0

    @classmethod
    def create_attack(cls, name: str, attack_config: dict, handler: MIAHandler) -> AbstractMIA:  # noqa: ANN102
        """Create the attack object.

        Args:
        ----
            name (str): The name of the attack.
            attack_config (dict): The configuration for the attack.
            handler (MIAHandler): The input handler object.

        Returns:
        -------
            AttackBase: An instance of the attack object.

        Raises:
        ------
            ValueError: If the attack type is unknown.

        """

        attack_cls = cls.attack_classes.get(name)
        if attack_cls is None:
            raise ValueError(f"Unknown attack type: {name}")

        # Auxiliary-model handlers are only built for attacks that declare they need them.
        # Every pre-existing attack inherits True from AbstractMIA, so their behaviour is unchanged.
        if getattr(attack_cls, "requires_shadow_models", True):
            if AttackFactoryMIA.shadow_model_handler is None:
                logger.info("Creating shadow model handler singleton")
            else:
                logger.info("Shadow model handler singleton already exists, updating state")
            AttackFactoryMIA.shadow_model_handler = ShadowModelHandler(handler)
            AttackFactoryMIA.handlers_generation += 1

        if getattr(attack_cls, "requires_distillation_models", True):
            if AttackFactoryMIA.distillation_model_handler is None:
                logger.info("Creating distillation model handler singleton")
            else:
                logger.info("Distillation model handler singleton already exists, updating state")
            AttackFactoryMIA.distillation_model_handler = DistillationModelHandler(handler)
            AttackFactoryMIA.handlers_generation += 1

        attack_object = attack_cls(handler, attack_config)
        attack_object.set_effective_optuna_metadata(attack_config) # remove optuna metadata if params not will be optimized
        return attack_object
