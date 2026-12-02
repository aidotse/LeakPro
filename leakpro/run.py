#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Run scripts."""
from leakpro.attacks.gia_attacks.abstract_gia import AbstractGIA
from leakpro.utils.names import safe_component


def run_gia_attack(attack_object: AbstractGIA, experiment_name: str = "GIA",
                path:str = "./leakpro_output/results", save:bool = True) -> None:
    """Runs InvertingGradients."""
    # Checked before the attack runs: the name becomes a directory under ``path``.
    safe_component(experiment_name, "experiment_name")
    attack_object.prepare_attack()
    result_gen = attack_object.run_attack()
    for _, _, result_object in result_gen:
        if result_object is not None:
            break
    if save:
        result_object.save(name=experiment_name, path=path, config=attack_object.get_configs())
    return result_object
