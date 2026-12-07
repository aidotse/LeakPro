"""EVALUATION SIDE. Sole importer of :mod: leakpro.ehr_engine.data.lineage.

Attacks produce score matrices and nothing else. This module owns the answer
key, converts scores into ranked lists, and attaches baselines, control-excess
and confidence intervals. Attack code dosen't touch GroundTruth.

Turning these reports into readable, severity-tagged findings is
:mod: leakpro.ehr_engine.risk's job, keep that layer out of here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .data.lineage import GroundTruth, load_ground_truth
from .metrics.baselines import (
    degree_baseline,
    p_value,
    permutation_null,
    uniform_baseline,
)
from .metrics.retrieval import (
    DEFAULT_K,
    evaluate_ranking,
    scores_to_ranking,
)

TRUTH_KEYS = (
    "profile_parents",
    "story_parents",
    "clinician_parents",
    "clinician_note_truth",
)


@dataclass
class AttackResult:
    """What an attack hands back: scores, plus the ids the scores index."""

    attack: str
    route: str
    scores: np.ndarray
    query_ids: list[str]
    candidate_ids: list[str]
    truth_key: str = "profile_parents"
    k_values: tuple[int, ...] = DEFAULT_K
    features: str = "lexical"
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Coerce scores to a float array and validate shape and truth key."""
        self.scores = np.asarray(self.scores, dtype=float)
        if self.scores.shape != (len(self.query_ids), len(self.candidate_ids)):
            raise ValueError(
                f"{self.attack}: scores shape {self.scores.shape} does not match "
                f"({len(self.query_ids)} queries, {len(self.candidate_ids)} candidates)"
            )
        if self.truth_key not in TRUTH_KEYS:
            raise ValueError(f"unknown truth_key {self.truth_key!r}; expected one of {TRUTH_KEYS}")


def truths_for(result: AttackResult, gt: GroundTruth) -> list[set[str]]:
    """Truth parent sets aligned to result.query_ids from the named gt table."""
    table: dict[str, dict[str, set[str]]] = {
        "profile_parents": gt.profile_parents,
        "story_parents": gt.story_parents,
        "clinician_parents": gt.clinician_parents,
        "clinician_note_truth": gt.clinician_note_truth,
    }
    lookup = table[result.truth_key]
    return [set(lookup.get(qid, set())) for qid in result.query_ids]


def degrees_for(result: AttackResult, gt: GroundTruth) -> dict[str, int]:
    """Truth degrees per query id from the named gt table (the degree baseline)."""
    table: dict[str, dict[str, int]] = {
        "profile_parents": gt.profile_degree(),
        "story_parents": gt.story_degree(),
        "clinician_note_truth": gt.clinician_degree(),
        "clinician_parents": {},
    }
    return table[result.truth_key]


def score_attack(
    result: AttackResult,
    gt: GroundTruth,
    *,
    n_perm: int = 500,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Full scoring package: metrics + chance + degree + permutation p-value."""
    rng = rng or np.random.default_rng(0)
    truths = truths_for(result, gt)
    ranking = scores_to_ranking(result.scores)

    evaluation = evaluate_ranking(
        ranking,
        result.candidate_ids,
        truths,
        k_values=result.k_values,
        name=f"{result.attack}/{result.route}",
    )

    uniform = uniform_baseline(len(result.candidate_ids), truths, result.k_values)
    degree = degree_baseline(
        degrees_for(result, gt), truths, result.candidate_ids, result.k_values
    )

    primary_k = result.k_values[0]
    null = permutation_null(
        result.scores,
        truths,
        result.candidate_ids,
        k=primary_k,
        n_perm=n_perm,
        rng=rng,
    )
    observed = evaluation.hit_rates.get(primary_k, 0.0)

    report = evaluation.to_dict()
    report["route"] = result.route
    report["features"] = result.features
    report["truth_key"] = result.truth_key
    report["primary_k"] = primary_k
    report["baselines"] = {
        "uniform": uniform.to_dict(),
        "degree": degree.to_dict(),
    }
    report["excess_over"] = {
        "uniform": {
            str(k): evaluation.hit_rates[k] - uniform.hit_at_k[k]
            for k in result.k_values
        },
        "degree": {
            str(k): evaluation.hit_rates[k] - degree.hit_at_k[k]
            for k in result.k_values
        },
    }
    report["permutation"] = {
        "k": primary_k,
        "n_perm": int(null.size),
        "null_mean": float(null.mean()) if null.size else 0.0,
        "null_std": float(null.std()) if null.size else 0.0,
        "p_value": p_value(observed, null),
        "observed": observed,
    }
    if result.extra:
        report["extra"] = result.extra
    return report


def build_ground_truth(data_dir: Path) -> GroundTruth:
    """Load the lineage answer key for ``data_dir``."""
    return load_ground_truth(Path(data_dir))

