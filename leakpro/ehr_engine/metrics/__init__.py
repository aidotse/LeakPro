"""Metrics: retrieval scoring, baselines, controls."""

from .baselines import (
    BaselineReport,
    degree_baseline,
    p_value,
    permutation_null,
    uniform_baseline,
    uniform_hit_at_k,
)
from .controls import (
    TwoChoiceResult,
    censored_visibility_control,
    section_pair_control,
    wilson,
)
from .groups import group_of, grouped_attribution
from .retrieval import (
    DEFAULT_K,
    RetrievalEvaluation,
    evaluate_ranking,
    link_level_recall,
    scores_to_ranking,
)

__all__ = [
    "DEFAULT_K",
    "BaselineReport",
    "RetrievalEvaluation",
    "TwoChoiceResult",
    "censored_visibility_control",
    "degree_baseline",
    "evaluate_ranking",
    "group_of",
    "grouped_attribution",
    "link_level_recall",
    "p_value",
    "permutation_null",
    "scores_to_ranking",
    "section_pair_control",
    "uniform_baseline",
    "uniform_hit_at_k",
    "wilson",
]
