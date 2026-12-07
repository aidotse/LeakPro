# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Temporal linkage: whether a synthetic record matches its source by timing alone.

This is the relative-time experiment. It ranks every mock candidate for every
synthetic record using the shape of each record's visit-day history, no
text, no demographics, no diagnosis codes, so whatever it recovers is
attributable to timing or visit content alone.

The calendar year reaches the distance only through the absolute
representation, which is reported on its own as the date-leakage measurement.
On this sample mock notes fall in 1998-2003 and synthetic notes in 2018-2022,
so absolute dates separate the two corpora instead of matching records.

The events representation is the sixth and only multivariate one: each
visit day carries its contact types, headings and professions, so the distance
sees the clinical content in visit-day order. Its vocabulary is fitted once on
the pooled query and candidate set (leakpro.ehr_engine.features.events)
and the columns are z-scored over the pooled day matrix, one transform, both
sides.

The distances come from LeakPro's model-free pairwise entry point
(leakpro.signals.pairwise), which accepts unequal-length series and needs no
model, handler or shadow population. This module adds no distance maths of its
own.

Nothing here imports the answer key. Scores are returned and the runner
attributes them above the lineage wall.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from leakpro.ehr_engine.evaluate import AttackResult
from leakpro.ehr_engine.features.events import EVENT_REPRESENTATION, EventSpace
from leakpro.ehr_engine.features.temporal import REPRESENTATIONS, encode_all

# Each representation this family scores: the five univariate ones plus events.
ALL_REPRESENTATIONS: tuple[str, ...] = (*REPRESENTATIONS, EVENT_REPRESENTATION)


def _standardize(series: list[np.ndarray]) -> list[np.ndarray]:
    """Z-score each column across the pooled series group.

    Used by summary and events. For summary, visit-day count
    and duration in days differ by two orders of magnitude, so an
    unstandardized distance would be a duration distance with a rounding
    error on the visit-day count attached. For events, vocabulary-count
    and volume columns share one matrix and need the same footing. Standardizing across
    the pooled query and candidate sides one transform, both sides is
    what keeps the variables comparable and the coordinate systems identical:
    z-scoring a single-row query side maps it to zeros and a normalized
    distance from the zero vector to anything is 1, so every cell ties
    and the ranking degenerates to candidate index order.

    Args:
        series (list[np.ndarray]): Arrays of shape (n_steps, n_features),
            all sharing n_features.

    Returns:
        list[np.ndarray]: The same arrays, columns z-scored over the pool.

    """
    pooled = np.vstack(series)
    mean = pooled.mean(axis=0)
    std = pooled.std(axis=0)
    std[std == 0.0] = 1.0
    return [(s - mean) / std for s in series]


def temporal_linkage(
    queries: Sequence,
    candidates: Sequence,
    *,
    representation: str,
    distance: str = "dtw",
    k_values: Sequence[int] = (1, 5, 10),
) -> AttackResult:
    """Rank every candidate journal for every query using time alone.

    Args:
        queries (Sequence): Synthetic records.

        candidates (Sequence): Mock records forming the candidate pool.

        representation (str): One of ALL_REPRESENTATIONS, the five
            univariate ones from leakpro.ehr_engine.features.temporal plus events.

        distance (str): "dtw" or "msm", passed to LeakPro's pairwise module.

        k_values (Sequence[int]): Cut-offs for Hit@K.

    Returns:
        AttackResult: Scores where higher means more similar, indexed by the
        records each representation could encode.

    Raises:
        ValueError: If representation is unknown or either side is empty
            once non-encodable records are dropped.

    """
    if representation not in ALL_REPRESENTATIONS:
        raise ValueError(f"unknown representation {representation!r}; expected one of {ALL_REPRESENTATIONS}.")

    if representation == EVENT_REPRESENTATION:
        # One pooled vocabulary, candidates first (FeatureSpace precedent), then
        # one column z-score over the pooled day matrix never one transform
        # per side (see _standardize).
        space = EventSpace().fit(list(candidates) + list(queries))
        query_ids, query_series = space.transform(queries)
        candidate_ids, candidate_series = space.transform(candidates)
        combined = _standardize(query_series + candidate_series)
        query_series = combined[: len(query_series)]
        candidate_series = combined[len(query_series) :]
        extra_context = {"n_event_columns": space.width}
    else:
        query_ids, query_series = encode_all(queries, representation)
        candidate_ids, candidate_series = encode_all(candidates, representation)
        extra_context = {}

    if representation == "summary":
        # One transform over the pooled sides, no one per side: z-scoring a
        # single-row query set maps it to zeros and a normalized distance from
        # the zero vector to anything is 1 every cell ties and the
        # ranking degenerates to candidate index order.
        combined = _standardize(query_series + candidate_series)
        query_series = combined[: len(query_series)]
        candidate_series = combined[len(query_series) :]

    from leakpro.ehr_engine.paths import ensure_leakpro_importable  # noqa: PLC0415

    ensure_leakpro_importable()
    from leakpro.signals.pairwise import pairwise_matrix  # noqa: PLC0415

    distances = pairwise_matrix(query_series, candidate_series, method=distance, normalize=True)

    return AttackResult(
        attack="temporal",
        route=representation,
        scores=-distances,
        query_ids=query_ids,
        candidate_ids=candidate_ids,
        truth_key="profile_parents",
        k_values=tuple(k_values),
        features=f"temporal/{representation}",
        extra={
            "representation": representation,
            "distance": distance,
            "n_queries_encoded": len(query_ids),
            "n_candidates_encoded": len(candidate_ids),
            "n_queries_dropped": len(queries) - len(query_ids),
            "n_candidates_dropped": len(candidates) - len(candidate_ids),
            **extra_context,
        },
    )
