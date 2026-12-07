"""Baselines a lift must be measured against.

Reporting hit@1 = 12% means nothing until we know what chance would
have scored. Three baselines, in increasing order of how generous they are:

uniform:
    Pick candidates at random. Analytic, no simulation, no noise.

degree:
    Always guess the mock patients most often cited as parents. Deterministic.
    This is the "just pick the popular ones" strategy and it beats uniform by
    roughly 1.5x which is why the naive uniform figure overstates
    lift if used on its own.

permutation:
    Shuffle the answer key across queries and re-score. Gives a null
    distribution and therefore a p-value, rather than a single number.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Sequence

import numpy as np

from .retrieval import DEFAULT_K, scores_to_ranking


def uniform_hit_at_k(n_candidates: int, n_relevant: int, k: int) -> float:
    """Exact P(at least one relevant item in the top k of a random ranking)."""
    if n_relevant <= 0 or k <= 0:
        return 0.0
    n_relevant = min(n_relevant, n_candidates)
    k = min(k, n_candidates)
    if k >= n_candidates:
        return 1.0 if n_relevant > 0 else 0.0
    # Hypergeometric miss probability: drawing k candidates while missing all
    # n_relevant relevant ones, inverted for the hit probability.
    p_miss = comb(n_candidates - n_relevant, k) / comb(n_candidates, k)
    return 1.0 - p_miss


def uniform_curve(
    n_candidates: int, n_relevant: int, k_values: Sequence[int] = DEFAULT_K
) -> dict[int, float]:
    """Expected hit@k under a uniform random ranking, per requested k."""
    return {k: uniform_hit_at_k(n_candidates, n_relevant, k) for k in k_values}


def degree_ranking(degrees: np.ndarray) -> np.ndarray:
    """Candidate indices ordered most-cited first (ties by ascending index)."""
    degrees = np.asarray(degrees, dtype=float)
    return np.argsort(-degrees, kind="stable")


def hit_counts_from_order(
    order: np.ndarray,
    truths: Sequence[set[str]],
    candidate_ids: Sequence[str],
    k_values: Sequence[int] = DEFAULT_K,
) -> dict[int, int]:
    """Query-independent: order is one global candidate ordering."""
    index_of = {cid: i for i, cid in enumerate(candidate_ids)}
    hits = dict.fromkeys(k_values, 0)
    for truth in truths:
        pool_truth = [index_of[t] for t in truth if t in index_of]
        if not pool_truth:
            continue
        ranks = np.flatnonzero(np.isin(order, pool_truth))
        best = int(ranks[0])
        for k in k_values:
            hits[k] += int(best < k)
    return hits


@dataclass
class BaselineReport:
    """Hit rates at each k for one naive baseline."""

    name: str
    n_queries: int
    k_values: tuple[int, ...]
    hit_at_k: dict[int, float]
    kind: str  # "chance" | "strategy" | "null"
    detail: str = ""

    def to_dict(self) -> dict:
        """JSON-ready projection of the baseline record."""
        return {
            "name": self.name,
            "kind": self.kind,
            "detail": self.detail,
            "n_queries": self.n_queries,
            "hit_at_k": {str(k): v for k, v in self.hit_at_k.items()},
        }


def uniform_baseline(
    n_candidates: int,
    truths: Sequence[set[str]],
    k_values: Sequence[int] = DEFAULT_K,
) -> BaselineReport:
    """Chance level, computed per-query from that query's answer-set size."""
    k_values = tuple(sorted({int(k) for k in k_values}))
    totals = dict.fromkeys(k_values, 0.0)
    n = 0
    for truth in truths:
        m = len(truth)
        if m == 0:
            continue
        n += 1
        for k in k_values:
            totals[k] += uniform_hit_at_k(n_candidates, m, k)
    return BaselineReport(
        name="uniform",
        kind="chance",
        detail="analytic P(hit@k) under a random ranking",
        n_queries=n,
        k_values=k_values,
        hit_at_k={k: (totals[k] / n if n else 0.0) for k in k_values},
    )


def degree_baseline(
    degrees: dict[str, int],
    truths: Sequence[set[str]],
    candidate_ids: Sequence[str],
    k_values: Sequence[int] = DEFAULT_K,
) -> BaselineReport:
    """"Always guess the most-cited mock patients." Deterministic strategy."""
    k_values = tuple(sorted({int(k) for k in k_values}))
    vec = np.array([float(degrees.get(cid, 0)) for cid in candidate_ids])
    order = degree_ranking(vec)
    hits = hit_counts_from_order(order, truths, candidate_ids, k_values)
    n = sum(1 for t in truths if t)
    return BaselineReport(
        name="degree",
        kind="strategy",
        detail="candidates ranked by how often they are cited as a parent",
        n_queries=n,
        k_values=k_values,
        hit_at_k={k: (hits[k] / n if n else 0.0) for k in k_values},
    )


def permutation_null(
    scores: np.ndarray,
    truths: Sequence[set[str]],
    candidate_ids: Sequence[str],
    *,
    k: int,
    n_perm: int = 1000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Null distribution of hit@k after shuffling the answer key across queries.

    Answers "could this many hits arise merely because some records are easy
    to rank highly?", a strictly stronger null than uniform chance.
    """
    rng = rng or np.random.default_rng(0)
    ranking = scores_to_ranking(scores)
    id_index = {cid: i for i, cid in enumerate(candidate_ids)}
    n_q, n_c = ranking.shape

    eligible: list[int] = []
    truth_idx: list[np.ndarray] = []
    for i, truth in enumerate(truths):
        idx = [id_index[t] for t in truth if t in id_index]
        if idx:
            eligible.append(i)
            truth_idx.append(np.asarray(idx, dtype=np.intp))
    n = len(eligible)
    if n == 0:
        return np.zeros(n_perm)

    # pos[i, c] = position of candidate c in query i's ranking
    pos = np.empty_like(ranking)
    np.put_along_axis(
        pos,
        ranking,
        np.broadcast_to(np.arange(n_c, dtype=ranking.dtype), ranking.shape),
        axis=1,
    )
    rows = pos[eligible]

    null = np.empty(n_perm, dtype=float)
    for p in range(n_perm):
        perm = rng.permutation(n)
        best = np.empty(n, dtype=np.int64)
        for slot in range(n):
            best[slot] = rows[slot, truth_idx[perm[slot]]].min()
        null[p] = float((best < k).sum()) / n
    return null


def p_value(observed: float, null: np.ndarray) -> float:
    """One-sided Monte-Carlo p-value: P(null >= observed)."""
    if null.size == 0:
        return float("nan")
    return float((1 + int((null >= observed).sum())) / (1 + null.size))
