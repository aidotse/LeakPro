"""Retrieval metrics for set-valued ground truth.

Every metric answers the same shape of question "given a ranking of all
candidate records, how well did the true parent(s) do?", but the answer key
holds 2 to 5 correct records per query, so a single hit says little about
the other four. That is why hit@k is always reported next to
average precision, per-link recall, precision@k and exact parent-set
recovery. The last two are what the specification asks for alongside hit@k:
precision@k says how much of the top-k a reader would have to inspect and
exact parent-set recovery says whether the whole parent set came back
the strictest reading of "matched this record" and the one hit@k cannot
express because it only ever asks about the first correct answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

DEFAULT_K = (1, 5, 10)


def scores_to_ranking(scores: np.ndarray) -> np.ndarray:
    """Descending candidate indices, ties broken by ascending index (stable)."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2:
        raise ValueError(f"expected a 2-D score matrix, got shape {scores.shape}")
    # stable sort on negated score gives deterministic tie-breaking
    return np.argsort(-scores, axis=1, kind="stable")


@dataclass
class RetrievalEvaluation:
    """Retrieval metrics for one attack variant."""

    name: str
    n_queries: int
    n_skipped: int
    n_links: int
    k_values: tuple[int, ...]
    hit_at_k: dict[int, int] = field(default_factory=dict) # counts
    exact_set_hits: int = 0
    mrr_sum: float = 0.0
    ap_sum: float = 0.0
    ndcg_sum: dict[int, float] = field(default_factory=dict)
    link_hits: dict[int, int] = field(default_factory=dict)
    per_query_hit: list[bool] = field(default_factory=list, repr=False)

    # --------------------- derived ---------------------
    @property
    def hit_rates(self) -> dict[int, float]:
        """hit_at_k normalised by query count; 0.0 when there are no queries."""
        return {k: (v / self.n_queries if self.n_queries else 0.0)
                for k, v in self.hit_at_k.items()}

    @property
    def mrr(self) -> float:
        """Mean reciprocal rank; 0.0 when there are no queries."""
        return self.mrr_sum / self.n_queries if self.n_queries else 0.0

    @property
    def map(self) -> float:
        """Mean average precision over queries."""
        return self.ap_sum / self.n_queries if self.n_queries else 0.0

    @property
    def mean_ndcg(self) -> dict[int, float]:
        """ndcg_sum normalised by query count, per k."""
        return {k: (v / self.n_queries if self.n_queries else 0.0)
                for k, v in self.ndcg_sum.items()}

    @property
    def link_recall(self) -> dict[int, float]:
        """link_hits / n_links per k; 0.0 when there are no links."""
        return {k: (v / self.n_links if self.n_links else 0.0)
                for k, v in self.link_hits.items()}

    @property
    def precision_at_k(self) -> dict[int, float]:
        """Mean |truth ∩ top-k| / k. Precision divides by k, recall by |truth|."""
        return {k: (v / (self.n_queries * k) if self.n_queries else 0.0)
                for k, v in self.link_hits.items()}

    @property
    def exact_set_recovery(self) -> float:
        """Share of queries whose top-|truth| candidates are the parent set."""
        return self.exact_set_hits / self.n_queries if self.n_queries else 0.0

    def to_dict(self) -> dict:
        """JSON-ready projection of the retrieval metrics."""
        return {
            "name": self.name,
            "n_queries": self.n_queries,
            "n_skipped_no_truth_in_pool": self.n_skipped,
            "n_links": self.n_links,
            "hit_at_k": {str(k): v for k, v in self.hit_rates.items()},
            "mrr": self.mrr,
            "map": self.map,
            "ndcg_at_k": {str(k): v for k, v in self.mean_ndcg.items()},
            "link_recall_at_k": {str(k): v for k, v in self.link_recall.items()},
            "precision_at_k": {str(k): v for k, v in self.precision_at_k.items()},
            "exact_parent_set_recovery": self.exact_set_recovery,
            "n_exact_parent_sets_recovered": self.exact_set_hits,
        }


def evaluate_ranking(
    ranking: np.ndarray,
    candidate_ids: Sequence[str],
    truths: Sequence[set[str]],
    *,
    k_values: Sequence[int] = DEFAULT_K,
    name: str = "retrieval",
) -> RetrievalEvaluation:
    """Score a ranking against set-valued ground truth.

    Queries whose truth set does not intersect the candidate pool are skipped
    and counted, not silently counted as failures.
    """
    k_values = tuple(sorted({int(k) for k in k_values}))
    ranking = np.asarray(ranking)
    if ranking.shape[0] != len(truths):
        raise ValueError(
            f"ranking has {ranking.shape[0]} rows but {len(truths)} truth sets"
        )

    index_of = {cid: i for i, cid in enumerate(candidate_ids)}
    n_c = len(candidate_ids)

    result = RetrievalEvaluation(
        name=name,
        n_queries=0,
        n_skipped=0,
        n_links=0,
        k_values=k_values,
        ndcg_sum=dict.fromkeys(k_values, 0.0),
        link_hits=dict.fromkeys(k_values, 0),
        hit_at_k=dict.fromkeys(k_values, 0),
    )

    for row, truth in zip(ranking, truths):
        pool_truth = [index_of[t] for t in truth if t in index_of]
        if not pool_truth:
            result.n_skipped += 1
            continue

        relevant = np.zeros(n_c, dtype=bool)
        relevant[pool_truth] = True
        rel_ranks = np.flatnonzero(relevant[row]) # positions, ascending

        result.n_queries += 1
        result.n_links += len(pool_truth)
        best = int(rel_ranks[0])
        # Recovery: the top |truth| slots hold precisely the parent set.
        # rel_ranks holds distinct ascending positions of the relevant
        # candidates, so this is rel_ranks[-1] < len(pool_truth).
        result.exact_set_hits += int(rel_ranks[-1] < len(pool_truth))

        for k in k_values:
            result.hit_at_k[k] += int(best < k)
            result.link_hits[k] += int((rel_ranks < k).sum())
            # nDCG@k
            dcg = sum(1.0 / np.log2(r + 2) for r in rel_ranks if r < k)
            idcg = sum(1.0 / np.log2(i + 2) for i in range(min(k, len(rel_ranks))))
            result.ndcg_sum[k] += dcg / idcg if idcg > 0 else 0.0

        result.mrr_sum += 1.0 / (best + 1)
        result.ap_sum += _average_precision(rel_ranks, len(pool_truth))
        result.per_query_hit.append(best < k_values[0] if k_values else False)

    return result


def _average_precision(rel_ranks: np.ndarray, n_relevant: int) -> float:
    if n_relevant == 0:
        return 0.0
    hits = np.arange(1, len(rel_ranks) + 1, dtype=float)
    precisions = hits / (rel_ranks.astype(float) + 1.0)
    return float(precisions.sum() / n_relevant)


def link_level_recall(
    ranking: np.ndarray,
    candidate_ids: Sequence[str],
    truths: Sequence[set[str]],
    *,
    k: int,
) -> tuple[int, int]:
    """``(retrieved_links, total_links)`` -- per individual parent, not per query."""
    index_of = {cid: i for i, cid in enumerate(candidate_ids)}
    retrieved = total = 0
    for row, truth in zip(ranking, truths):
        pool_truth = [index_of[t] for t in truth if t in index_of]
        if not pool_truth:
            continue
        relevant = np.zeros(len(candidate_ids), dtype=bool)
        relevant[pool_truth] = True
        rel_ranks = np.flatnonzero(relevant[row])
        retrieved += int((rel_ranks < k).sum())
        total += len(pool_truth)
    return retrieved, total
