"""Grouped attribution: separating who from what kind of person.

Route 5's candidates are clinicians spread over professions and each
profession writes its own template. Two numbers that are easy to conflate:

profession_hit, recovered from the same score matrix by
max-aggregating clinicians that share a profession.

Reporting only the second would credit lexical style with signal that is really
template recognition. random_within_profession is the yardstick for
the residual: a hypothetical adversary who is handed the true professions and
then guesses inside them. Only the gap above that number is within-profession
discrimination.
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np

from leakpro.ehr_engine.metrics.baselines import uniform_baseline


def group_of(candidate_ids: Sequence[str], sep: str = "|", part: int = 0) -> dict[str, str]:
    """Map each candidate id to its part delimited segment."""
    return {c: str(c).split(sep)[part] for c in candidate_ids}


def grouped_attribution(
    scores: np.ndarray,
    candidate_ids: Sequence[str],
    truths: Sequence[set[str]],
    *,
    sep: str = "|",
    part: int = 0,
    group_truths: Sequence[set[str]] | None = None,
) -> dict:
    """Group (e.g. profession) and item (e.g. clinician) view of one ranking."""
    scores = np.asarray(scores, dtype=float)
    members = group_of(candidate_ids, sep=sep, part=part)
    groups = sorted(set(members.values()))
    gcol = {g: i for i, g in enumerate(groups)}

    eligible = [i for i, t in enumerate(truths) if t]
    if not eligible:
        return {"n_queries": 0}

    # group names are the truth currency; indices are only for ranking
    gtruth_names = [
        {members[t] for t in truths[i]} if group_truths is None
        else {g for g in group_truths[i] if g in gcol}
        for i in range(len(truths))
    ]
    gtruth = [{gcol[g] for g in gs} for gs in gtruth_names]

    # item level
    index_of = {c: j for j, c in enumerate(candidate_ids)}
    item_rank = np.argsort(-scores, axis=1, kind="stable")
    item_hit = np.array(
        [item_rank[i][0] in {index_of[t] for t in truths[i] if t in index_of}
         for i in range(len(truths))],
        dtype=float,
    )

    # group level: max over members of each group
    gmat = np.zeros((scores.shape[0], len(groups)))
    for j, c in enumerate(candidate_ids):
        gmat[:, gcol[members[c]]] = np.maximum(gmat[:, gcol[members[c]]], scores[:, j])
    g_rank = np.argsort(-gmat, axis=1, kind="stable")
    g_hit = np.array([g_rank[i][0] in gtruth[i] for i in range(len(truths))], dtype=float)

    # random-within-group: an oracle is told the true groups, then guesses
    rng_scores = []
    for i in eligible:
        allowed = [j for j, c in enumerate(candidate_ids) if gcol[members[c]] in gtruth[i]]
        if not allowed:
            rng_scores.append(0.0)
            continue
        rng_scores.append(
            sum(1 for j in allowed if candidate_ids[j] in truths[i]) / len(allowed)
        )

    uniform_group = uniform_baseline(len(groups), [gtruth[i] for i in range(len(truths))], (1,))
    uniform_item = uniform_baseline(len(candidate_ids), truths, (1,))
    group_deg = Counter()
    for i in eligible:
        for g in gtruth_names[i]:
            group_deg[g] += 1
    top_group = max(groups, key=lambda g: group_deg.get(g, 0))

    e = np.array(eligible)
    return {
        "n_queries": len(eligible),
        "n_groups": len(groups),
        "n_items": len(candidate_ids),
        "item_hit": float(item_hit[e].mean()),
        "group_hit": float(g_hit[e].mean()),
        "group_uniform": float(uniform_group.hit_at_k[1]),
        "group_degree": float(np.mean([top_group in gtruth_names[i] for i in eligible])),
        "item_uniform": float(uniform_item.hit_at_k[1]),
        "random_within_group": float(np.mean(rng_scores)),
        # item correct implies group correct, so P(group|item) is 1.0 by
        # construction, only the reverse direction carries information.
        "item_given_group": (
            float(item_hit[e][g_hit[e] == 1].mean()) if (g_hit[e] == 1).any() else 0.0
        ),
        "group_only_wrong": float((g_hit[e] == 0).mean()),
        "residual_over_random_within": float(item_hit[e].mean() - np.mean(rng_scores)),
        "truth_group_sizes": dict(Counter(len(gtruth[i]) for i in eligible)),
        "truth_item_sizes": dict(Counter(len(truths[i]) for i in eligible)),
    }
