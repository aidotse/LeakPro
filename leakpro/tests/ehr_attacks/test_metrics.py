"""Hand-computed checks for the metrics.

Every expected value here is derived independently of the implementation
otherwise the test would only prove the code agrees with itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from leakpro.ehr_engine.metrics.baselines import (
    degree_baseline,
    hit_counts_from_order,
    p_value,
    permutation_null,
    uniform_baseline,
    uniform_hit_at_k,
)
from leakpro.ehr_engine.metrics.controls import section_pair_control, wilson
from leakpro.ehr_engine.metrics.retrieval import (
    evaluate_ranking,
    link_level_recall,
    scores_to_ranking,
)
from leakpro.ehr_engine.features.lexical import TextSpace

CANDIDATES = ["c0", "c1", "c2", "c3"]
TRUTH = [{"c1", "c3"}]


def _scores_for(order: list[int]) -> np.ndarray:
    """Build one query row whose ranking is order."""
    row = np.zeros(len(CANDIDATES))
    for position, cand in enumerate(order):
        row[cand] = float(len(order) - position)
    return row[None, :]

# --------------------- retrieval ---------------------

def test_scores_to_ranking_and_ties_are_deterministic():
    scores = np.array([[0.5, 0.9, 0.9, 0.1]])
    ranking = scores_to_ranking(scores)
    # 0.9 tie between c1 and c2 -> ascending index wins
    assert ranking.tolist() == [[1, 2, 0, 3]]


def test_set_valued_retrieval_by_hand():
    ranking = scores_to_ranking(_scores_for([0, 1, 2, 3]))
    ev = evaluate_ranking(ranking, CANDIDATES, TRUTH, k_values=(1, 2, 4, 5))

    assert ev.n_queries == 1
    assert ev.n_links == 2
    assert ev.hit_at_k == {1: 0, 2: 1, 4: 1, 5: 1}

    # most relevant rank is 1 -> reciprocal rank 1/2
    assert ev.mrr == pytest.approx(0.5)

    # AP = ( (1/2) + (2/4) ) / 2
    assert ev.map == pytest.approx(0.5)

    # link recall counts individual parents, not queries
    assert ev.link_recall == {1: 0.0, 2: 0.5, 4: 1.0, 5: 1.0}

    # nDCG@4 = (1/log2(3) + 1/log2(5)) / (1/log2(2) + 1/log2(3))
    dcg = 1 / np.log2(3) + 1 / np.log2(5)
    idcg = 1 / np.log2(2) + 1 / np.log2(3)
    assert ev.mean_ndcg[4] == pytest.approx(dcg / idcg)
    assert ev.mean_ndcg[4] == pytest.approx(0.6509, abs=1e-4)


def test_query_without_truth_in_pool_is_skipped_not_failed():
    ranking = scores_to_ranking(_scores_for([0, 1, 2, 3]))
    ev = evaluate_ranking(ranking, CANDIDATES, [{"c9"}], k_values=(1,))
    assert ev.n_queries == 0
    assert ev.n_skipped == 1
    assert ev.hit_rates[1] == 0.0 # no divide-by-zero


def test_link_level_recall_matches_per_query_arithmetic():
    ranking = scores_to_ranking(_scores_for([0, 1, 2, 3]))
    retrieved, total = link_level_recall(ranking, CANDIDATES, TRUTH, k=2)
    assert (retrieved, total) == (1, 2)


def test_ranking_shape_mismatch_raises():
    with pytest.raises(ValueError):
        evaluate_ranking(np.zeros((2, 4)), CANDIDATES, TRUTH)


def test_precision_at_k_and_exact_parent_set_by_hand():
    """Two queries over the same truth: one exact, one scattered.

    Query 1 ranks c1, c3 first -> parents occupy slots 1 and 2.
    Query 2 ranks c0 first -> parents sit at ranks 2 and 4.

    precision@1  = (1 + 0) / (2 * 1) = 0.50
    precision@2  = (2 + 1) / (2 * 2) = 0.75
    precision@4  = (2 + 2) / (2 * 4) = 0.50
    precision@5  = (2 + 2) / (2 * 5) = 0.40
    exact sets   = 1 of 2
    """
    truth = [set(TRUTH[0]), set(TRUTH[0])]
    ranking = scores_to_ranking(
        np.vstack([_scores_for([1, 3, 0, 2]), _scores_for([0, 1, 2, 3])])
    )
    ev = evaluate_ranking(ranking, CANDIDATES, truth, k_values=(1, 2, 4, 5))

    assert ev.precision_at_k[1] == pytest.approx(0.50)
    assert ev.precision_at_k[2] == pytest.approx(0.75)
    assert ev.precision_at_k[4] == pytest.approx(0.50)
    assert ev.precision_at_k[5] == pytest.approx(0.40)

    assert ev.exact_set_hits == 1
    assert ev.exact_set_recovery == pytest.approx(0.5)

    as_dict = ev.to_dict()
    assert as_dict["precision_at_k"]["2"] == pytest.approx(0.75)
    assert as_dict["exact_parent_set_recovery"] == pytest.approx(0.5)
    assert as_dict["n_exact_parent_sets_recovered"] == 1


def test_exact_recovery_needs_the_whole_set_not_just_a_prefix():
    """First parent at rank 1 and second at rank 3: prefix of two is wrong."""
    ranking = scores_to_ranking(_scores_for([1, 0, 3, 2]))
    ev = evaluate_ranking(ranking, CANDIDATES, [set(TRUTH[0])], k_values=(1, 2))
    assert ev.exact_set_hits == 0
    assert ev.exact_set_recovery == 0.0
    assert ev.precision_at_k[1] == pytest.approx(1.0) # the one slot it did return
    assert ev.precision_at_k[2] == pytest.approx(0.5) # 1 of 2 slots correct

# ---------------------- baselines ----------------------

def test_uniform_baseline_exact_small_cases():
    # P(top-1 hits) = m/n
    assert uniform_hit_at_k(10, 3, 1) == pytest.approx(0.3)
    # 1 - C(7,2)/C(10,2) = 1 - 21/45
    assert uniform_hit_at_k(10, 3, 2) == pytest.approx(1 - 21 / 45)
    # asking for everything results in a hit
    assert uniform_hit_at_k(10, 3, 10) == 1.0
    # no relevant items -> never
    assert uniform_hit_at_k(10, 0, 1) == 0.0
    assert uniform_hit_at_k(450, 4, 1) == pytest.approx(4 / 450)


def test_degree_baseline_is_the_popularity_strategy():
    degrees = {"c0": 0.0, "c1": 0.0, "c2": 5.0, "c3": 5.0}
    report = degree_baseline(degrees, TRUTH, CANDIDATES, k_values=(1, 2))
    # ordering by degree puts c2,c3 first; truth is {c1,c3} -> first hit at rank 2
    assert report.hit_at_k == {1: 0.0, 2: 1.0}
    assert report.kind == "strategy"


def test_uniform_baseline_aggregates_over_queries():
    report = uniform_baseline(450, [{"a", "b", "c", "d"}, {"x"}], k_values=(1,))
    expected = (4 / 450 + 1 / 450) / 2
    assert report.hit_at_k[1] == pytest.approx(expected)


def test_hit_counts_from_order():
    order = np.array([2, 3, 0, 1])
    hits = hit_counts_from_order(order, TRUTH, CANDIDATES, k_values=(1, 2))
    assert hits == {1: 0, 2: 1}


def test_permutation_null_and_p_value():
    """Perfect scores should beat a shuffled answer key."""
    n = 6
    ids = [f"c{i}" for i in range(n)]
    scores = np.eye(n) * 10.0  # query i ranks ci first
    truths = [{f"c{i}"} for i in range(n)]

    null = permutation_null(scores, truths, ids, k=1, n_perm=500,
                             rng=np.random.default_rng(7))
    assert null.size == 500
    assert 0.0 < null.mean() < 0.5, f"null mean {null.mean()} looks wrong"
    assert p_value(1.0, null) < 0.05
    assert p_value(0.0, null) > 0.5


def test_permutation_null_no_eligible_queries():
    null = permutation_null(
        np.zeros((2, 4)), [{"zz"} for _ in range(2)], CANDIDATES, k=1, n_perm=10
    )
    assert np.all(null == 0)

# ---------------------- controls ----------------------

def test_wilson_interval_centred():
    rate, lo, hi = wilson(100, 50)
    assert rate == pytest.approx(0.5, abs=1e-6)
    assert 0.40 < lo < 0.50
    assert 0.50 < hi < 0.60
    assert lo < rate < hi


def test_wilson_interval_extreme():
    # LeakPro returns the Wilson centre, not the raw MLE: it is deliberately
    # shrunk toward 0.5, so 50/50 comes back as ~0.964 rather than 1.0.
    # Documented here so a future reader does not "fix" it to the MLE.
    rate, lo, hi = wilson(50, 50)
    assert 0.90 < rate < 1.0
    assert hi <= 1.0 and lo < rate # Wilson never collapses to a point
    assert (hi - lo) < 0.20

    # The interval still widens as the sample shrinks.
    _, lo_small, hi_small = wilson(5, 5)
    assert (hi_small - lo_small) > (hi - lo)


def _pairs(n: int = 12) -> list[dict]:
    out = []
    for i in range(n):
        marker = f"unikttoken{i}x"
        out.append(
            {
                "relation": "content_inspiration",
                "synthetic_text": f"kontaktorsak {marker} utredning av smärta",
                "source_text": f"kontaktorsak {marker} annan beskrivning av smärta",
                "same_heading_control_text": "kontaktorsak helt annan kontroll",
            }
        )
    return out


def test_same_heading_control_detects_separated_pairs():
    result = section_pair_control(_pairs(), TextSpace.char_ngrams(min_df=1))
    assert result.n_pairs == 12
    assert result.accuracy > 0.9, f"accuracy {result.accuracy} too low"
    assert result.mean_excess > 0.0
    assert result.n_win + result.n_tie == 12
    # Anonymeter framing: accuracy vs 0.5 naive
    assert result.residual == pytest.approx(result.accuracy - 0.5)


def test_same_heading_control_handles_empty_input():
    result = section_pair_control([], TextSpace.char_ngrams())
    assert result.n_pairs == 0
    assert result.accuracy == 0.0


def test_control_report_is_json_serialisable():
    import json

    result = section_pair_control(_pairs(4), TextSpace.char_ngrams(min_df=1))
    json.dumps(result.to_dict())
