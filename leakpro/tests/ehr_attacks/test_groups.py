"""Grouped attribution: profession vs clinician decomposition."""

from __future__ import annotations

import numpy as np

from leakpro.ehr_engine.metrics.groups import group_of, grouped_attribution

CANDS = ["nurse|a", "nurse|b", "nurse|c", "psych|x", "psych|y"]
TRUTHS = [{"nurse|b"}, {"psych|y", "nurse|c"}, {"nurse|a"}]
EMPTY = [{}, {"nurse|b"}, {"psych|x"}]


def test_group_of_splits():
    assert group_of(CANDS) == {
        "nurse|a": "nurse",
        "nurse|b": "nurse",
        "nurse|c": "nurse",
        "psych|x": "psych",
        "psych|y": "psych",
    }


def test_perfect_scores_hit_everything():
    scores = np.zeros((3, len(CANDS)))
    scores[0, CANDS.index("nurse|b")] = 1.0
    scores[1, CANDS.index("psych|y")] = 1.0
    scores[2, CANDS.index("nurse|a")] = 1.0
    out = grouped_attribution(scores, CANDS, TRUTHS)
    assert out["item_hit"] == 1.0
    assert out["group_hit"] == 1.0
    assert out["residual_over_random_within"] >= 0.0


def test_group_survives_when_item_is_wrong():
    # picks the right profession, wrong colleague
    scores = np.zeros((3, len(CANDS)))
    scores[0, CANDS.index("nurse|a")] = 1.0  # truth nurse|b -> group ok, item miss
    scores[1, CANDS.index("nurse|a")] = 1.0  # truth spans psych+nurse -> group ok
    scores[2, CANDS.index("nurse|c")] = 1.0  # truth nurse|a -> group ok, item miss
    out = grouped_attribution(scores, CANDS, TRUTHS)
    assert out["item_hit"] == 0.0
    assert out["group_hit"] == 1.0
    assert out["item_given_group"] == 0.0


def test_random_within_group_uses_oracle():
    # perfect ranking vs the oracle that knows groups and guesses
    scores = np.arange(15, dtype=float).reshape(3, 5)[:, ::-1]
    out = grouped_attribution(scores, CANDS, TRUTHS)
    assert 0.0 <= out["random_within_group"] <= 1.0
    # oracle must beat blind uniform whenever truths are narrower than the pool
    assert out["random_within_group"] >= out["item_uniform"]


def test_empty_truth_rows_are_skipped():
    scores = np.random.default_rng(0).random((3, len(CANDS)))
    out = grouped_attribution(scores, CANDS, EMPTY)
    assert out["n_queries"] == 2  # first row has no truth


def test_uniform_and_degree_baselines_present():
    scores = np.random.default_rng(1).random((3, len(CANDS)))
    out = grouped_attribution(scores, CANDS, TRUTHS)
    assert out["group_uniform"] > 0
    assert 0.0 <= out["group_degree"] <= 1.0
    assert out["n_groups"] == 2
    assert out["n_items"] == 5


def test_group_degree_is_measured_against_names_not_indices():
    # every truth lives in the "nurse" group, so the degree strategy must
    # score 1.0 -- a string/index mix-up shows up here as 0.0
    scores = np.random.default_rng(2).random((3, len(CANDS)))
    truths = [{"nurse|a"}, {"nurse|b"}, {"nurse|c"}]
    out = grouped_attribution(scores, CANDS, truths)
    assert out["group_degree"] == 1.0
    assert out["group_hit"] <= 1.0
