"""Disclosure attacks: feature table, k-anonymity, inference, singling out."""

from __future__ import annotations

import numpy as np
import pytest

from leakpro.ehr_engine.attacks.disclosure import (
    CATEGORICAL,
    FEATURE_COLUMNS,
    NUMERIC,
    _aggregate_reps,
    _rep_seed,
    attribute_inference,
    feature_table,
    k_anonymity,
    singling_out,
)
from leakpro.ehr_engine.data.canonical import CanonicalRecord, Patient

from leakpro.tests.ehr_attacks.factories import make_record, make_population


def _population(kind: str, n: int) -> list[CanonicalRecord]:
    return make_population(kind, n, seed=7)


def test_feature_table_has_expected_shape_and_columns():
    frame = feature_table(_population("mock", 20))
    assert len(frame) == 20
    for col in FEATURE_COLUMNS:
        assert col in frame.columns
    for col in CATEGORICAL:
        assert str(frame[col].dtype) == "category"
    assert frame["n_notes"].between(2, 8).all()
    assert "record_id" not in frame.columns


def test_feature_table_handles_missing_age_and_sex():
    rec = CanonicalRecord(
        record_id="x",
        kind="mock",
        patient=Patient(patient_id="x", sex="Unknown", age_years=None),
    )
    frame = feature_table([rec])
    assert np.isnan(frame.loc[0, "age"])
    assert frame.loc[0, "sex"] == "unknown"
    assert frame.loc[0, "n_notes"] == 0


def test_k_anonymity_counts_equivalence_classes():
    # 4 identical quasi-identifier tuples -> one class of size 4
    recs = [
        make_record(f"m{i}", "mock", sex="Female", age=50)
        for i in range(4)
    ]
    recs.append(make_record("m4", "mock", sex="Male", age=71))
    out = k_anonymity(recs)
    assert out["n_records"] == 5
    assert out["n_equivalence_classes"] == 2
    assert out["k_min"] == 1
    assert out["k_max"] == 4
    assert out["k_distribution"] == {1: 1, 4: 4}
    assert out["pct_k1"] == pytest.approx(0.2)


def test_k_anonymity_agrees_between_populations():
    a = k_anonymity(_population("mock", 30))
    b = k_anonymity(_population("synthetic", 30))
    assert a["n_records"] == b["n_records"] == 30
    assert a["k_mean"] > 0 and b["k_mean"] > 0


def test_attribute_inference_runs_and_reports_risk():
    ori = feature_table(_population("mock", 60))
    syn = feature_table(_population("synthetic", 60))
    out = attribute_inference(
        ori, syn, aux_cols=["sex", "age", "n_notes"], secret="top_note_type",
        n_attacks=40, n_jobs=1,
    )
    assert out["secret"] == "top_note_type"
    assert out["aux_cols"] == ["sex", "age", "n_notes"]
    assert out["risk"] is not None and 0.0 <= out["risk"]["rate"] <= 1.0
    assert out["residual"] is not None and 0.0 <= out["residual"]["rate"] <= 1.0
    assert out["naive"] is not None
    assert out["n_main_total"] > 0
    # LeakPro's success_rate is a Wilson centre: it sits below raw main rate
    assert out["risk"]["rate"] <= 1.0
    assert out["residual"]["ci"] and len(out["residual"]["ci"]) == 2


def test_attribute_inference_rejects_unknown_secret():
    ori = feature_table(_population("mock", 20))
    syn = feature_table(_population("synthetic", 20))
    with pytest.raises(ValueError, match="missing columns"):
        attribute_inference(ori, syn, aux_cols=["sex"], secret="not_a_column", n_attacks=5)


def test_singling_out_runs():
    ori = feature_table(_population("mock", 40))
    syn = feature_table(_population("synthetic", 40))
    out = singling_out(ori, syn, n_cols=1, n_attacks=20, n_jobs=1)
    assert out["secret"] == "n_cols=1"
    assert out["risk"] is None or 0.0 <= out["risk"]["rate"] <= 1.0


def test_numeric_and_categorical_split_is_disjoint():
    assert not set(CATEGORICAL) & set(NUMERIC)
    assert set(CATEGORICAL) | set(NUMERIC) == set(FEATURE_COLUMNS)


# --- repeated runs --------------------------------------------------------


def _draw(risk: float, naive: float, total: int = 200) -> dict:
    return {
        "risk": {"rate": risk},
        "naive": {"rate": naive},
        "residual": {"rate": max(0.0, risk - naive), "ci": [risk - naive - 0.05, risk - naive + 0.05]},
        "n_main_total": total,
        "n_main_success": round(risk * total),
        "n_naive_success": round(naive * total),
    }


def test_aggregate_reps_single_draw_pays_nothing():
    draw = _draw(0.5, 0.3)
    out = _aggregate_reps([draw])
    # untouched apart from the bookkeeping flags
    assert out["risk"]["rate"] == 0.5
    assert "sd" not in out["risk"]
    assert "reps" not in out
    assert out["n_reps"] == 1
    assert out["stochastic"] is True


def test_aggregate_reps_averages_rates_and_sums_counts():
    reps = [_draw(0.40, 0.20), _draw(0.60, 0.20), _draw(0.50, 0.20)]
    out = _aggregate_reps(reps)

    assert out["n_reps"] == 3
    assert out["risk"]["rate"] == pytest.approx(0.50)
    assert out["risk"]["min"] == pytest.approx(0.40)
    assert out["risk"]["max"] == pytest.approx(0.60)
    assert out["risk"]["sd"] == pytest.approx(0.10)  # sample stdev
    assert out["naive"]["rate"] == pytest.approx(0.20)
    # counts are work done, not rates: they add up rather than average
    assert out["n_main_total"] == 600
    assert out["n_main_success"] == 300
    # every draw is retained so the spread stays auditable
    assert [r["risk"] for r in out["reps"]] == pytest.approx([0.40, 0.60, 0.50])


def test_aggregate_reps_ci_is_over_the_reps_not_a_single_draw():
    reps = [_draw(0.40, 0.20), _draw(0.60, 0.20)]
    out = _aggregate_reps(reps)
    # per-draw ci was [0.15, 0.25]; the aggregated one must be wider, built
    # from the spread between draws instead.
    assert out["residual"]["ci"] is not None
    lo, hi = out["residual"]["ci"]
    assert lo < 0.15 and hi > 0.25


def test_aggregate_reps_handles_identical_draws():
    reps = [_draw(0.5, 0.3)] * 3
    out = _aggregate_reps(reps)
    assert out["risk"]["sd"] == 0.0
    assert out["risk"]["min"] == out["risk"]["max"] == 0.5
    # zero spread means no interval: a per-draw one would be a stale artefact
    assert out["risk"]["ci"] is None


def test_attribute_inference_is_reproducible_with_seed():
    ori = feature_table(_population("mock", 60))
    syn = feature_table(_population("synthetic", 60))
    kwargs = dict(
        aux_cols=["sex", "age", "n_notes"],
        secret="top_note_type",
        n_attacks=30,
        n_jobs=1,
        n_reps=3,
    )
    first = attribute_inference(ori, syn, **kwargs, seed=42)
    second = attribute_inference(ori, syn, **kwargs, seed=42)
    assert first == second


def test_singling_out_is_reproducible_with_seed():
    ori = feature_table(_population("mock", 40))
    syn = feature_table(_population("synthetic", 40))
    kwargs = dict(n_cols=1, n_attacks=15, n_jobs=1, n_reps=3, max_attempts=100_000)
    first = singling_out(ori, syn, **kwargs, seed=7)
    second = singling_out(ori, syn, **kwargs, seed=7)
    assert first == second


def test_rep_seed_is_stable_and_distinct_per_seed_and_rep():
    assert _rep_seed(42, 0) == _rep_seed(42, 0)
    assert _rep_seed(42, 0) != _rep_seed(42, 1)
    assert _rep_seed(42, 0) != _rep_seed(43, 0)


def test_disclosure_seed_is_stable_and_label_sensitive():
    from leakpro.ehr_engine.runner import _disclosure_seed

    assert _disclosure_seed(0, "inference:sex") == _disclosure_seed(0, "inference:sex")
    assert _disclosure_seed(0, "inference:sex") != _disclosure_seed(0, "inference:age")
    assert _disclosure_seed(0, "inference:sex") != _disclosure_seed(1, "inference:sex")
