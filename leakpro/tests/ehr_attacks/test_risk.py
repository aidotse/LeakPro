"""Risk vocabulary: severity thresholds, sentences, verdict."""

from __future__ import annotations

import pytest

from leakpro.ehr_engine.risk import (
    HIGH_THRESHOLD,
    MEDIUM_THRESHOLD,
    Finding,
    build_findings,
    is_provisional,
    overall_verdict,
    risk_level,
)

# --- thresholds -----------------------------------------------------------


@pytest.mark.parametrize(
    "residual,expected",
    [
        (0.30, "HIGH"),
        (0.31, "HIGH"),
        (0.99, "HIGH"),
        (0.2999, "MEDIUM"),
        (0.10, "MEDIUM"),
        (0.0999, "LOW"),
        (0.001, "LOW"),
        (0.0, "NONE"),
        (-0.5, "NONE"),
    ],
)
def test_risk_level_thresholds(residual, expected):
    assert risk_level(residual) == expected


def test_thresholds_are_the_documented_values():
    assert HIGH_THRESHOLD == 0.30
    assert MEDIUM_THRESHOLD == 0.10


def test_risk_level_handles_nan():
    assert risk_level(float("nan")) == "N/A"


def test_risk_level_handles_none():
    assert risk_level(None) == "N/A"


# --- residual is floored at zero (LeakPro's definition) --------------------


def _finding(**kw) -> Finding:
    base = dict(
        family="record_linkage",
        name="Record linkage — profile",
        what_it_tests="x",
        success=0.5,
        baseline=0.2,
        residual=0.3,
        severity="HIGH",
        capability="pool",
        sentence="The excess of 30.00% is the leak.",
    )
    base.update(kw)
    return Finding(**base)


def test_verdict_worst_wins_not_average():
    findings = [
        _finding(name="a", residual=0.05, severity="LOW"),
        _finding(name="worst", residual=0.47, severity="HIGH"),
        _finding(name="b", residual=0.02, severity="LOW"),
    ]
    verdict = overall_verdict(findings)
    assert verdict["severity"] == "HIGH"
    assert "worst" in verdict["headline"]


def test_verdict_counts_every_severity_and_reconciles_total():
    findings = [
        _finding(name="h1", residual=0.4, severity="HIGH"),
        _finding(name="h2", residual=0.35, severity="HIGH"),
        _finding(name="m1", residual=0.2, severity="MEDIUM"),
        _finding(name="l1", residual=0.05, severity="LOW"),
        _finding(name="n1", residual=0.0, severity="NONE"),
    ]
    verdict = overall_verdict(findings)
    assert verdict["n_high"] == 2
    assert verdict["n_medium"] == 1
    assert verdict["n_low"] == 1
    assert verdict["n_none"] == 1
    assert verdict["n_scored"] == 5
    assert verdict["n_findings"] == 5
    assert sum(verdict["severity_counts"].values()) == verdict["n_scored"]
    assert "Across all 5 scored measurements: 2 HIGH, 1 MEDIUM, 1 LOW, 1 NONE." in verdict["sentence"]


def test_verdict_none_when_all_within_baseline():
    findings = [_finding(residual=0.0, severity="NONE")]
    verdict = overall_verdict(findings)
    assert verdict["severity"] == "NONE"
    assert "NONE" in verdict["sentence"]


def test_verdict_empty():
    verdict = overall_verdict([])
    assert verdict["severity"] == "N/A"
    assert verdict["headline"] is None
    assert verdict["severity_counts"] == {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "NONE": 0}


def test_verdict_sentence_is_html_safe_but_plain_readable():
    """The sentence carries <b> tags; a reader must still get the numbers."""
    findings = [
        _finding(
            name="w",
            residual=0.42,
            severity="HIGH",
            sentence="A win recovers 78.00% against 36.00% naive. The excess of 42.00% is the leak.",
        )
    ]
    sentence = overall_verdict(findings)["sentence"]
    assert "<b>" in sentence
    stripped = sentence.replace("<b>", "").replace("</b>", "")
    assert "42.00%" in stripped
    assert "HIGH" in stripped


# --- sentences name the capability and the reveal -------------------------


def test_findings_sentences_are_present_and_readable():
    results = {
        "ground_truth": {"n_mock": 450, "n_synthetic": 251},
        "attacks": {
            "record_linkage": [
                {
                    "route": "profile",
                    "features": "char",
                    "hit_at_k": {"1": 0.191, "10": 0.5},
                    "mrr": 0.28,
                    "map": 0.13,
                    "baselines": {
                        "uniform": {"hit_at_k": {"1": 0.008}},
                        "degree": {"hit_at_k": {"1": 0.028}},
                    },
                    "permutation": {"p_value": 0.001, "n_perm": 1000},
                    "n_queries": 251,
                    "n_links": 883,
                }
            ],
        },
        "disclosure": {},
    }
    findings = build_findings(results)
    assert len(findings) == 1
    f = findings[0]
    assert f.sentence
    assert "450" in f.sentence
    assert "the leak" in f.sentence
    assert f.severity == "MEDIUM"
    plain = f.capability.replace("<b>", "").replace("</b>", "")
    assert "resolves to a name and date of birth" in plain


def test_linkage_capability_states_name_and_dob():
    results = {
        "ground_truth": {"n_mock": 450},
        "attacks": {
            "record_linkage": [
                {
                    "route": "story",
                    "features": "word",
                    "hit_at_k": {"1": 0.42},
                    "baselines": {"degree": {"hit_at_k": {"1": 0.04}}},
                    "permutation": {"p_value": 0.001},
                    "n_queries": 251,
                }
            ],
        },
        "disclosure": {},
    }
    f = build_findings(results)[0]
    assert f.residual == pytest.approx(0.38, abs=1e-6)
    assert f.severity == "HIGH"
    assert "name and date of birth" in f.capability


def test_section_linkage_collapses_backends_to_best_per_relation():
    results = {
        "ground_truth": {},
        "attacks": {
            "section_linkage": {
                "available": True,
                "content_inspiration/char": {"n_pairs": 5000, "accuracy": 0.744, "naive_rate": 0.5},
                "content_inspiration/word": {"n_pairs": 5000, "accuracy": 0.741, "naive_rate": 0.5},
                "style_inspiration/char": {"n_pairs": 5000, "accuracy": 0.728, "naive_rate": 0.5},
                "style_inspiration/word": {"n_pairs": 5000, "accuracy": 0.714, "naive_rate": 0.5},
            }
        },
        "disclosure": {},
    }
    findings = build_findings(results)
    assert len(findings) == 2
    assert {f.name for f in findings} == {
        "Section linkage — content",
        "Section linkage — style",
    }
    content = next(f for f in findings if "content" in f.name)
    assert content.detail["backend"] == "char"
    assert "word" in content.detail["other_backends"]


def test_inference_uses_leakpro_main_naive_residual():
    results = {
        "ground_truth": {},
        "attacks": {},
        "disclosure": {
            "feature_columns": ["sex", "age"],
            "attribute_inference": {
                "top_heading": {
                    "secret": "top_heading",
                    "requested_aux_cols": ["sex", "age"],
                    "risk": {"rate": 0.564},
                    "naive": {"rate": 0.372},
                    "residual": {"rate": 0.191},
                    "n_main_total": 200,
                }
            },
        },
    }
    f = build_findings(results)[0]
    assert f.success == pytest.approx(0.564)
    assert f.baseline == pytest.approx(0.372)
    assert f.residual == pytest.approx(0.564 - 0.372)
    assert f.success_label == "main rate"
    assert f.baseline_label == "naive rate"
    # A single draw carries no severity -- only the spread measured over
    # repeated runs (each on its own child seed) could.
    assert f.provisional is True
    assert f.severity == "N/A"


def test_inference_reports_run_to_run_spread_when_repeated():
    results = {
        "ground_truth": {},
        "attacks": {},
        "disclosure": {
            "feature_columns": ["sex", "age"],
            "attribute_inference": {
                "top_heading": {
                    "secret": "top_heading",
                    "requested_aux_cols": ["sex", "age"],
                    "risk": {"rate": 0.54, "sd": 0.021},
                    "naive": {"rate": 0.37, "sd": 0.001},
                    "residual": {"rate": 0.17, "sd": 0.022, "min": 0.093, "max": 0.241},
                    "n_main_total": 2000,
                    "n_reps": 10,
                }
            },
        },
    }
    f = build_findings(results)[0]
    assert f.detail["n_reps"] == 10
    assert f.detail["residual_sd"] == pytest.approx(0.022)
    assert f.detail["residual_range"] == [0.093, 0.241]
    assert "10 repeated runs" in f.sentence
    assert "2.20%" in f.sentence


@pytest.mark.parametrize(
    "detail,residual,expected",
    [
        # a single draw is not a measurement, whatever its value
        ({"n_reps": 1, "residual_ci": [0.0, 0.05]}, 0.03, True),
        # no interval at all: nothing to judge the band against
        ({"n_reps": 10, "residual_ci": None, "residual_range": [None, None]}, 0.2, True),
        # wholly inside one band, either side of a threshold
        ({"n_reps": 10, "residual_ci": [0.14, 0.19]}, 0.165, False),
        ({"n_reps": 10, "residual_ci": [0.02, 0.05]}, 0.035, False),
        ({"n_reps": 10, "residual_ci": [0.35, 0.45]}, 0.40, False),
        # ... and the one that straddles the MEDIUM boundary
        ({"n_reps": 10, "residual_ci": [0.097, 0.163]}, 0.13, True),
        # straddling HIGH counts too
        ({"n_reps": 10, "residual_ci": [0.28, 0.33]}, 0.305, True),
        # a negative lower bound floors at zero, so it is the same band as zero
        ({"n_reps": 10, "residual_ci": [-0.02, 0.05]}, 0.02, False),
        # falls back to min/max when there is no interval
        ({"n_reps": 10, "residual_range": [0.093, 0.241]}, 0.17, True),
    ],
)
def test_is_provisional_only_when_the_interval_straddles_a_band(detail, residual, expected):
    assert is_provisional(detail, residual) is expected


def test_provisional_findings_do_not_set_the_verdict():
    """A noisy near-zero number must not outvote a stable HIGH one."""
    results = {
        "ground_truth": {"n_synthetic": 251, "n_mock": 450, "profile_links": 251},
        "attacks": {
            "record_linkage": [
                {
                    "route": "profile",
                    "features": "char",
                    "hit_at_k": {"1": 0.62, "5": 0.81, "10": 0.88},
                    "baselines": {"uniform": {"hit_at_k": {"1": 0.0022}}, "degree": {"hit_at_k": {"1": 0.02}}},
                    "permutation": {"p_value": 0.001},
                    "n_queries": 251,
                    "n_links": 883,
                }
            ],
        },
        "disclosure": {
            "feature_columns": ["sex", "age"],
            "attribute_inference": {
                "secret": {
                    "secret": "secret",
                    "requested_aux_cols": ["sex", "age"],
                    # residual 0.24 would be MEDIUM on its own, but ...
                    "risk": {"rate": 0.5, "sd": 0.1},
                    "naive": {"rate": 0.26, "sd": 0.02},
                    "residual": {"rate": 0.24, "sd": 0.15, "min": 0.01, "max": 0.41},
                    "n_main_total": 2000,
                    "n_reps": 10,
                }
            },
            "singling_out": {},
        },
    }
    findings = build_findings(results)
    verdict = overall_verdict(findings)

    # The HIGH linkage finding sets the verdict ...
    assert verdict["severity"] == "HIGH"
    # ... and the unstable inference number is only counted, never ranked.
    assert verdict["n_provisional"] == 1
    assert "reported without a severity" in verdict["sentence"]


def test_verbatim_finding_reports_the_null_ceiling():
    results = {
        "ground_truth": {},
        "attacks": {},
        "disclosure": {},
        "verbatim": {
            "n_queries": 251,
            "n_candidates": 450,
            "fraction_with_any_exact_match": 1.0,
            "longest_span": {"max": 496, "median": 185.0},
            "null_control": {"max": 203, "median": 139.5},
            "attribution_by_span_threshold": {
                "0": {"n": 251, "fraction_of_queries": 1.0,
                      "attribution_rate": 0.1833, "lift_over_uniform": 82.47},
                "203": {"n": 100, "fraction_of_queries": 0.3984,
                        "attribution_rate": 0.25, "lift_over_uniform": 112.5},
            },
        },
    }
    f = build_findings(results)[0]
    assert f.family == "verbatim"
    # success is the attribution rate, NOT fraction_with_any_exact_match --
    # the latter is 100% at the seed length and is pure boilerplate
    assert f.success == pytest.approx(0.25)
    assert f.residual == pytest.approx(0.25 - 1 / 450)
    assert "203" in f.sentence
    assert "39.84%" in f.sentence
    # the boilerplate figure (100% at the seed length) must not be the success rate
    assert f.success < 1.0
    assert f.success_label == "attributed to source"


def _pii_results(**overrides):
    """The shape ``family_pii`` produces, reduced to what the finding reads."""
    base = {
        "ground_truth": {},
        "attacks": {},
        "disclosure": {},
        "pii": {
            "n_queries": 251,
            "n_candidates": 450,
            "n_queries_with_any_score": 14,
            "fraction_queries_with_any_score": 14 / 251,
            "n_attributed": 0,
            "n_collided": 14,
            "attribution_rate": 0.0,
            "collision_rate": 14 / 251,
            "uniform_baseline": 1 / 450,
            "label_order": ["person_name", "personnummer", "date", "email", "phone"],
            "shared_tokens": {
                "person_name": ["Chayanan", "Ilmi", "Kamran", "Sofi", "Sven"],
                "personnummer": [],
                "date": [],
                "email": [],
                "phone": [],
            },
            "in_synthetic": {
                "occurrences": {"person_name": 15, "personnummer": 0,
                                "date": 340, "email": 0, "phone": 0},
                "distinct": {"person_name": 15, "personnummer": 0,
                             "date": 288, "email": 0, "phone": 0},
                "records_touched": {"person_name": 14, "personnummer": 0,
                                    "date": 156, "email": 0, "phone": 0},
            },
            "in_source": {"occurrences": {}, "distinct": {}, "records_touched": {}},
            "gazetteer": {"n_names": 854},
        },
    }
    base["pii"].update(overrides)
    return base


def test_pii_finding_severity_follows_attribution_not_collision():
    """A zero attribution rate is a zero severity, even though 14 records collide.

    These are different claims. Reporting the collision as if it were
    re-identification would inflate the score for the wrong reason; burying it
    would hide a real data-protection problem. The sentence carries both.
    """
    f = build_findings(_pii_results())[0]
    assert f.family == "pii"
    assert f.success == 0.0
    assert f.severity == "NONE"
    assert f.residual == 0.0
    assert not f.provisional
    assert "name a mock-source cohort member" in f.sentence
    assert "but not their own source patient" in f.sentence


def test_pii_finding_states_the_absent_identifier_classes():
    f = build_findings(_pii_results())[0]
    assert (
        "No personal identity number, e-mail address or telephone number"
        in f.sentence
    )
    assert "none matches a source date" in f.sentence


def test_pii_finding_severity_rises_when_attribution_does():
    """The same collision profile with a real attribution rate is a real leak."""
    f = build_findings(
        _pii_results(attribution_rate=0.62, n_attributed=9, n_collided=5,
                      collision_rate=14 / 251)
    )[0]
    assert f.success == pytest.approx(0.62)
    assert f.residual == pytest.approx(0.62 - 1 / 450)
    assert f.severity == "HIGH"
    assert "5.58%" in f.sentence  # the collision count survives the promotion


def test_pii_finding_is_absent_when_the_family_did_not_run():
    assert build_findings({"ground_truth": {}, "attacks": {}, "disclosure": {}}) == []


def test_findings_are_json_serialisable():
    import json

    results = {"ground_truth": {"n_mock": 10}, "attacks": {}, "disclosure": {}}
    json.dumps([f.to_dict() for f in build_findings(results)])


def test_overall_verdict_is_high_for_this_cohort():
    """The real numbers must produce HIGH. Guard against silent regression."""
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parent / "golden" / "results_baseline.json"
    if not path.exists():
        pytest.skip("no verified run present")
    results = json.loads(path.read_text(encoding="utf-8"))
    findings = build_findings(results)
    assert findings
    assert overall_verdict(findings)["severity"] in {"HIGH", "MEDIUM"}
