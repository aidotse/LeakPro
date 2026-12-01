"""Config loading, report rendering, CLI."""

from __future__ import annotations

import json

import pytest

from leakpro.ehr_engine.cli import main
from leakpro.ehr_engine.report import render, summary_for, write_reports
from leakpro.ehr_engine.risk import build_findings
from leakpro.ehr_engine.runner import DEFAULT_CONFIG, load_config


def test_default_config_is_complete():
    cfg = load_config()
    assert cfg == DEFAULT_CONFIG
    assert cfg["threat_model"] == "tm2"
    assert "embed" in cfg["linkage_backends"]
    assert cfg["verbatim_enabled"] is True
    assert cfg["pii_enabled"] is True


def test_config_merges_yaml(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("threat_model: tm1\npermutations: 50\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg["threat_model"] == "tm1"
    assert cfg["permutations"] == 50
    assert cfg["seed"] == 0  # untouched keys survive


def test_unknown_config_key_rejected(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("not_a_real_key: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown config keys"):
        load_config(path)


def _tiny_results() -> dict:
    return {
        "meta": {
            "data_dir": "/tmp/x",
            "threat_model": "tm2",
            "python": "3.10.9",
            "platform": "test",
            "elapsed_seconds": 1,
            "config": DEFAULT_CONFIG,
        },
        "census": {
            "mock": {"records": 450, "notes": 10593, "sections": 70868, "chars": 1},
            "synthetic": {"records": 251, "notes": 4319, "sections": 24413, "chars": 1},
        },
        "ground_truth": {"n_synthetic": 251, "unresolved": {"x": 0}},
        "attacks": {
            "record_linkage": [
                {
                    "attack": "profile",
                    "route": "profile",
                    "features": "structural",
                    "hit_at_k": {"1": 0.19, "5": 0.39, "10": 0.53},
                    "mrr": 0.29,
                    "map": 0.13,
                    "baselines": {
                        "uniform": {"hit_at_k": {"1": 0.0078}},
                        "degree": {"hit_at_k": {"1": 0.0279}},
                    },
                    "permutation": {"p_value": 0.001},
                    "n_links": 883,
                    "n_queries": 251,
                },
                {
                    "attack": "story",
                    "route": "story",
                    "features": "word",
                    "hit_at_k": {"1": 0.42, "5": 0.75, "10": 0.84},
                    "mrr": 0.57,
                    "map": 0.20,
                    "baselines": {
                        "uniform": {"hit_at_k": {"1": 0.0155}},
                        "degree": {"hit_at_k": {"1": 0.0398}},
                    },
                    "permutation": {"p_value": 0.001},
                    "n_links": 1749,
                    "n_queries": 251,
                },
            ],
            "section_linkage": {
                "available": True,
                "content_inspiration/char": {
                    "n_pairs": 4000,
                    "accuracy": 0.75,
                    "accuracy_ci": [0.736, 0.763],
                    "naive_rate": 0.5,
                    "residual": 0.25,
                    "mean_true_similarity": 0.27,
                    "mean_control_similarity": 0.15,
                    "mean_excess": 0.12,
                },
            },
            "clinician_attribution": {
                "word": {
                    "hit_at_k": {"1": 0.78, "3": 0.93, "5": 0.97},
                    "baselines": {
                        "uniform": {"hit_at_k": {"1": 0.109}},
                        "degree": {"hit_at_k": {"1": 0.309}},
                    },
                    "decomposition": {
                        "group_hit": 0.819,
                        "group_uniform": 0.151,
                        "group_degree": 0.389,
                        "random_within_group": 0.714,
                        "residual_over_random_within": 0.069,
                        "truth_item_sizes": {2: 2583, 3: 1298},
                    },
                    "permutation": {"p_value": 0.001},
                    "n_links": 10750,
                    "n_queries": 4305,
                }
            },
        },
        "disclosure": {
            "quasi_identifiers": ["sex", "age"],
            "k_anonymity": {
                "mock": {
                    "n_records": 450, "n_equivalence_classes": 345,
                    "k_min": 1, "k_max": 6, "k_mean": 1.8,
                    "pct_k1": 0.624, "pct_k_le_5": 0.987,
                },
                "synthetic": {
                    "n_records": 251, "n_equivalence_classes": 217,
                    "k_min": 1, "k_max": 4, "k_mean": 1.4,
                    "pct_k1": 0.765, "pct_k_le_5": 1.0,
                },
            },
            "attribute_inference": {
                "top_heading": {
                    "secret": "top_heading",
                    "aux_cols": ["sex"],
                    "risk": {"rate": 0.574, "ci": [0.506, 0.641], "sd": 0.068},
                    "naive": {"rate": 0.343, "sd": 0.002},
                    "residual": {"rate": 0.231, "sd": 0.069, "min": 0.12, "max": 0.34,
                                 "ci": [0.189, 0.273]},
                    "n_main_total": 2000,
                    "n_reps": 10,
                    "n_main_success": 1148,
                    "n_naive_success": 686,
                },
                "broken": {"error": "ValueError: nope"},
            },
            "singling_out": {
                # stable: the interval sits wholly below the MEDIUM threshold
                "n_cols_1": {
                    "risk": {"rate": 0.091, "ci": [0.02, 0.16], "sd": 0.028,
                             "min": 0.037, "max": 0.093},
                    "naive": {"rate": 0.054, "sd": 0.001},
                    "residual": {"rate": 0.037, "sd": 0.028, "min": 0.0, "max": 0.07,
                                 "ci": [0.02, 0.05]},
                    "n_main_total": 500,
                    "n_reps": 10,
                    "n_main_success": 45,
                },
                # unstable: the interval straddles the MEDIUM threshold
                "n_cols_2": {
                    "risk": {"rate": 0.21, "sd": 0.054},
                    "naive": {"rate": 0.08, "sd": 0.004},
                    "residual": {"rate": 0.13, "sd": 0.054, "min": 0.093, "max": 0.241,
                                 "ci": [0.097, 0.163]},
                    "n_main_total": 500,
                    "n_reps": 10,
                    "n_main_success": 105,
                },
            },
            "feature_columns": ["sex"],
        },
    }


def test_render_contains_every_section():
    html = render(_tiny_results())
    assert html.startswith("<!doctype html>")
    # headline first: verdict, then summary, then the glossary
    assert 'class="verdict' in html
    assert "Overall verdict" in html
    assert "Summary of findings" in html
    assert "How to read this report" in html
    assert "What each attack assumes of an adversary" in html
    assert "What each finding means" in html
    assert "Technical detail" in html
    # technical tables
    assert "Route 1" in html and "Route 2" in html
    assert "Section-level linkage" in html
    assert "Clinician attribution" in html
    assert "Attribute inference" in html
    assert "Singling out" in html
    assert "k-anonymity" in html
    assert "19.0%" in html           # profile hit@1
    assert "78.0%" in html           # clinician hit@1
    assert "+6.9pp" in html          # route-5 style residual
    assert "content_inspiration/char" in html
    assert "75.0%" in html           # section accuracy rendered, not left blank
    # error rows render instead of crashing
    assert "ValueError: nope" in html


def test_render_states_the_reveal_and_capability():
    html = render(_tiny_results())
    # the false blanket threat-model claim must be gone
    assert "basis of the numbers below" not in html
    # and the real capability must be stated in its place
    assert "resolves to a name and date of" in html


def test_render_has_severity_badges_and_verdict_banner():
    html = render(_tiny_results())
    assert 'class="badge HIGH"' in html or 'class="badge MEDIUM"' in html
    assert 'class="verdict' in html


def test_stochastic_findings_earn_a_severity_when_the_interval_stays_put():
    """Repeating the run turns a single draw into a measurement -- and a
    measurement that stays inside one band gets a severity like any other."""
    results = _tiny_results()
    findings = {f.name: f for f in build_findings(results)}

    heading = findings["Attribute inference — top_heading"]
    assert heading.provisional is False
    assert heading.severity == "MEDIUM"      # 23.1%, CI [18.9, 27.3] all MEDIUM

    one_col = findings["Singling out — 1 column"]
    assert one_col.provisional is False
    assert one_col.severity == "LOW"         # 3.7%, CI [2.0, 5.0] all below MEDIUM


def test_stochastic_finding_whose_interval_straddles_a_band_gets_no_severity():
    """...and one that does not stays out of the verdict, reporting its spread."""
    results = _tiny_results()
    html = render(results)
    findings = {f.name: f for f in build_findings(results)}

    two_col = findings["Singling out — 2 columns"]
    assert two_col.provisional is True
    assert two_col.severity == "N/A"
    assert two_col.detail["residual_sd"] == pytest.approx(0.054)
    assert two_col.detail["residual_range"] == [0.093, 0.241]

    # rendered in its own block, with the spread where the badge would be
    assert "Reported without a severity" in html
    assert 'class="badge PROVISIONAL"' in html
    assert "±5.4% over 10" in html
    assert "crosses a band boundary" in html
    # ... and NOT in the severity-badged table above it
    scored = html.split("Reported without a severity")[0]
    assert "Singling out — 2 columns" not in scored
    # ... while its stable sibling still is
    assert "Singling out — 1 column" in scored


def test_summary_console_prints_spread_not_severity_for_provisional():
    from leakpro.ehr_engine.report import format_console

    results = _tiny_results()
    findings = build_findings(results)
    provisional = [f for f in findings if f.provisional]
    assert {f.name for f in provisional} == {"Singling out — 2 columns"}

    console = format_console(results)
    assert "OVERALL VERDICT: HIGH" in console     # story linkage sets the verdict
    assert "±  5.4%*10" in console                # the provisional spread
    assert "reported without a severity" in console.lower()
    # the stable sibling keeps a severity in the same table
    assert "LOW" in console


def test_render_glossary_defines_the_vocabulary():
    html = render(_tiny_results())
    for term in ("Leak (residual)", "Success rate", "Baseline (naive rate)",
                 "Risk badge", "hit@1 / hit@10", "mrr / map / ndcg", "p-value"):
        assert term in html, term


def test_render_ranking_scalars_are_ratios_not_percentages():
    """mrr and map are 0-1 ratios. Rendering them as % was a real bug."""
    html = render(_tiny_results())
    # tiny fixture: profile mrr 0.29, map 0.13; clinician mrr 0.57
    assert "<td class=\"num\">0.290</td>" in html
    assert "<td class=\"num\">0.130</td>" in html
    assert "<td class=\"num\">0.570</td>" in html
    assert "29.0%" not in html


def test_render_does_not_leak_python_reprs():
    html = render(_tiny_results())
    assert "{'unresolved'" not in html
    assert "{'x': 0}" not in html


def test_render_notes_the_p_value_floor():
    html = render(_tiny_results())
    assert "floored at" in html


def test_render_shows_verbatim_section_when_present():
    results = _tiny_results()
    results["verbatim"] = {
        "n_queries": 251,
        "n_candidates": 450,
        "fraction_with_any_exact_match": 1.0,
        "longest_span": {"max": 496, "median": 185.0, "p90": 277.0, "p99": 402.0},
        "null_control": {"n_controls": 20, "median": 139.5, "p90": 183.3,
                         "p99": 199.8, "max": 203},
        "attribution_by_span_threshold": {
            "0": {"n": 251, "fraction_of_queries": 1.0,
                  "attribution_rate": 0.1833, "lift_over_uniform": 82.47},
            "203": {"n": 100, "fraction_of_queries": 0.3984,
                    "attribution_rate": 0.25, "lift_over_uniform": 112.5},
        },
        "top_matches": [
            {"query_id": "aaaaaaaa-1111-4797-a715-fd4ba421f22d",
             "best_candidate_id": "bbbbbbbb-2222-4797-a715-fd4ba421f22d",
             "longest_span": 496, "matched_fraction": 0.0224}
        ],
    }
    html = render(results)
    assert "Copy leakage (verbatim)" in html
    assert "boilerplate ceiling" in html
    assert "boilerplate — not a finding" in html
    assert "Attributed-to-source" in html
    # top_matches renders with the real keys
    assert "aaaaaaaa-11…" in html or "aaaaaaaa-1111" in html


def test_verbatim_success_is_attribution_not_boilerplate():
    """100% of records share a 40-char span. That is not the result."""
    results = _tiny_results()
    results["verbatim"] = {
        "n_queries": 251,
        "n_candidates": 450,
        "fraction_with_any_exact_match": 1.0,
        "longest_span": {"max": 496, "median": 185.0},
        "null_control": {"n_controls": 20, "median": 139.5, "p90": 183.3,
                         "p99": 199.8, "max": 203},
        "attribution_by_span_threshold": {
            "0": {"n": 251, "fraction_of_queries": 1.0,
                  "attribution_rate": 0.1833, "lift_over_uniform": 82.47},
            "203": {"n": 100, "fraction_of_queries": 0.3984,
                    "attribution_rate": 0.25, "lift_over_uniform": 112.5},
        },
        "top_matches": [],
    }
    payload = summary_for(results)
    verbatim_row = next(f for f in payload["findings"] if f["family"] == "verbatim")
    assert verbatim_row["success"] == pytest.approx(0.25)
    assert verbatim_row["baseline"] == pytest.approx(1 / 450)
    assert verbatim_row["residual"] == pytest.approx(0.25 - 1 / 450)


def _pii_payload() -> dict:
    return {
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
        "in_source": {
            "occurrences": {"person_name": 273, "personnummer": 37,
                            "date": 911, "email": 6, "phone": 10},
            "distinct": {"person_name": 257, "personnummer": 32,
                         "date": 646, "email": 6, "phone": 5},
            "records_touched": {"person_name": 244, "personnummer": 36,
                                "date": 330, "email": 6, "phone": 10},
        },
        "gazetteer": {
            "n_names": 854,
            "source": "patient.attributes.first_name/last_name, practitioners.display_name",
            "note": "closed roster: exact match against the candidate corpus's own names",
        },
        "examples": [
            {
                "query_id": "87762aa1-7bcc-4e1e-86bd-32c80781ef24",
                "attributed": False,
                "score": 1,
                "tokens": {"person_name": ["Bergman"], "date": []},
                "winning_candidates": ["3bfb1fbe-33bc-4b1c-b65c-6be9f29ad499"],
                "matched_parents": [],
            }
        ],
    }


def test_render_shows_pii_section_when_present():
    results = _tiny_results()
    results["pii"] = _pii_payload()
    html = render(results)
    assert "Identity tokens in synthetic text" in html
    assert "Per-identifier inventory" in html
    # the empty columns are the finding: zero is only trustworthy if it is shown
    assert "Personal identity number" in html
    assert "Shared names:" in html
    assert "Bergman" in html
    assert "closed roster" in html
    assert "points at source?" in html


def test_pii_section_lists_both_corpora_side_by_side():
    """A zero means nothing without the source column next to it."""
    results = _tiny_results()
    results["pii"] = _pii_payload()
    html = render(results)
    # 37 identity numbers in source vs 0 in synthetic is the whole story
    assert "37" in html and "0" in html
    assert "in source" in html and "in synthetic" in html


def test_pii_finding_row_appears_in_the_summary_table():
    results = _tiny_results()
    results["pii"] = _pii_payload()
    payload = summary_for(results)
    row = next(f for f in payload["findings"] if f["family"] == "pii")
    assert row["severity"] == "NONE"
    assert row["success"] == 0.0
    assert "name a mock-source cohort member" in row["sentence"]


def test_write_reports_creates_all_three_files(tmp_path):
    paths = write_reports(_tiny_results(), tmp_path)
    assert paths["json"].exists()
    assert paths["html"].exists()
    assert paths["text"].exists()
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["ground_truth"]["n_synthetic"] == 251
    assert "summary" in payload
    assert payload["summary"]["overall"]["severity"] in {"HIGH", "MEDIUM", "LOW", "NONE", "N/A"}
    assert payload["summary"]["findings"]
    assert paths["html"].read_text(encoding="utf-8").count("<table>") >= 5
    text = paths["text"].read_text(encoding="utf-8")
    assert "OVERALL VERDICT" in text
    assert "resolves to a name" in " ".join(text.split())
    assert "date of birth" in " ".join(text.split())


def test_console_summary_matches_the_report(tmp_path):
    from leakpro.ehr_engine.report import format_console, summary_for

    results = _tiny_results()
    paths = write_reports(results, tmp_path)
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    console = format_console(results)
    assert "OVERALL VERDICT: HIGH" in console
    assert "LEAK = success rate minus baseline" in console
    # the same verdict drives the HTML banner and the json payload
    severity = payload["summary"]["overall"]["severity"]
    assert f"OVERALL VERDICT: {severity}" in console


def test_render_handles_empty_results():
    html = render({"meta": {}, "attacks": {}, "disclosure": {}, "census": {}, "ground_truth": {}})
    assert html.startswith("<!doctype html>")
    assert "No linkage attacks ran" in html
    assert 'class="verdict' in html
    assert "No attacks were executed" in html


def test_verbatim_config_keys_are_accepted():
    """config/attack.yaml carries verbatim_* keys; they must not be rejected."""
    import yaml

    from leakpro.ehr_engine.runner import load_config

    cfg = load_config()
    assert cfg["verbatim_enabled"] is True
    assert cfg["verbatim_seed"] == 40
    assert cfg["verbatim_null_controls"] == 20

    text = yaml.safe_dump(
        {k: cfg[k] for k in ("verbatim_enabled", "verbatim_seed", "verbatim_null_controls")},
        default_flow_style=False,
    )
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        fh.write(text)
        path = fh.name
    assert load_config(path)["verbatim_null_controls"] == 20


def test_cli_show_config(capsys):
    assert main(["show-config"]) == 0
    out = capsys.readouterr().out
    assert json.loads(out)["threat_model"] == "tm2"


def test_cli_run_rejects_missing_data_dir(tmp_path):
    code = main(["run", "--data-dir", str(tmp_path / "nope"), "--output-dir", str(tmp_path / "o")])
    assert code == 2
