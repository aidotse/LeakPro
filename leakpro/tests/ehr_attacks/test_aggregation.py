"""Aggregation (experiment 4): pooled transform, compression, and the before/after row.

The two specification guardrails get dedicated tests: the PCA basis and the
copula ranks must be fitted once on the pooled cohort (a per-side fit is the
defect class the temporal suite caught), and the finding sentence must call a
compression drop evidence lost rather than privacy gained. The double-count
guard is tested too: the shipped combine row is context and may never set the
severity.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from leakpro.ehr_engine.attacks.aggregation import METHODS, aggregation_linkage
from leakpro.ehr_engine.data.lineage import GroundTruth
from leakpro.ehr_engine.features.aggregate import (
    STRUCTURAL_BLOCKS,
    cosine_matrix,
    fit_patient_tables,
    fit_pca,
    fit_structural_matrices,
    gaussian_copula,
    structural_matrix,
)
from leakpro.ehr_engine.features.structural import FeatureSpace
from leakpro.ehr_engine.risk import aggregation_findings
from leakpro.ehr_engine.runner import family_aggregation
from leakpro.tests.ehr_attacks.factories import make_record

HEADINGS = ["Kontaktorsak", "Symtom", "Atgard", "Bedomning"]


def _population(kind: str, n: int, start: int = 0):
    return [
        make_record(
            f"{kind[0]}{start + i}",
            kind,
            sex="Male" if i % 2 else "Female",
            age=30 + i * 3,
            heading=HEADINGS[i % len(HEADINGS)],
            n_notes=2 + (i % 3),
            diagnoses=[("J45", "Astma")] if i % 2 else [("E11", "Diabetes")],
        )
        for i in range(n)
    ]


@pytest.fixture()
def cohort():
    queries = _population("synthetic", 4)
    candidates = _population("mock", 8, start=10)
    return queries, candidates


# --------------------------------------------------------------------------
# feature layer
# --------------------------------------------------------------------------


def test_structural_matrix_uses_the_fixed_block_order(cohort):
    queries, candidates = cohort
    space = FeatureSpace().fit(candidates + queries)
    blocks = space.transform(queries)
    matrix = structural_matrix(blocks)
    width = sum(blocks[name].matrix.shape[1] for name in STRUCTURAL_BLOCKS)
    assert matrix.shape == (len(queries), width)
    assert matrix.dtype == np.float64
    # dict insertion order must not matter: rebuilding from a shuffled view
    # yields the same columns.
    shuffled = {name: blocks[name] for name in reversed(STRUCTURAL_BLOCKS)}
    assert np.array_equal(structural_matrix(shuffled), matrix)


def test_fit_structural_matrices_shares_one_vocabulary(cohort):
    queries, candidates = cohort
    x_query, x_candidate = fit_structural_matrices(queries, candidates)
    assert x_query.shape[0] == len(queries)
    assert x_candidate.shape[0] == len(candidates)
    assert x_query.shape[1] == x_candidate.shape[1]  # one space, both sides


def test_patient_tables_pool_sections_notes_and_relative_event_sequences(cohort):
    queries, candidates = cohort
    tables = fit_patient_tables(queries, candidates, text_max_features=64, temporal_bins=8)
    assert tables.queries.shape[0] == len(queries)
    assert tables.candidates.shape[0] == len(candidates)
    assert tables.queries.shape[1] == tables.candidates.shape[1]
    assert tables.query_ids == [record.record_id for record in queries]
    assert tables.candidate_ids == [record.record_id for record in candidates]
    assert np.isfinite(tables.queries).all()
    assert np.isfinite(tables.candidates).all()
    assert tables.metadata["representation"] == "patient_multimodal"
    assert tables.metadata["modalities"] == ["structural", "text", "temporal"]
    assert tables.metadata["text_vectorizer"].startswith("section-level")
    assert tables.metadata["temporal_bins"] == 8
    assert tables.metadata["temporal_records_encodable"] == len(queries) + len(candidates)


def test_patient_tables_keep_records_with_insufficient_temporal_history():
    queries = [_population("synthetic", 2)[0]]
    candidates = [_population("mock", 2, start=10)[0]]
    # Remove dates without removing the patient or its text.
    from dataclasses import replace

    def without_dates(record):
        notes = tuple(replace(note, created_at=None) for note in record.notes)
        return replace(record, patient=replace(record.patient, notes=notes))

    queries = [without_dates(queries[0])]
    candidates = [without_dates(candidates[0])]
    tables = fit_patient_tables(queries, candidates, text_max_features=32, temporal_bins=4)
    assert tables.queries.shape[0] == tables.candidates.shape[0] == 1
    assert tables.metadata["temporal_records_encodable"] == 0
    assert np.isfinite(tables.queries).all()


def test_single_query_is_never_collapsed(cohort):
    """The per-side-fit defect: one query row must not project to a dead row."""
    queries, candidates = cohort
    for method in METHODS:
        result = aggregation_linkage(queries[:1], candidates, method=method, n_components=3)
        row = result.scores[0]
        assert np.isfinite(row).all(), method
        assert row.std() > 0.0, method  # all-equal would mean a degenerate projection

    tables = fit_patient_tables(queries[:1], candidates, text_max_features=64, temporal_bins=8)
    result = aggregation_linkage(
        queries[:1], candidates, method="pca", n_components=3,
        representation="patient_multimodal", patient_tables=tables,
    )
    assert result.scores.shape == (1, len(candidates))
    assert np.isfinite(result.scores).all()
    assert result.scores[0].std() > 0.0


def test_full_rank_pca_preserves_pairwise_distances():
    rng = np.random.default_rng(3)
    pooled = rng.normal(size=(9, 6))
    projected, explained = fit_pca(pooled, n_components=9)
    assert explained == pytest.approx(1.0)

    def _pairwise(x):
        d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
        return np.sqrt(d2)

    # k = min(n-1, d) spans the centred data, so distances survive.
    assert np.allclose(_pairwise(projected), _pairwise(pooled - pooled.mean(axis=0)), atol=1e-8)


def test_copula_ranks_monotone_constant_columns_zero():
    matrix = np.array(
        [
            [1.0, 5.0, 7.0],
            [1.0, 5.0, 2.0],
            [4.0, 5.0, 9.0],
            [3.0, 5.0, 1.0],
        ]
    )
    out = gaussian_copula(matrix)
    assert np.all(out[:, 1] == 0.0)  # constant column -> honest zero
    for j in (0, 2):
        order_in = np.argsort(matrix[:, j], kind="stable")
        order_out = np.argsort(out[:, j], kind="stable")
        assert np.array_equal(order_in, order_out)

    # At realistic n the non-constant columns land on unit variance.
    rng = np.random.default_rng(5)
    wide = rng.normal(size=(400, 3))
    wide[:, 1] = np.round(wide[:, 1], 1)  # force ties
    scores = gaussian_copula(wide)
    assert scores[:, 0].std() == pytest.approx(1.0, abs=0.05)
    assert scores[:, 1].std() == pytest.approx(1.0, abs=0.05)


def test_cosine_matrix_basics():
    a = np.array([[1.0, 0.0], [0.0, 0.0]])
    b = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    scores = cosine_matrix(a, b)
    assert scores.shape == (2, 3)
    assert scores[0, 0] == pytest.approx(1.0)
    assert scores[0, 1] == pytest.approx(0.0)
    assert np.all(scores[1] == 0.0)  # zero row stays zero, never NaN


# --------------------------------------------------------------------------
# attack
# --------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_linkage_shapes_and_truth_keys(method, cohort):
    queries, candidates = cohort
    for route, truth in (("profile", "profile_parents"), ("story", "story_parents")):
        result = aggregation_linkage(queries, candidates, method=method, n_components=4, route=route)
        assert result.attack == "aggregation"
        assert result.route.startswith(f"{route}/")
        assert result.truth_key == truth
        assert result.scores.shape == (len(queries), len(candidates))
        assert np.isfinite(result.scores).all()
        assert (result.scores <= 1.0 + 1e-9).all() and (result.scores >= -1.0 - 1e-9).all()
        assert result.extra["method"] == method
        if method == "pca":
            assert result.extra["explained_variance"] is not None
            assert result.extra["n_components"] >= 1
        else:
            assert result.extra["explained_variance"] is None


def test_unknown_method_and_route_raise(cohort):
    queries, candidates = cohort
    with pytest.raises(ValueError, match="unknown method"):
        aggregation_linkage(queries, candidates, method="pca whitened")
    with pytest.raises(ValueError, match="unknown route"):
        aggregation_linkage(queries, candidates, route="clinician")


# --------------------------------------------------------------------------
# family
# --------------------------------------------------------------------------


@pytest.fixture()
def sample_and_truth():
    queries = _population("synthetic", 4)
    candidates = _population("mock", 8, start=10)
    gt = GroundTruth(
        data_dir=Path("unused"),
        profile_parents={q.record_id: {candidates[i % 8].record_id} for i, q in enumerate(queries)},
        story_parents={q.record_id: {candidates[(i + 1) % 8].record_id} for i, q in enumerate(queries)},
        mock_record_ids=[c.record_id for c in candidates],
    )
    return {"synthetic": queries, "mock": candidates}, gt


def test_family_builds_every_variant_for_both_routes(sample_and_truth):
    sample, gt = sample_and_truth
    cfg = {
        "aggregation_routes": ["profile", "story"],
        "aggregation_pca_components": [2],
        "aggregation_include_copula": True,
        "aggregation_patient_text_features": 64,
        "aggregation_temporal_bins": 8,
        "permutations": 25,
    }
    reports = family_aggregation(sample, gt, cfg)
    # 2 routes x (combine + structural and multimodal: none + PCA + copula)
    assert len(reports) == 14
    context = [r for r in reports if r["extra"]["context_row"]]
    assert len(context) == 2
    assert {r["route"] for r in context} == {"profile/combine", "story/combine"}
    multimodal = [
        r for r in reports
        if r["extra"].get("representation") == "patient_multimodal"
    ]
    assert len(multimodal) == 6
    assert all(r["extra"]["modality_dimensions"] for r in multimodal)
    for report in reports:
        assert set(report["hit_at_k"]) == {"1", "5", "10"}
        assert 0.0 <= report["permutation"]["p_value"] <= 1.0


def test_family_rejects_unknown_route(sample_and_truth):
    sample, gt = sample_and_truth
    with pytest.raises(ValueError, match="unknown aggregation_routes"):
        family_aggregation(sample, gt, {"aggregation_routes": ["profil"], "permutations": 5})


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------


def _report(
    variant: str,
    hit1: float,
    *,
    route_base: str = "profile",
    method: str = "pca",
    degree: float = 0.03,
    explained: float | None = 0.7,
    context: bool = False,
) -> dict:
    return {
        "route": f"{route_base}/{variant}",
        "features": f"aggregation/{variant}",
        "hit_at_k": {"1": hit1, "5": hit1, "10": hit1},
        "mrr": hit1,
        "map": hit1,
        "n_queries": 250,
        "baselines": {
            "degree": {"hit_at_k": {"1": degree}},
            "uniform": {"hit_at_k": {"1": 0.0078}},
        },
        "permutation": {"p_value": 0.01, "n_perm": 100},
        "precision_at_k": {"1": hit1},
        "exact_parent_set_recovery": 0.0,
        "extra": {
            "method": method,
            "variant": variant,
            "route_base": route_base,
            "representation": "structural",
            "n_components": 10 if method == "pca" else None,
            "explained_variance": explained,
            "context_row": context,
        },
    }


def test_drop_is_reported_as_evidence_lost_not_privacy():
    findings = aggregation_findings(
        {
            "ground_truth": {"n_mock": 450},
            "attacks": {
                "aggregation": [
                    _report("none", 0.20, method="none", explained=None),
                    _report("pca10", 0.10),
                    _report("combine", 0.22, method="combine", explained=None, context=True),
                ]
            },
        }
    )
    assert len(findings) == 1
    finding = findings[0]
    assert finding.family == "aggregation"
    assert finding.success == pytest.approx(0.20)  # best scored variant, not the context row
    assert finding.severity == "MEDIUM"  # 0.20 - 0.03 = 0.17
    assert finding.detail["drop_from_compression"] == pytest.approx(0.10)
    assert finding.detail["combine_context_hit_at_1"] == pytest.approx(0.22)
    assert "discarded 10.00%" in finding.sentence
    assert "evidence lost, not privacy gained" in finding.sentence
    assert len(finding.detail["table"]) == 3


def test_context_row_never_sets_the_severity():
    findings = aggregation_findings(
        {
            "ground_truth": {"n_mock": 450},
            "attacks": {
                "aggregation": [
                    _report("none", 0.04, method="none", explained=None),
                    _report("pca10", 0.05),
                    _report("combine", 0.90, method="combine", explained=None, context=True),
                ]
            },
        }
    )
    finding = findings[0]
    assert finding.success == pytest.approx(0.05)  # best scored variant
    assert finding.severity == "LOW"  # 0.05 - 0.03
    assert "90.00%" in finding.sentence  # context still visible in prose


def test_compression_that_raises_the_rate_is_stated_as_survival():
    findings = aggregation_findings(
        {
            "ground_truth": {"n_mock": 450},
            "attacks": {
                "aggregation": [
                    _report("none", 0.10, method="none", explained=None),
                    _report("pca10", 0.15),
                ]
            },
        }
    )
    finding = findings[0]
    assert "survives the transformation" in finding.sentence
    assert finding.detail["drop_from_compression"] == pytest.approx(-0.05)


def test_no_aggregation_reports_yields_no_finding():
    assert aggregation_findings({}) == []
    assert aggregation_findings({"attacks": {"aggregation": []}}) == []


def test_multimodal_result_sets_severity_while_structural_is_context():
    structural = _report("structural-pca", 0.90, method="pca")
    structural["extra"]["representation"] = "structural"
    multimodal = _report("multimodal-none", 0.12, method="none", explained=None)
    multimodal["extra"]["representation"] = "patient_multimodal"
    multimodal["extra"]["modality_dimensions"] = {"structural": 10, "text": 20, "temporal": 8}
    findings = aggregation_findings(
        {"ground_truth": {"n_mock": 450}, "attacks": {"aggregation": [structural, multimodal]}}
    )
    assert len(findings) == 1
    finding = findings[0]
    assert finding.success == pytest.approx(0.12)
    assert finding.detail["representation"] == "patient_multimodal"
    assert "structural-pca" in [row["variant"] for row in finding.detail["table"]]
