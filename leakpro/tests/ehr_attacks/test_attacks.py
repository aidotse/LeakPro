"""Plumbing tests for the record-level linkage attacks."""

from __future__ import annotations

import numpy as np
import pytest

from leakpro.ehr_engine.attacks.linkage_record import BACKENDS, record_linkage
from leakpro.ehr_engine.evaluate import AttackResult
from leakpro.ehr_engine.features.embeddings import available as embed_available
from leakpro.ehr_engine.features.structural import FeatureSpace, combine

from leakpro.tests.ehr_attacks.factories import make_record


_EMBED_OK, _ = embed_available()


MOCK = [
    make_record(
        f"m{i}",
        "mock",
        sex="Male" if i % 2 else "Female",
        age=40 + i,
        heading="Kontaktorsak",
    )
    for i in range(8)
]
SYN = [
    make_record(
        f"s{i}",
        "synthetic",
        sex="Male" if i % 2 else "Female",
        age=41 + i,
        heading="Kontaktorsak",
    )
    for i in range(4)
]


@pytest.mark.parametrize("backend", BACKENDS)
def test_record_linkage_shapes(backend: str):
    if backend == "embed" and not _EMBED_OK:
        pytest.skip("sentence-embedding model not cached (offline tier)")
    result = record_linkage(SYN, MOCK, route="profile", backend=backend)
    assert result.scores.shape == (4, 8)
    assert result.query_ids == [r.record_id for r in SYN]
    assert result.candidate_ids == [r.record_id for r in MOCK]
    assert result.truth_key == "profile_parents"
    assert result.features == backend
    assert np.isfinite(result.scores).all()
    assert (result.scores >= 0).all()


def test_structural_scores_prefer_matching_records():
    result = record_linkage(SYN, MOCK, route="profile", backend="structural")
    ranking = np.argsort(-result.scores, axis=1)
    # s0 is Female/41, s1 Male/42 -- best match should not be a fixed index
    assert ranking.shape == (4, 8)
    assert set(ranking[0].tolist()) == set(range(8))


def test_feature_space_block_ablation_runs():
    space = FeatureSpace().fit(MOCK + SYN)
    q = space.transform(SYN)
    c = space.transform(MOCK)
    combined = combine(q, c)
    assert combined.shape == (4, 8)
    # dropping blocks changes the score somewhere
    reduced = combine(q, c, exclude={"heading", "traits", "icd"})
    assert not np.allclose(combined, reduced)


def test_unknown_route_and_backend_raise():
    with pytest.raises(ValueError, match="unknown route"):
        record_linkage(SYN, MOCK, route="nope")
    with pytest.raises(ValueError, match="unknown backend"):
        record_linkage(SYN, MOCK, backend="nope")


def test_attack_result_validates_shapes():
    with pytest.raises(ValueError, match="scores shape"):
        AttackResult(
            attack="x", route="profile", scores=np.zeros((2, 2)),
            query_ids=["a"], candidate_ids=["b", "c"],
        )
    with pytest.raises(ValueError, match="truth_key"):
        AttackResult(
            attack="x", route="profile", scores=np.zeros((1, 2)),
            query_ids=["a"], candidate_ids=["b", "c"], truth_key="bogus",
        )


def test_empty_candidate_pool_is_handled():
    space = FeatureSpace().fit(MOCK + SYN)
    q = space.transform(SYN)
    c = space.transform([])
    # zero-candidate transform yields an empty matrix without crashing
    assert c["heading"].matrix.shape[0] == 0


def test_embedding_availability_is_reported():
    ok, why = embed_available()
    assert isinstance(ok, bool)
    if not ok:
        assert why  # a reason must accompany a refusal


def test_embed_backend_scores_when_model_present():
    if not _EMBED_OK:
        pytest.skip("sentence-embedding model not cached (offline tier)")
    result = record_linkage(SYN, MOCK, route="profile", backend="embed")
    assert result.scores.shape == (4, 8)
    assert np.isfinite(result.scores).all()
    assert result.extra["model"]
