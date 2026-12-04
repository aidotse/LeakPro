"""Time representations, timing-only linkage, and its finding row.

Three layers, in the order they can break: the encoder (does a record turn
into the series it claims?), the attack (does ranking by time produce a
well-formed result?), and the report row (does a null cell get reported as a
null?). The last layer is tested on hand-built reports rather than on the real
sample so the assertion can be about the severity band, not about whatever the
data happens to say.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from leakpro.ehr_engine.attacks.temporal import ALL_REPRESENTATIONS, temporal_linkage
from leakpro.ehr_engine.data.canonical import CanonicalRecord, Diagnosis, Patient, Practitioner
from leakpro.ehr_engine.data.lineage import GroundTruth
from leakpro.ehr_engine.features.events import EVENT_REPRESENTATION, EVENT_VOCABS, EventSpace
from leakpro.ehr_engine.features.temporal import (
    MIN_DAYS,
    REPRESENTATIONS,
    encode,
    encode_all,
    is_encodable,
    note_days,
)
from leakpro.ehr_engine.risk import temporal_findings
from leakpro.ehr_engine.runner import DEFAULT_CONFIG, family_temporal

from leakpro.tests.ehr_attacks.factories import make_note, make_record

# Three-month span, then a long gap: 31, 28, 92 days (2019 is not a leap year).
WIDE = [
    "2019-01-10T00:00:00",
    "2019-02-10T00:00:00",
    "2019-03-10T00:00:00",
    "2019-06-10T00:00:00",
]
# Four consecutive days: 1, 1, 1.
DENSE = [
    "2019-01-05T00:00:00",
    "2019-01-06T00:00:00",
    "2019-01-07T00:00:00",
    "2019-01-08T00:00:00",
]


def _record(rid: str, created_ats: list[str], kind: str = "mock"):
    return make_record(rid, kind, n_notes=len(created_ats), created_ats=created_ats)


# --------------------------------------------------------------------------
# encoder
# --------------------------------------------------------------------------


def test_note_days_are_distinct_ascending_ordinals():
    # WIDE[0] twice, then WIDE[2] before WIDE[1] on input.
    days = note_days(_record("a", [WIDE[0], WIDE[0], WIDE[2], WIDE[1]]))
    assert days.tolist() == [737069, 737100, 737128]  # 2019-01-10, -02-10, -03-10
    assert (np.diff(days) > 0).all()


@pytest.mark.parametrize("representation", REPRESENTATIONS)
def test_encode_shapes_and_finiteness(representation: str):
    series = encode(_record("a", WIDE), representation)
    assert series.dtype == np.float64
    assert np.isfinite(series).all()
    if representation == "summary":
        assert series.shape == (1, 2)
    else:
        assert series.ndim == 1


def test_encoding_values_match_their_definitions():
    record = _record("a", WIDE)
    assert encode(record, "absolute").tolist() == pytest.approx([737069, 737100, 737128, 737220])
    assert encode(record, "elapsed").tolist() == pytest.approx([0, 31, 59, 151])
    assert encode(record, "gaps").tolist() == pytest.approx([31, 28, 92])
    normalized = encode(record, "normalized")
    assert normalized[0] == 0.0
    assert normalized[-1] == pytest.approx(1.0)
    assert np.allclose(encode(record, "summary"), [[4.0, 151.0]])


def test_relative_representations_ignore_the_calendar_offset():
    """Same spacing, twenty years apart: only ``absolute`` may notice."""
    early = _record("e", [d.replace("2019", "1999") for d in WIDE])
    late = _record("l", WIDE)
    for representation in ("elapsed", "gaps", "normalized", "summary"):
        assert np.array_equal(encode(early, representation), encode(late, representation))
    assert not np.array_equal(encode(early, "absolute"), encode(late, "absolute"))


def test_short_records_are_rejected_and_dropped():
    short = make_record("s", "synthetic", n_notes=1, created_ats=[WIDE[0]])
    assert note_days(short).size == 1
    assert not is_encodable(short)
    with pytest.raises(ValueError, match="distinct note days"):
        encode(short, "gaps")
    ids, series = encode_all([short, _record("l", WIDE)], "gaps")
    assert ids == ["l"] and len(series) == 1


def test_unknown_representation_is_rejected_everywhere():
    with pytest.raises(ValueError, match="unknown representation"):
        encode(_record("a", WIDE), "seasonality")
    with pytest.raises(ValueError, match="unknown representation"):
        encode_all([_record("a", WIDE)], "seasonality")
    with pytest.raises(ValueError, match="unknown representation"):
        temporal_linkage([_record("a", WIDE)], [_record("b", DENSE)], representation="seasonality")


def test_min_days_constant_is_two():
    assert MIN_DAYS == 2


# --------------------------------------------------------------------------
# attack
# --------------------------------------------------------------------------


def test_linkage_result_is_well_formed():
    queries = [_record("q", WIDE, "synthetic")]
    candidates = [_record("m0", WIDE), _record("m1", DENSE)]
    result = temporal_linkage(queries, candidates, representation="gaps", distance="dtw")
    assert result.attack == "temporal"
    assert result.route == "gaps"
    assert result.features == "temporal/gaps"
    assert result.truth_key == "profile_parents"
    assert result.query_ids == ["q"]
    assert result.candidate_ids == ["m0", "m1"]
    assert result.scores.shape == (1, 2)
    assert np.isfinite(result.scores).all()
    assert result.extra["n_queries_encoded"] == 1
    assert result.extra["n_candidates_dropped"] == 0


def test_identical_timing_outranks_different_timing():
    queries = [_record("q", WIDE, "synthetic")]
    candidates = [_record("m0", DENSE), _record("m1", WIDE), _record("m2", DENSE)]
    for representation in ("elapsed", "gaps", "summary"):
        result = temporal_linkage(queries, candidates, representation=representation)
        assert int(np.argmax(result.scores[0])) == 1, representation
        assert result.scores[0][1] > result.scores[0][0]


def test_msm_distance_is_supported():
    result = temporal_linkage(
        [_record("q", WIDE, "synthetic")], [_record("m0", DENSE)], representation="gaps", distance="msm"
    )
    assert result.extra["distance"] == "msm"
    assert np.isfinite(result.scores).all()


def test_unknown_distance_surfaces_a_value_error():
    with pytest.raises(ValueError, match="Unknown distance"):
        temporal_linkage(
            [_record("q", WIDE, "synthetic")], [_record("m0", DENSE)], representation="gaps", distance="dwt"
        )


# --------------------------------------------------------------------------
# family (engine entry point)
# --------------------------------------------------------------------------


@pytest.fixture()
def small_sample():
    queries = [_record(f"s{i}", WIDE, "synthetic") for i in range(3)]
    candidates = [_record(f"m{i}", DENSE if i % 2 else WIDE) for i in range(6)]
    gt = GroundTruth(
        data_dir=Path("unused"),
        profile_parents={
            "s0": {"m1", "m3"},
            "s1": {"m0", "m2"},
            "s2": {"m1", "m5"},
        },
        mock_record_ids=[c.record_id for c in candidates],
    )
    return {"synthetic": queries, "mock": candidates}, gt


def test_family_temporal_builds_the_full_table(small_sample):
    sample, gt = small_sample
    cfg = {
        "temporal_representations": ["gaps", "summary"],
        "temporal_distances": ["dtw", "msm"],
        "temporal_k": [1, 2],
        "permutations": 25,
    }
    reports = family_temporal(sample, gt, cfg)
    assert len(reports) == 4
    for report in reports:
        assert set(report["hit_at_k"]) == {"1", "2"}
        assert "degree" in report["baselines"] and "uniform" in report["baselines"]
        assert 0.0 <= report["permutation"]["p_value"] <= 1.0
        assert report["extra"]["representation"] in cfg["temporal_representations"]
        assert report["extra"]["distance"] in cfg["temporal_distances"]


def test_family_temporal_rejects_typos_loudly(small_sample):
    sample, gt = small_sample
    base = {"temporal_representations": ["gaps"], "temporal_distances": ["dtw"], "permutations": 5}
    with pytest.raises(ValueError, match="unknown temporal_representations"):
        family_temporal(sample, gt, {**base, "temporal_representations": ["gap"]})
    with pytest.raises(ValueError, match="unknown temporal_distances"):
        family_temporal(sample, gt, {**base, "temporal_distances": ["dwt"]})


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------


def _report(hit1: float, degree: float, representation: str = "gaps", distance: str = "dtw") -> dict:
    """A score_attack-shaped report; only the fields the finding row reads."""
    return {
        "route": representation,
        "features": f"temporal/{representation}",
        "hit_at_k": {"1": hit1, "5": hit1, "10": hit1},
        "mrr": hit1,
        "map": hit1,
        "n_queries": 250,
        "baselines": {
            "degree": {"hit_at_k": {"1": degree}},
            "uniform": {"hit_at_k": {"1": 0.0078}},
        },
        "permutation": {"p_value": 0.5, "n_perm": 100},
        "precision_at_k": {"1": hit1},
        "exact_parent_set_recovery": 0.0,
        "extra": {"representation": representation, "distance": distance},
    }


def test_under_baseline_cell_is_reported_as_none():
    findings = temporal_findings(
        {
            "ground_truth": {"n_mock": 450},
            "attacks": {"temporal": [_report(0.012, 0.028)]},
        }
    )
    assert len(findings) == 1
    finding = findings[0]
    assert finding.family == "temporal"
    assert finding.severity == "NONE"
    assert finding.residual == 0.0  # floored: leaking below naive is not credit
    assert finding.success == pytest.approx(0.012)
    assert finding.baseline == pytest.approx(0.028)
    assert finding.detail["n_cells"] == 1
    assert finding.detail["n_cells_beating_degree"] == 0
    assert finding.detail["deficit"] == pytest.approx(0.016)
    assert "deficit of 1.60%" in finding.sentence
    assert "no detectable re-identifying signal" in finding.sentence


def test_strongest_cell_wins_and_carries_a_severity():
    findings = temporal_findings(
        {
            "ground_truth": {"n_mock": 450},
            "attacks": {
                "temporal": [
                    _report(0.012, 0.028, "gaps", "dtw"),
                    _report(0.600, 0.028, "elapsed", "msm"),
                ]
            },
        }
    )
    finding = findings[0]
    assert finding.severity == "HIGH"
    assert finding.residual == pytest.approx(0.572)
    assert finding.detail["representation"] == "elapsed"
    assert finding.detail["n_cells"] == 2
    assert finding.detail["n_cells_beating_degree"] == 1
    assert finding.detail["table"][0]["representation"] == "elapsed"
    assert "excess of 57.20%" in finding.sentence


def test_no_temporal_reports_yields_no_finding():
    assert temporal_findings({}) == []
    assert temporal_findings({"attacks": {"temporal": []}}) == []


# --------------------------------------------------------------------------
# events (visit order, multivariate)
# --------------------------------------------------------------------------

# Two visit days, content pattern: a nurse phone call, then a physician visit.
VISITS_PATTERN_A = [
    ("2001-03-10", "TELEPHONE", "Symtom", "NURSE"),
    ("2001-06-22", "PLANNED_VISIT", "Kontaktorsak", "PHYSICIAN"),
]
# The same content pattern eighteen calendar years later.
VISITS_PATTERN_A_LATE = [
    ("2019-03-10", "TELEPHONE", "Symtom", "NURSE"),
    ("2019-06-22", "PLANNED_VISIT", "Kontaktorsak", "PHYSICIAN"),
]
# Content in the opposite order.
VISITS_PATTERN_B = [
    ("2001-03-10", "PLANNED_VISIT", "Kontaktorsak", "PHYSICIAN"),
    ("2001-06-22", "TELEPHONE", "Symtom", "NURSE"),
]


def _visit_record(rid: str, visits, kind: str = "mock", diagnoses=()):
    notes = []
    practitioners = {}
    for i, (day, note_type, heading, profession) in enumerate(visits):
        note = make_note(
            f"{rid}-n{i}",
            rid,
            heading=heading,
            body=f"{rid} rad {i}",
            note_type=note_type,
            profession=profession,
            created_at=f"{day}T00:00:00",
        )
        notes.append(note)
        practitioners[note.author_id] = Practitioner(
            practitioner_id=note.author_id,
            profession=profession,
            display_name=f"Author{i % 3}",
        )
    return CanonicalRecord(
        record_id=rid,
        kind=kind,
        patient=Patient(
            patient_id=rid,
            sex="Female",
            age_years=50.0,
            notes=tuple(notes),
            diagnoses=tuple(
                Diagnosis(
                    diagnosis_id=f"{rid}#dx{i}",
                    patient_id=rid,
                    code=code,
                    description=desc,
                )
                for i, (code, desc) in enumerate(diagnoses)
            ),
        ),
        practitioners=practitioners,
    )


def _event_column(space: EventSpace, vocab: str, value: str) -> int:
    """Global column of ``value`` in the fitted day vector."""
    offset = sum(len(space.vocab[name]) for name in EVENT_VOCABS[: EVENT_VOCABS.index(vocab)])
    return offset + space.vocab[vocab].index(value)


def test_events_day_vectors_align_with_note_days():
    records = [_visit_record("a", VISITS_PATTERN_A)]
    space = EventSpace().fit(records)
    ids, series = space.transform(records)
    assert ids == ["a"]
    matrix = series[0]
    assert matrix.shape == (2, space.width)
    assert space.width == sum(len(space.vocab[v]) for v in EVENT_VOCABS) + 2
    # Day 1: one TELEPHONE note with one Symtom section, by a NURSE.
    assert matrix[0, _event_column(space, "note_type", "TELEPHONE")] == 1.0
    assert matrix[0, _event_column(space, "heading", "Symtom")] == 1.0
    assert matrix[0, _event_column(space, "profession", "NURSE")] == 1.0
    assert matrix[0, -2] == np.log1p(1.0) and matrix[0, -1] == np.log1p(1.0)


def test_events_carry_content_not_calendar():
    records = [
        _visit_record("early", VISITS_PATTERN_A),
        _visit_record("late", VISITS_PATTERN_A_LATE),
        _visit_record("reversed", VISITS_PATTERN_B),
    ]
    space = EventSpace().fit(records)
    ids, series = space.transform(records)
    by_id = dict(zip(ids, series))
    assert np.array_equal(by_id["early"], by_id["late"])  # same content, different years
    assert not np.array_equal(by_id["early"], by_id["reversed"])  # order is visible


def test_diagnoses_are_absent_from_the_vector():
    plain = _visit_record("plain", VISITS_PATTERN_A)
    diagnosed = _visit_record("dx", VISITS_PATTERN_A, diagnoses=[("J45", "Astma")])
    space = EventSpace().fit([plain, diagnosed])
    ids, series = space.transform([plain, diagnosed])
    by_id = dict(zip(ids, series))
    assert np.array_equal(by_id["plain"], by_id["dx"])
    assert space.width == sum(len(space.vocab[v]) for v in EVENT_VOCABS) + 2


def test_single_day_records_are_dropped():
    records = [
        _visit_record("long", VISITS_PATTERN_A),
        _visit_record("short", [VISITS_PATTERN_A[0]]),
    ]
    space = EventSpace().fit(records)
    ids, _ = space.transform(records)
    assert ids == ["long"]


def test_single_query_is_not_collapsed_on_events():
    queries = [_visit_record("q0", VISITS_PATTERN_A, kind="synthetic")]
    candidates = [
        _visit_record("m0", VISITS_PATTERN_A),
        _visit_record("m1", VISITS_PATTERN_B),
        _visit_record("m2", VISITS_PATTERN_A + [("2001-08-01", "TELEPHONE", "Symtom", "NURSE")]),
        _visit_record("m3", VISITS_PATTERN_B + [("2001-08-01", "PLANNED_VISIT", "Kontaktorsak", "PHYSICIAN")]),
        _visit_record("m4", VISITS_PATTERN_A * 2),
        _visit_record("m5", VISITS_PATTERN_B * 2),
    ]
    for distance in ("dtw", "msm"):
        result = temporal_linkage(queries, candidates, representation="events", distance=distance)
        row = result.scores[0]
        assert np.isfinite(row).all(), distance
        assert row.std() > 0.0, distance  # a zero-vector projection would tie every cell


def test_events_linkage_result_is_well_formed():
    queries = [_visit_record(f"q{i}", VISITS_PATTERN_A, kind="synthetic") for i in range(2)]
    candidates = [_visit_record(f"m{i}", VISITS_PATTERN_A if i % 2 else VISITS_PATTERN_B) for i in range(4)]
    result = temporal_linkage(queries, candidates, representation="events", distance="dtw")
    assert result.attack == "temporal"
    assert result.route == "events"
    assert result.truth_key == "profile_parents"
    assert result.scores.shape == (2, 4)
    assert result.extra["n_event_columns"] > 2
    assert result.extra["n_queries_dropped"] == 0


def test_events_are_in_the_default_and_in_all_representations():
    assert list(ALL_REPRESENTATIONS) == [*REPRESENTATIONS, "events"]
    assert EVENT_REPRESENTATION == "events"
    assert "events" in DEFAULT_CONFIG["temporal_representations"]


def test_family_scores_events_cells(small_sample):
    sample, gt = small_sample
    reports = family_temporal(
        sample,
        gt,
        {
            "temporal_representations": ["gaps", "events"],
            "temporal_distances": ["dtw"],
            "permutations": 10,
        },
    )
    assert len(reports) == 2
    event_reports = [r for r in reports if r["extra"]["representation"] == "events"]
    assert len(event_reports) == 1
    assert event_reports[0]["extra"]["n_event_columns"] > 2
    assert 0.0 <= event_reports[0]["permutation"]["p_value"] <= 1.0
