"""Direct identity-token leakage (PII).

The property under test is not "does the detector find PII" but the two claims
the finding rests on: that detection is exact enough to trust a zero, and that
attribution is resolved *above* the lineage wall rather than inside the attack.
"""

from __future__ import annotations

import pytest

from leakpro.ehr_engine.attacks.pii import (
    EMAIL,
    ISO_DATE,
    LABELS,
    PERSONNUMMER,
    PHONE,
    NameIndex,
    build_name_index,
    detect_pii,
    pii_report,
    record_names,
)
from leakpro.tests.ehr_attacks.factories import make_record


# --- fixtures ---------------------------------------------------------------


def _with_names(record, first: str, last: str):
    """``make_record`` leaves ``attributes`` empty; the sample adapter fills it."""
    record.patient.attributes["first_name"] = first
    record.patient.attributes["last_name"] = last
    return record


def _query(rid: str, body: str):
    return _with_names(make_record(rid, kind="synthetic", body=body, n_notes=1), "Syn", rid)


def _candidate(rid: str, *, first: str, last: str, body: str = "innehåll"):
    return _with_names(make_record(rid, body=body, n_notes=1), first, last)


# --- detectors --------------------------------------------------------------


def test_regexes_match_the_formats_present_in_this_sample():
    # every real personal identity number in the source corpus is hyphenated
    assert PERSONNUMMER.findall("Född 091128-4637 och levde vidare.") == ["091128-4637"]
    assert PERSONNUMMER.findall("Född 19450512-1234.") == ["19450512-1234"]
    assert ISO_DATE.findall("Kontakt 2019-09-04, uppföljning 2020-07-16.") == [
        "2019-09-04",
        "2020-07-16",
    ]
    assert EMAIL.findall(" någon@example.se. ") == ["någon@example.se"]
    assert PHONE.findall("Ring på 031-123 45 tack.") == ["031-123 45"]


def test_a_long_integer_is_not_a_personal_identity_number():
    # the separator is required precisely so that lab values and counts stop
    # matching; this is the difference between a zero we can report and one we
    # cannot.
    assert not PERSONNUMMER.findall("CRP var 1000000000 mg/l.")
    assert not PERSONNUMMER.findall("110^9 per liter.")


def test_a_measurement_is_not_a_phone_number():
    assert not PHONE.findall("Kreatinin 88 µmol/l, eGFR 45.")
    assert PHONE.findall("Mobil 070-123 45.") == ["070-123 45"]


def test_gazetteer_prefers_the_longest_name():
    index = NameIndex(["Eva", "Eva-Lena", "Eva-Lena Andersson"])
    assert index.find("Hon heter Eva-Lena Andersson idag.") == {"Eva-Lena Andersson"}
    assert index.find("Eva kom in.") == {"Eva"}


def test_gazetteer_ignores_substrings_of_longer_names():
    # "ena" is a common Swedish word and a substring of many names; the roster
    # must not report it as a hit just because it sits inside a longer entry.
    index = NameIndex(["Elena", "Sven"])
    assert index.find("det är ena eller andra vägen") == frozenset()


def test_gazetteer_is_empty_on_empty_roster():
    index = NameIndex([])
    assert not index
    assert index.find("anything at all") == frozenset()


def test_record_names_covers_patient_and_authors():
    record = _with_names(make_record("q1", n_notes=2), "Ilmi", "Andersson")
    names = record_names(record)
    assert {"Ilmi", "Andersson"} <= names
    # the treating clinicians are identifying too
    assert "Author0" in names


def test_detect_pii_buckets_each_type():
    index = NameIndex(["Bergman", "Ilmi"])
    text = "Bergman föddes 091128-4637 och nåddes på b.bergman@ex.se eller 070-123 45."
    found = detect_pii(text, index)
    assert set(found) == set(LABELS)
    assert "Bergman" in found["person_name"]
    assert "091128-4637" in found["personnummer"]
    assert "b.bergman@ex.se" in found["email"]
    assert "070-123 45" in found["phone"]
    assert found["date"] == frozenset()


# --- scoring and attribution ------------------------------------------------


def test_a_query_matching_no_candidate_scores_nothing():
    queries = [_query("q1", "Innehåll utan något identifierande.")]
    candidates = [_candidate("c1", first="Anna", last="Andersson")]
    report = pii_report(queries, candidates)
    assert report["n_queries_with_any_score"] == 0
    assert report["nonzero_scores"] == {}
    assert report["per_query"] == []


def test_a_name_matching_a_candidate_identity_scores():
    queries = [_query("q1", "Berättelsen om Anna handlar om henne.")]
    candidates = [_candidate("c1", first="Anna", last="Andersson")]
    report = pii_report(queries, candidates)
    assert report["nonzero_scores"] == {"q1": {"c1": 1}}


def test_a_name_matching_a_non_parent_candidate_also_scores():
    # the attack scores identity collisions; only the runner knows which
    # candidate is the right parent, so a wrong collision must still register.
    queries = [_query("q1", "Berättelsen om Anna handlar om henne.")]
    candidates = [
        _candidate("c1", first="Eva", last="Ek"),
        _candidate("c2", first="Anna", last="Andersson"),
    ]
    report = pii_report(queries, candidates)
    assert report["nonzero_scores"] == {"q1": {"c2": 1}}


def test_candidate_header_counts_even_when_the_narrative_stays_silent():
    # an attacker reading a journal sees the patient's name on the record
    # itself; the narrative need not repeat it for the collision to be real.
    queries = [_query("q1", "Berättelsen om Anna handlar om henne.")]
    candidate = _candidate("c1", first="Eva", last="Ek")
    candidate.patient.attributes["first_name"] = "Anna"  # header says Anna
    report = pii_report(queries, [candidate])
    assert report["nonzero_scores"] == {"q1": {"c1": 1}}


def test_shared_tokens_are_reported_per_type():
    # detection is roster-restricted: a name that belongs to nobody in the
    # candidate corpus is not source PII, so it is not counted as shared.
    queries = [_query("q1", "Anna 2019-09-04")]
    candidates = [_candidate("c1", first="Anna", last="Ek", body="Anna 2019-09-04")]
    report = pii_report(queries, candidates)
    assert report["shared_tokens"]["person_name"] == ["Anna"]
    assert report["shared_tokens"]["date"] == ["2019-09-04"]
    assert report["shared_tokens"]["personnummer"] == []


def test_a_name_shared_by_both_texts_but_unknown_to_the_roster_is_not_shared():
    queries = [_query("q1", "Berättelsen om Okända handlar om henne.")]
    candidates = [_candidate("c1", first="Eva", last="Ek", body="Okända nämns här")]
    report = pii_report(queries, candidates)
    # both texts say it, but no cohort member answers to it, so it cannot leak
    # an identity -- which is why the shared column is roster-restricted.
    assert report["shared_tokens"]["person_name"] == []
    assert report["nonzero_scores"] == {}


def test_the_attack_never_reads_the_answer_key():
    """The wall, stated as a property of the interface itself.

    ``pii_report`` takes records. There is no parameter that could carry the
    lineage short of smuggling it inside a record, which the adapter strips.
    """
    import inspect

    params = set(inspect.signature(pii_report).parameters)
    assert not params & {"gt", "ground_truth", "lineage", "lineage_store", "answer_key", "bridge"}


def test_build_name_index_reads_candidates_not_queries():
    """A query must not be able to match itself through the roster."""
    queries = [_query("q1", "Innehåll utan namn.")]
    candidates = [_candidate("c1", first="Anna", last="Andersson")]
    index = build_name_index(candidates)
    assert "Anna" in index.names
    assert "Syn" not in index.names  # the synthetic record's own first name


# --- the measured result on the sampled simulation --------------------------


@pytest.fixture(scope="module")
def measured():
    from leakpro.ehr_engine.data.loader import load_sample
    from leakpro.ehr_engine.data.lineage import load_ground_truth
    from leakpro.ehr_engine.paths import default_data_dir
    from leakpro.ehr_engine.runner import family_pii

    try:
        data_dir = default_data_dir()
    except FileNotFoundError:
        pytest.skip("external EHR sample not supplied; set LEAKPRO_EHR_DATA_DIR")
    sample = load_sample(data_dir)
    gt = load_ground_truth(data_dir)
    return family_pii(sample, gt, {}, progress=lambda _m: None)


def test_synthetic_text_exposes_no_hard_identifier(measured):
    touched = measured["in_synthetic"]["records_touched"]
    assert touched["personnummer"] == 0
    assert touched["email"] == 0
    assert touched["phone"] == 0


def test_no_synthetic_date_is_also_a_source_date(measured):
    # both corpora carry hundreds of dates; the overlap is what would leak.
    assert measured["in_synthetic"]["distinct"]["date"] > 0
    assert measured["shared_tokens"]["date"] == []


def test_identity_tokens_never_point_at_the_source_patient(measured):
    assert measured["n_attributed"] == 0
    assert measured["attribution_rate"] == 0.0
    # ...and the score is not merely below chance, it is zero.
    assert measured["n_queries_with_any_score"] == 14
    assert measured["n_collided"] == 14


def test_the_names_that_do_appear_belong_to_the_synthetic_record_itself(measured):
    """The generator writes ``"Detta är historien om <name>"`` with the
    re-drawn profile name, not the source patient's. That is why 14 records
    collide and none attributes."""
    for example in measured["examples"]:
        assert example["attributed"] is False
        assert example["matched_parents"] == []
