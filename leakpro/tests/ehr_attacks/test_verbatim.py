"""Verbatim exact-copy attack.

The property under test is that a shared span is reported at its true maximal
length, that unrelated text reports none and the point the whole module
exists for, that the null control doesn't match a record against itself.
"""

from __future__ import annotations

import numpy as np

from leakpro.ehr_engine.attacks.verbatim import (
    _extend,
    _ngram_index,
    _stable_hash,
    null_span_distribution,
    span_thresholds,
    verbatim_report,
    verbatim_scores,
)
from leakpro.ehr_engine.data.canonical import CanonicalRecord, Note, Patient, Section
from leakpro.tests.ehr_attacks.factories import make_record

SEED = 40

# long enough to clear the seed, short enough to stay readable in a failure
COPY = (
    "Patienten uppvisar uttalad trötthet sedan tre veckor och har samtidigt "
    "förhöjt CRP på 48 mg/l. Symtomen har varit progressiva och beskrivs av "
    "närstående som påtagligt förändrade."
)


def _record(rid: str, body: str):
    return make_record(rid, body=body, n_notes=1)


def _exact(rid: str, text: str):
    """A record whose text is the same text.

    make_record appends "{rid} ålder {age}" to every body, which is
    right for feature tests and wrong here, these assertions are about exact
    character offsets, so the fixture must not decorate the string.
    """
    section = Section(
        section_id=f"{rid}#0", note_id=f"{rid}-n0", heading="Kontaktorsak", text=text, order=0
    )
    note = Note(
        note_id=f"{rid}-n0",
        patient_id=rid,
        author_id="nurse|test",
        note_type="TELEPHONE",
        created_at="2019-01-10T00:00:00",
        sections=(section,),
    )
    return CanonicalRecord(
        record_id=rid,
        kind="mock",
        patient=Patient(
            patient_id=rid, sex="Female", age_years=50, notes=(note,), diagnoses=(), attributes={}
        ),
        practitioners={},
    )


def test_stable_hash_is_deterministic_and_discriminating():
    assert _stable_hash("abc") == _stable_hash("abc")
    assert _stable_hash("abc") != _stable_hash("abd")
    # process-salted hash() would break every run; this must be fixed-width
    assert isinstance(_stable_hash("abc"), int)


def test_maximal_common_substring_is_extended():
    a = "xxxx" + COPY + "yyyy"
    b = "zz" + COPY + "wwww"
    # seed at the head of the copied span in each string; offsets differ
    # because the surrounding prefixes do
    assert a[4 : 4 + SEED] == b[2 : 2 + SEED]
    length = _extend(a, 4, b, 2, SEED)
    assert length == len(COPY)


def test_extend_ignores_a_hash_collision():
    # two different n-grams can collide under the stable hash. The cost must
    # be one wasted comparison, not a wrong span length.
    assert _extend("aaaa" + COPY, 0, "bbbb" + COPY, 0, SEED) == 0


def test_shared_span_reports_its_true_length():
    # prefixes/suffixes differ at the boundary so the maximal common
    # substring is the copied span, with no accidental whitespace
    q = [_exact("q1", "prefix" * 5 + COPY + "suffix" * 5)]
    c = [_exact("c1", "other" * 5 + COPY + "tail" * 5)]
    report = verbatim_report(q, c, seed=SEED)
    assert report["longest_span"]["max"] == len(COPY)
    assert report["top_matches"][0]["best_candidate_id"] == "c1"


def test_extension_captures_matching_boundaries():
    # if the text either side of a copy also coincides, the true maximal
    # common substring is longer than the copy, and the attack should say so.
    # here the shared space before the copy and the " bb" after it both match,
    # so the answer is the copy plus four extra characters.
    q = [_exact("q1", "aa " + COPY + " bb")]
    c = [_exact("c1", "zz " + COPY + " bb")]
    report = verbatim_report(q, c, seed=SEED)
    assert report["longest_span"]["max"] == len(COPY) + 4


def test_unrelated_text_reports_no_span():
    q = [_exact("q1", "wholly distinct narrative about blood pressure " * 3)]
    c = [_exact("c1", "completely different surgical discharge summary " * 3)]
    report = verbatim_report(q, c, seed=SEED)
    assert report["longest_span"]["max"] == 0
    assert report["n_with_any_exact_match"] == 0


def test_scores_count_shared_ngrams_not_similarity():
    q = [_exact("q1", COPY + " " + COPY)]
    c_hit = [_exact("c1", COPY), _exact("c2", "no overlap at all here " * 3)]
    scores, meta = verbatim_scores(q, c_hit, n=SEED)
    assert scores[0, 0] >= 1.0
    assert scores[0, 1] == 0.0
    assert meta["n_queries_with_match"] == 1
    assert meta["n_pairs_with_match"] == 1


def test_index_contributes_once_per_record():
    repeated = COPY + " " + COPY
    index = _ngram_index([repeated], SEED, with_positions=True)
    # every n-gram of this record should map back to one position
    for positions in index.values():
        assert len(positions) == 1


def test_null_control_never_matches_a_record_against_itself():
    # one record that is highly self-similar must still report 0 against the
    # corpus with itself removed, a self-match would make the null useless
    records = [_record("a", COPY), _record("b", "another story entirely " * 5)]
    null = null_span_distribution(records, seed=SEED, n_controls=2)
    assert null["max"] == 0
    assert null["median"] == 0.0


def test_span_thresholds_separate_tail_from_null():
    long_copy = COPY + COPY  # clearly longer than any unrelated pair
    queries = [_exact("q1", long_copy), _exact("q2", "short overlap")]
    candidates = [_exact("c1", COPY)]
    report = verbatim_report(queries, candidates, seed=SEED)
    assert report["per_query"][0]["longest_span"] >= SEED * 2
    assert report["per_query"][0]["best_candidate_id"] == "c1"

    out = span_thresholds(report["per_query"], null_max=SEED)
    # the null ceiling is inserted automatically, it is the threshold at
    # which boilerplate stops being a sufficient explanation
    assert str(SEED) in out
    assert out[str(SEED)]["n"] == 1
    assert out["0"]["n"] == 2
    assert out["0"]["fraction_of_queries"] == 1.0


def test_empty_inputs_do_not_crash():
    report = verbatim_report([], [], seed=SEED)
    assert report["n_queries"] == 0
    assert report["longest_span"]["max"] == 0
    scores, meta = verbatim_scores([], [], n=SEED)
    assert scores.shape == (0, 0)
    assert meta["fraction_queries_with_match"] == 0.0
