"""Normalisation, and the ASCII-escape regression test.

The escape trap: a byte-level comparison between ``source_records/`` (written
with ``ensure_ascii=True``) and ``synthetic_records/`` (literal UTF-8) reports
"zero copying" for text that is in fact identical. These tests pin down that
the trap is disarmed.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

from leakpro.ehr_engine.data.loader import read_json
from leakpro.ehr_engine.data.normalize import (
    has_escape_artefact,
    join_sections,
    normalize_text,
    normalize_words,
    resolve_escapes,
    sections_by_heading,
    strip_placeholders,
)
from leakpro.ehr_engine.paths import default_data_dir

SWEDISH = "Blodtryck 140/85. Röker ej. Förmodligen astma. Ålder 62 år."


@pytest.fixture(scope="module")
def data_dir() -> Path:
    try:
        return default_data_dir()
    except FileNotFoundError:
        pytest.skip("external EHR sample not supplied; set LEAKPRO_EHR_DATA_DIR")


# --------------------------------------------------------------------------
# escape handling
# --------------------------------------------------------------------------


def test_resolve_escapes_round_trip():
    escaped = json.dumps(SWEDISH, ensure_ascii=True)[1:-1]
    assert "\\u" in escaped, "fixture should be ascii-escaped"
    assert resolve_escapes(escaped) == SWEDISH


def test_resolve_escapes_is_idempotent():
    once = resolve_escapes(json.dumps(SWEDISH, ensure_ascii=True)[1:-1])
    assert resolve_escapes(once) == once


def test_resolve_escapes_noop_on_clean_text():
    assert resolve_escapes("vanlig svensk text") == "vanlig svensk text"


def test_detection_flags_escaped_but_not_clean():
    assert has_escape_artefact("r\\u00f6ker ej")
    assert not has_escape_artefact("r\u00f6ker ej")


def test_mock_files_are_ascii_encoded_synthetic_are_not(data_dir: Path):
    """Provenance check: the three folders were written by different code."""
    stats: dict[str, dict[str, int]] = {}
    for sub in ("source_records", "source_records_censored", "synthetic_records"):
        files = sorted((data_dir / sub).glob("*.json"))
        ascii_only = 0
        for p in files:
            try:
                p.read_bytes().decode("ascii")
                ascii_only += 1
            except UnicodeDecodeError:
                pass
        stats[sub] = {"files": len(files), "ascii_only": ascii_only}
    assert stats["source_records"]["ascii_only"] == stats["source_records"]["files"]
    assert (
        stats["source_records_censored"]["ascii_only"]
        == stats["source_records_censored"]["files"]
    )
    assert stats["synthetic_records"]["ascii_only"] == 0


def test_byte_path_equals_json_path(data_dir: Path):
    """The regression that matters: raw-bytes scanning must not lose matches.

    A naive detector reads the file as text and searches for a Swedish word.
    On ``source_records/`` that search finds nothing, because the text on disk
    is escape-encoded. After :func:`resolve_escapes` it must find the same
    thing ``json.load`` found.
    """
    needle = "röker"  # appears in mock notes
    hits = 0
    for path in sorted((data_dir / "source_records").glob("*.json")):
        data = read_json(path)
        from_json = needle in join_sections(data).casefold()
        naive = needle in path.read_text(encoding="utf-8").casefold()
        recovered = needle in resolve_escapes(
            path.read_text(encoding="utf-8")
        ).casefold()
        assert naive is False, (
            f"{path.name}: naive scan unexpectedly matched -- fixture assumption broken"
        )
        if from_json:
            hits += 1
            assert recovered, f"{path.name}: resolve_escapes lost a real match"
    assert hits > 0, "fixture never actually contained the needle"


def test_escape_resolved_and_plain_text_have_identical_similarity():
    """A byte-level detector would see zero similarity; ours must not."""
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.feature_extraction.text import TfidfVectorizer

    escaped = json.dumps(SWEDISH, ensure_ascii=True)[1:-1]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
    X = vec.fit_transform([resolve_escapes(escaped), SWEDISH])
    sim = cosine_similarity(X[0], X[1])[0, 0]
    assert sim == pytest.approx(1.0)


def test_no_escape_artefacts_inside_synthetic_text(data_dir: Path):
    hits = 0
    total = 0
    for path in sorted((data_dir / "synthetic_records").glob("*.json")):
        data = read_json(path)
        for _note, section in _iter_sections(data):
            total += 1
            if has_escape_artefact(str(section.get("content", ""))):
                hits += 1
    assert total > 0
    assert hits == 0, "the generator saw parsed JSON, not file bytes"


# --------------------------------------------------------------------------
# placeholders / censoring
# --------------------------------------------------------------------------


def test_placeholders_are_stripped():
    text = "Patienten <<<NAME>>> bor i <<<LOC>>> och har <<<NUMBER>>> i blodtryck."
    assert "<<<" in text
    assert "<<<" not in strip_placeholders(text)
    cleaned = normalize_text(text)
    assert "<<<" not in cleaned
    assert "patienten" in cleaned
    # the surrounding words survive
    assert "bor i" in cleaned


def test_censored_records_carry_placeholders_uncensored_do_not(data_dir: Path):
    def placeholder_count(sub: str) -> int:
        n = 0
        for path in sorted((data_dir / sub).glob("*.json")):
            data = read_json(path)
            for _note, section in _iter_sections(data):
                n += str(section.get("content", "")).count("<<<")
        return n

    censored = placeholder_count("source_records_censored")
    uncensored = placeholder_count("source_records")
    assert censored > 0, "expected censoring markers in the censored set"
    assert uncensored == 0, "uncensored set must be clean"


# --------------------------------------------------------------------------
# unicode + general properties
# --------------------------------------------------------------------------


def test_nfc_makes_composed_and_decomposed_identical():
    composed = "Åström"
    decomposed = unicodedata.normalize("NFD", composed)
    assert composed != decomposed
    assert normalize_text(composed) == normalize_text(decomposed)


def test_normalize_is_idempotent():
    once = normalize_text("Blodtryck 140/85\t Röker   ej…")
    assert normalize_text(once) == once


def test_normalize_casefolds_and_collapses():
    assert normalize_text("  RÖKER   JOR  ") == "röker jor"


def test_normalize_words_tokenises():
    words = normalize_words("Patienten har astma.")
    assert words == ["patienten", "har", "astma"]


def test_sections_by_heading_buckets_across_visits(data_dir: Path):
    data = read_json(sorted((data_dir / "synthetic_records").glob("*.json"))[0])
    buckets = sections_by_heading(data)
    assert buckets, "no headings found"
    for heading, body in buckets.items():
        assert isinstance(body, str) and body


# --------------------------------------------------------------------------


def _iter_sections(data: dict):
    for note in data.get("notes", []):
        for section in note.get("sections", []):
            yield note, section
