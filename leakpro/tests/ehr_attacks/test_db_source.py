"""PostgreSQL system of record: round-trip equivalence and constraint proof.

These integration tests run only when ``LEAKPRO_TEST_DATABASE_URL`` explicitly
names a dedicated disposable database. They never connect to or modify the
ordinary audit database by default. The full-sample round-trip also needs the
external simulation sample supplied through ``LEAKPRO_EHR_DATA_DIR``.
"""

from __future__ import annotations

import os
from collections.abc import Generator
from datetime import datetime, timezone

import pytest

pytest.importorskip("sqlalchemy", reason="project database dependencies are not installed")

from sqlalchemy.exc import IntegrityError  # noqa: E402

from leakpro.ehr_engine.data import db  # noqa: E402
from leakpro.ehr_engine.data.canonical import CanonicalRecord, Note, Patient  # noqa: E402
from leakpro.ehr_engine.data.loader import counts, load_sample  # noqa: E402
from leakpro.ehr_engine.paths import default_data_dir  # noqa: E402

TEST_URL = os.environ.get("LEAKPRO_TEST_DATABASE_URL")
_TEST_DB_NAME = TEST_URL.rstrip("/").rsplit("/", 1)[-1].split("?", 1)[0] if TEST_URL else ""
_SAFE_TEST_DATABASE = bool(
    TEST_URL
    and _TEST_DB_NAME.endswith("_test")
    and TEST_URL != os.environ.get("LEAKPRO_DATABASE_URL")
)
pytestmark = pytest.mark.skipif(
    not _SAFE_TEST_DATABASE,
    reason=(
        "set LEAKPRO_TEST_DATABASE_URL to a dedicated database whose name ends in "
        "_test, and keep it distinct from LEAKPRO_DATABASE_URL"
    ),
)


@pytest.fixture(scope="module", autouse=True)
def test_database() -> Generator[None, None, None]:
    """Point db.py at an explicitly selected disposable test database."""
    previous = os.environ.get("LEAKPRO_DATABASE_URL")
    assert TEST_URL is not None
    os.environ["LEAKPRO_DATABASE_URL"] = TEST_URL
    try:
        db.init_schema(drop_first=True)
        yield
    finally:
        try:
            with db.session(write=True) as conn:
                db.METADATA.drop_all(conn)
        finally:
            if previous is None:
                os.environ.pop("LEAKPRO_DATABASE_URL", None)
            else:
                os.environ["LEAKPRO_DATABASE_URL"] = previous


@pytest.fixture(scope="module")
def source_sample_dir():
    """Use the external sample when supplied; otherwise skip the data round-trip."""
    try:
        return default_data_dir()
    except FileNotFoundError:
        pytest.skip("external EHR sample not supplied; set LEAKPRO_EHR_DATA_DIR")


def test_db_round_trip_matches_json_sample(source_sample_dir) -> None:
    """Write the full sample, read it back, and require deep equality."""
    sample = load_sample(source_sample_dir)
    db.init_schema(drop_first=True)
    written = db.write_sample(sample)
    round_trip = db.read_sample()

    assert list(round_trip) == list(sample)
    for kind in sample:
        original, restored = sample[kind], round_trip[kind]
        assert len(original) == len(restored)
        for expected, actual in zip(original, restored):
            assert expected == actual
            assert list(expected.practitioners) == list(actual.practitioners)
    assert counts(round_trip) == counts(sample)

    expected_rows = {
        "record": sum(len(records) for records in sample.values()),
        "patient": sum(len(records) for records in sample.values()),
        "practitioner": sum(len(r.practitioners) for records in sample.values() for r in records),
        "note": sum(r.n_notes for records in sample.values() for r in records),
        "diagnosis": sum(len(r.diagnoses) for records in sample.values() for r in records),
        "section": sum(r.n_sections for records in sample.values() for r in records),
    }
    assert db.table_counts() == expected_rows
    assert written == expected_rows


def test_fk_enforcement_and_unknown_author_contract() -> None:
    """Reject an orphan note; accept a note whose author is not a practitioner."""
    db.init_schema(drop_first=True)
    with db.session(write=True) as conn:
        conn.execute(
            db.RECORD.insert(),
            [{"kind": "mock", "record_id": "r1", "path": None, "seq": 0}],
        )
        conn.execute(
            db.PATIENT.insert(),
            [
                {
                    "kind": "mock",
                    "record_id": "r1",
                    "patient_id": "r1",
                    "attributes": {},
                    "sex": None,
                    "age_years": None,
                    "birth_date": None,
                }
            ],
        )
        # The model accepts an author that is absent from the practitioner
        # map (canonical.practitioner_for), so the schema must too.
        conn.execute(
            db.NOTE.insert(),
            [{"kind": "mock", "record_id": "r1", "note_id": "n1", "patient_id": "r1", "author_id": "ghost|author", "seq": 1}],
        )

    with pytest.raises(IntegrityError), db.session(write=True) as conn:
        conn.execute(
            db.NOTE.insert(),
            [{"kind": "mock", "record_id": "missing", "note_id": "n1", "patient_id": "missing", "seq": 2}],
        )


def test_aware_datetime_rejected_before_connecting() -> None:
    """Reject a tz-aware timestamp before any connection is opened."""
    record = CanonicalRecord(
        record_id="tz",
        kind="mock",
        patient=Patient(
            patient_id="tz",
            notes=(Note(note_id="n1", patient_id="tz", created_at=datetime(2020, 1, 1, 12, 0, tzinfo=timezone.utc)),),
        ),
    )
    with pytest.raises(ValueError, match="tz-aware"):
        db.write_sample({"mock": [record]})


def test_schema_stats_shape() -> None:
    """Pin schema stats: six sorted tables, one root, depth 4, five FK edges."""
    stats = db.schema_stats()
    assert stats["tables"] == ["diagnosis", "note", "patient", "practitioner", "record", "section"]
    assert stats["roots"] == ["record"]
    assert stats["depth"] == 4
    assert stats["edges"] == [
        ("diagnosis", "patient"),
        ("note", "patient"),
        ("patient", "record"),
        ("practitioner", "record"),
        ("section", "note"),
    ]
