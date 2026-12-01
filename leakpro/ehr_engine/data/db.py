"""PostgreSQL system of record for the canonical model.

Storage grade: the dataclass contract in :mod: canonical is enforced again at
the storage layer, primary keys, NOT NULL, CHECK and foreign-key
constraints reject a malformed sample before the audit sees it, independent of
the Python validation that produced it.

Scope: this module stores and returns attack-visible canonical records.
Ground truth (data/lineage.py), lineage_pairs.parquet and the
environment probe read data_dir on the evaluation side and are unaffected
by source: postgres.

Order fidelity: each table carries a monotonic seq written in sample
order and reads are ordered by it, so a database-sourced sample reproduces the
JSON-sourced list and dict order. Candidate order feeds linkage
ranking, so order is part of the contract, not presentation.

Design decisions grounded in measurements of the simulation sample:

Identity is kind-scoped: every table keys on (kind, record_id, ...)
because the censored subset reuses all 450 mock record ids (measured:
mock and censored share their whole id namespace, censored is the same
cohort with redacted text). validate_dataset only enforces uniqueness
within one directory, i.e. within one kind.

Composite natural keys for children: note ids repeat across records and sections are only
unique inside their note.

No foreign key on note.author_id: CanonicalRecord.practitioner_for
documents authors as possibly "unnamed or unknown", a note may name an
author absent from the record's practitioner map. The constraint would
reject input the model accepts; an index covers the lookup instead.

Naive timestamps only: all sample datetimes are naive (measured; zero tz-aware). An aware datetime at load raises ValueError
rather than silently losing its offset.

Connection URL: LEAKPRO_DATABASE_URL, default
postgresql+psycopg2://leakpro@127.0.0.1:5432/ehr (local Docker container leakpro-pg, trust authentication on the loopback
interface).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    Connection,
    Date,
    DateTime,
    ForeignKeyConstraint,
    Index,
    Integer,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    func,
    select,
)
from sqlalchemy.dialects.postgresql import JSONB

from .canonical import CanonicalRecord, Diagnosis, Note, Patient, Practitioner, SchemaViolationError, Section

DEFAULT_URL = "postgresql+psycopg2://leakpro@127.0.0.1:5432/ehr"

METADATA = MetaData()

_RECORD_KEY = ["kind", "record_id"]

RECORD = Table(
    "record",
    METADATA,
    Column("kind", Text, primary_key=True),
    Column("record_id", Text, primary_key=True),
    Column("path", Text),
    Column("seq", BigInteger, nullable=False),
    CheckConstraint("kind IN ('synthetic', 'mock', 'censored')", name="ck_record_kind"),
    CheckConstraint("length(trim(record_id)) > 0", name="ck_record_id"),
    Index("ix_record_seq", "seq"),
)

PATIENT = Table(
    "patient",
    METADATA,
    Column("kind", Text, primary_key=True),
    Column("record_id", Text, primary_key=True),
    Column("patient_id", Text, nullable=False),
    Column("sex", Text),
    Column("age_years", Integer),
    Column("birth_date", Date),
    Column("attributes", JSONB, nullable=False),
    ForeignKeyConstraint(_RECORD_KEY, ["record.kind", "record.record_id"], name="fk_patient_record", ondelete="CASCADE"),
    # note and diagnosis hang off (kind, record_id, patient_id); the model
    # holds one patient per record (CanonicalRecord.patient).
    UniqueConstraint("kind", "record_id", "patient_id", name="uq_patient_identity"),
    CheckConstraint("length(trim(patient_id)) > 0", name="ck_patient_id"),
)

NOTE = Table(
    "note",
    METADATA,
    Column("kind", Text, primary_key=True),
    Column("record_id", Text, primary_key=True),
    Column("note_id", Text, primary_key=True),
    Column("patient_id", Text, nullable=False),
    # Intentionally no FK: canonical.practitioner_for accepts authors that are
    # absent from the record's practitioner map ("unnamed or unknown").
    Column("author_id", Text),
    Column("note_type", Text),
    Column("created_at", DateTime),
    Column("seq", BigInteger, nullable=False),
    ForeignKeyConstraint(
        ["kind", "record_id", "patient_id"],
        ["patient.kind", "patient.record_id", "patient.patient_id"],
        name="fk_note_patient",
        ondelete="CASCADE",
    ),
    CheckConstraint("length(trim(note_id)) > 0", name="ck_note_id"),
    Index("ix_note_seq", "seq"),
    Index("ix_note_author", "kind", "record_id", "author_id"),
)

PRACTITIONER = Table(
    "practitioner",
    METADATA,
    Column("kind", Text, primary_key=True),
    Column("record_id", Text, primary_key=True),
    Column("practitioner_id", Text, primary_key=True),
    Column("profession", Text),
    Column("display_name", Text),
    Column("seq", BigInteger, nullable=False),
    ForeignKeyConstraint(_RECORD_KEY, ["record.kind", "record.record_id"], name="fk_practitioner_record", ondelete="CASCADE"),
    CheckConstraint("length(trim(practitioner_id)) > 0", name="ck_practitioner_id"),
    Index("ix_practitioner_seq", "seq"),
)

DIAGNOSIS = Table(
    "diagnosis",
    METADATA,
    Column("kind", Text, primary_key=True),
    Column("record_id", Text, primary_key=True),
    Column("diagnosis_id", Text, primary_key=True),
    Column("patient_id", Text, nullable=False),
    Column("code", Text),
    Column("description", Text),
    Column("recorded_at", DateTime),
    Column("seq", BigInteger, nullable=False),
    ForeignKeyConstraint(
        ["kind", "record_id", "patient_id"],
        ["patient.kind", "patient.record_id", "patient.patient_id"],
        name="fk_diagnosis_patient",
        ondelete="CASCADE",
    ),
    CheckConstraint("length(trim(diagnosis_id)) > 0", name="ck_diagnosis_id"),
    Index("ix_diagnosis_seq", "seq"),
)

SECTION = Table(
    "section",
    METADATA,
    Column("kind", Text, primary_key=True),
    Column("record_id", Text, primary_key=True),
    Column("section_id", Text, primary_key=True),
    Column("note_id", Text, nullable=False),
    Column("heading", Text, nullable=False),
    Column("text", Text, nullable=False),
    Column("order", Integer, nullable=False),
    Column("seq", BigInteger, nullable=False),
    ForeignKeyConstraint(
        ["kind", "record_id", "note_id"],
        ["note.kind", "note.record_id", "note.note_id"],
        name="fk_section_note",
        ondelete="CASCADE",
    ),
    CheckConstraint("length(trim(section_id)) > 0", name="ck_section_id"),
    CheckConstraint('"order" >= 0', name="ck_section_order"),
    Index("ix_section_seq", "seq"),
)

# Parents before children; a load writes in this order.
INSERT_ORDER = (RECORD, PATIENT, PRACTITIONER, NOTE, DIAGNOSIS, SECTION)


def get_url() -> str:
    """Connection URL from LEAKPRO_DATABASE_URL, else the local default."""
    import os  # noqa: PLC0415

    return os.environ.get("LEAKPRO_DATABASE_URL", DEFAULT_URL)


@contextmanager
def session(*, write: bool = False) -> Iterator[Connection]:
    """Yield a live connection; write=True opens a committed transaction.

    The engine is disposed when the block exits, so a failed connection
    attempt leaves nothing to garbage-collect.
    """
    engine = create_engine(get_url(), future=True)
    try:
        with (engine.begin() if write else engine.connect()) as conn:
            yield conn
    finally:
        engine.dispose()


def init_schema(*, drop_first: bool = False) -> list[str]:
    """Create every table, optionally dropping existing ones first.

    Returns the table names in foreign-key order.
    """
    with session(write=True) as conn:
        if drop_first:
            METADATA.drop_all(conn)
        METADATA.create_all(conn)
    return [table.name for table in METADATA.sorted_tables]


def _require_naive(value: datetime | None, where: str) -> datetime | None:
    """Reject tz-aware datetimes: the schema stores naive timestamps."""
    if value is not None and value.tzinfo is not None:
        raise ValueError(f"{where}: tz-aware datetime {value!r} cannot enter the naive timestamp column")
    return value


def _append_identity_rows(
    rows: dict[Table, list[dict[str, Any]]], kind: str, record: CanonicalRecord
) -> None:
    """Rows for the record itself, its patient and its practitioners."""
    rows[RECORD].append(
        {
            "kind": kind,
            "record_id": record.record_id,
            "path": str(record.path) if record.path is not None else None,
        }
    )
    patient = record.patient
    rows[PATIENT].append(
        {
            "kind": kind,
            "record_id": record.record_id,
            "patient_id": patient.patient_id,
            "sex": patient.sex,
            "age_years": patient.age_years,
            "birth_date": patient.birth_date,
            "attributes": dict(patient.attributes),
        }
    )
    for practitioner in record.practitioners.values():
        rows[PRACTITIONER].append(
            {
                "kind": kind,
                "record_id": record.record_id,
                "practitioner_id": practitioner.practitioner_id,
                "profession": practitioner.profession,
                "display_name": practitioner.display_name,
            }
        )


def _append_clinical_rows(
    rows: dict[Table, list[dict[str, Any]]], kind: str, record: CanonicalRecord
) -> None:
    """Rows for one record's diagnoses, notes and sections."""
    seen_diagnosis: set[str] = set()
    for diagnosis in record.diagnoses:
        if diagnosis.diagnosis_id in seen_diagnosis:
            raise SchemaViolationError(f"{record.record_id}: duplicate diagnosis_id {diagnosis.diagnosis_id}")
        seen_diagnosis.add(diagnosis.diagnosis_id)
        rows[DIAGNOSIS].append(
            {
                "kind": kind,
                "record_id": record.record_id,
                "diagnosis_id": diagnosis.diagnosis_id,
                "patient_id": diagnosis.patient_id,
                "code": diagnosis.code,
                "description": diagnosis.description,
                "recorded_at": _require_naive(diagnosis.recorded_at, f"{diagnosis.diagnosis_id}.recorded_at"),
            }
        )
    for note in record.patient.notes:
        rows[NOTE].append(
            {
                "kind": kind,
                "record_id": record.record_id,
                "note_id": note.note_id,
                "patient_id": note.patient_id,
                "author_id": note.author_id,
                "note_type": note.note_type,
                "created_at": _require_naive(note.created_at, f"{note.note_id}.created_at"),
            }
        )
        for section in note.sections:
            rows[SECTION].append(
                {
                    "kind": kind,
                    "record_id": record.record_id,
                    "section_id": section.section_id,
                    "note_id": section.note_id,
                    "heading": section.heading,
                    "text": section.text,
                    "order": section.order,
                }
            )


def _build_rows(sample: dict[str, list[CanonicalRecord]]) -> dict[Table, list[dict[str, Any]]]:
    """Flatten canonical records into per-table row dicts (validating first)."""
    rows: dict[Table, list[dict[str, Any]]] = {table: [] for table in INSERT_ORDER}
    if not sample:
        raise ValueError("nothing to load: sample is empty")
    for kind, records in sample.items():
        for record in records:
            _append_identity_rows(rows, kind, record)
            _append_clinical_rows(rows, kind, record)
    for table in INSERT_ORDER:
        for position, row in enumerate(rows[table]):
            row["seq"] = position
    return rows


def write_sample(sample: dict[str, list[CanonicalRecord]]) -> dict[str, int]:
    """Replace the database contents with sample; return rows written.

    Practitioner rows appear in first-appearance order inside each record;
    the stored values are the last the adapter wrote, matching the dict the
    canonical record exposes.
    """
    rows = _build_rows(sample)
    with session(write=True) as conn:
        conn.execute(delete(RECORD))
        for table in INSERT_ORDER:
            conn.execute(table.insert(), rows[table])
    return {table.name: len(rows[table]) for table in INSERT_ORDER}


def read_sample() -> dict[str, list[CanonicalRecord]]:
    """Reconstruct the sample from the database, in written order."""
    with session() as conn:
        record_rows = conn.execute(select(RECORD).order_by(RECORD.c.seq)).mappings().all()
        if not record_rows:
            raise FileNotFoundError("database holds no records; run `leakpro-ehr load-db` first")
        patient_rows = conn.execute(select(PATIENT)).mappings().all()
        practitioner_rows = conn.execute(select(PRACTITIONER).order_by(PRACTITIONER.c.seq)).mappings().all()
        note_rows = conn.execute(select(NOTE).order_by(NOTE.c.seq)).mappings().all()
        diagnosis_rows = conn.execute(select(DIAGNOSIS).order_by(DIAGNOSIS.c.seq)).mappings().all()
        section_rows = conn.execute(select(SECTION).order_by(SECTION.c.seq)).mappings().all()

    patients = {(row["kind"], row["record_id"]): row for row in patient_rows}
    practitioners: dict[tuple[str, str], dict[str, Practitioner]] = {}
    notes: dict[tuple[str, str], list[Note]] = {}
    diagnoses: dict[tuple[str, str], list[Diagnosis]] = {}
    sections: dict[tuple[str, str, str], list[Section]] = {}
    for row in practitioner_rows:
        practitioners.setdefault((row["kind"], row["record_id"]), {})[row["practitioner_id"]] = Practitioner(
            practitioner_id=row["practitioner_id"],
            profession=row["profession"],
            display_name=row["display_name"],
        )
    for row in section_rows:
        sections.setdefault((row["kind"], row["record_id"], row["note_id"]), []).append(
            Section(
                section_id=row["section_id"],
                note_id=row["note_id"],
                heading=row["heading"],
                text=row["text"],
                order=row["order"],
            )
        )
    for row in note_rows:
        notes.setdefault((row["kind"], row["record_id"]), []).append(
            Note(
                note_id=row["note_id"],
                patient_id=row["patient_id"],
                author_id=row["author_id"],
                note_type=row["note_type"],
                created_at=row["created_at"],
                sections=tuple(sections.get((row["kind"], row["record_id"], row["note_id"]), ())),
            )
        )
    for row in diagnosis_rows:
        diagnoses.setdefault((row["kind"], row["record_id"]), []).append(
            Diagnosis(
                diagnosis_id=row["diagnosis_id"],
                patient_id=row["patient_id"],
                code=row["code"],
                description=row["description"],
                recorded_at=row["recorded_at"],
            )
        )

    sample: dict[str, list[CanonicalRecord]] = {}
    for row in record_rows:
        key = (row["kind"], row["record_id"])
        patient_row = patients[key]
        patient = Patient(
            patient_id=patient_row["patient_id"],
            sex=patient_row["sex"],
            age_years=patient_row["age_years"],
            birth_date=patient_row["birth_date"],
            notes=tuple(notes.get(key, ())),
            diagnoses=tuple(diagnoses.get(key, ())),
            attributes=dict(patient_row["attributes"] or {}),
        )
        record = CanonicalRecord(
            record_id=row["record_id"],
            kind=row["kind"],
            patient=patient,
            practitioners=practitioners.get(key, {}),
            path=Path(row["path"]) if row["path"] else None,
        )
        sample.setdefault(row["kind"], []).append(record)
    return sample


def table_counts() -> dict[str, int]:
    """Row count per table."""
    with session() as conn:
        return {
            table.name: conn.execute(select(func.count()).select_from(table)).scalar_one()
            for table in METADATA.sorted_tables
        }


def fk_edges() -> list[tuple[str, str]]:
    """Foreign-key edges as ``(child_table, parent_table)``, deduplicated."""
    edges = {
        (table.name, str(fk.column.table.name)) for table in METADATA.sorted_tables for fk in table.foreign_keys
    }
    return sorted(edges)


def schema_stats() -> dict[str, Any]:
    """Table list, root tables, FK edges and tree depth, the p11-style stats."""
    tables = sorted(METADATA.tables)
    edges = fk_edges()
    parents: dict[str, list[str]] = {}
    for child, parent in edges:
        parents.setdefault(child, []).append(parent)
    roots = [name for name in tables if name not in parents]
    depth = max(_chain_depth(name, parents, {}) for name in tables)
    return {"tables": tables, "roots": roots, "edges": edges, "depth": depth}


def _chain_depth(table: str, parents: Mapping[str, list[str]], memo: dict[str, int]) -> int:
    """Node count of the longest parent chain from table upward."""
    if table in memo:
        return memo[table]
    memo[table] = 1 + max((_chain_depth(parent, parents, memo) for parent in parents.get(table, [])), default=0)
    return memo[table]
