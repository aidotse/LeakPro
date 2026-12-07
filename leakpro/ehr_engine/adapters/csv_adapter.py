"""Adapter for flat relational CSV.

This is the generality check. It shares no code path with :mod: .sample: a
different on-disk shape, different field names and its own
:class: leakpro.ehr_engine.adapters.base.SchemaSpec. If the same attacks run unchanged
against records loaded through this adapter, the canonical model is a real
contract rather than a restatement of one sample's JSON nesting.

Expected layout -- one table per entity, foreign keys as plain columns::

    patient.csv      patient_id, sex, age_years, birth_date
    note.csv         note_id, patient_id, author_id, note_type, created_at
    section.csv      section_id, note_id, heading, text, order
    practitioner.csv practitioner_id, profession, display_name      (optional)
    diagnosis.csv    diagnosis_id, patient_id, code, description    (optional)

Lineage columns are stripped the same way as in the JSON sample: any column
matching the conservative parent_* / original_* / *_source_* /
*inspiration* sweep is removed and a survivor aborts the load. A source
that names its answer key differently can pass lineage_columns explicitly.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from leakpro.ehr_engine.data.canonical import (
    CanonicalRecord,
    Diagnosis,
    Note,
    Patient,
    Practitioner,
    Section,
    parse_date,
    parse_datetime,
    validate_dataset,
)
from leakpro.ehr_engine.data.strip import LineageLeakError

from .base import SchemaSpec, classify_path

SUSPECT_RE = re.compile(
    r"""^(
          parent_.*
        | original_.*
        | .*_source_.*
        | .*inspiration.*
    )$""",
    re.VERBOSE | re.IGNORECASE,
)

REQUIRED = ("patient.csv", "note.csv", "section.csv")
OPTIONAL = ("practitioner.csv", "diagnosis.csv")


def build_spec(lineage_columns: Iterable[str] = ()) -> SchemaSpec:
    """A spec for one CSV source, with caller-declared lineage columns added."""
    return SchemaSpec(
        name="csv",
        lineage_paths=frozenset(str(c) for c in lineage_columns),
        identity_paths=frozenset(
            {"patient_id", "note_id", "section_id", "practitioner_id", "diagnosis_id"}
        ),
        suspect_pattern=SUSPECT_RE,
    )


def _read_table(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def _blank(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _int_or_none(value: object) -> int | None:
    text = _blank(value)
    if text is None:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


class CsvAdapter:
    """Loads a flat relational CSV directory onto the canonical model."""

    def __init__(self, lineage_columns: Iterable[str] = ()) -> None:
        self.spec = build_spec(lineage_columns)

    def load(self, location: Path) -> list[CanonicalRecord]: # noqa: C901
        """Read the five CSV tables under ``location`` into canonical records."""
        location = Path(location)
        for required in REQUIRED:
            if not (location / required).is_file():
                raise FileNotFoundError(f"{location}: missing {required}")

        patients = self._clean(location / "patient.csv")
        notes = self._clean(location / "note.csv")
        sections = self._clean(location / "section.csv")
        practitioners = self._clean(location / "practitioner.csv")
        diagnoses = self._clean(location / "diagnosis.csv")

        pract_by_id = {
            str(row["practitioner_id"]): Practitioner(
                practitioner_id=str(row["practitioner_id"]),
                profession=_blank(row.get("profession")),
                display_name=_blank(row.get("display_name")),
            )
            for row in practitioners
            if _blank(row.get("practitioner_id"))
        }

        sections_by_note: dict[str, list[Section]] = {}
        for row in sections:
            note_id = _blank(row.get("note_id"))
            section_id = _blank(row.get("section_id"))
            if not note_id or not section_id:
                continue
            sections_by_note.setdefault(note_id, []).append(
                Section(
                    section_id=section_id,
                    note_id=note_id,
                    heading=str(row.get("heading") or ""),
                    text=str(row.get("text") or ""),
                    order=_int_or_none(row.get("order")) or 0,
                )
            )
        for group in sections_by_note.values():
            group.sort(key=lambda s: s.order)

        # Journal order is load-bearing: Patient.text is a concatenation in
        # note order and UUIDs do not sort chronologically. An explicit
        # note_order column pins it; absent that, CSV row order is kept.
        staged: dict[str, list[tuple[int, int, Note]]] = {}
        for position, row in enumerate(notes):
            patient_id = _blank(row.get("patient_id"))
            note_id = _blank(row.get("note_id"))
            if not patient_id or not note_id:
                continue
            staged.setdefault(patient_id, []).append(
                (
                    _int_or_none(row.get("note_order")) if row.get("note_order") not in (None, "") else position,
                    position,
                    Note(
                        note_id=note_id,
                        patient_id=patient_id,
                        author_id=_blank(row.get("author_id")),
                        note_type=_blank(row.get("note_type")),
                        created_at=parse_datetime(row.get("created_at")),
                        sections=tuple(sections_by_note.get(note_id, [])),
                    ),
                )
            )
        notes_by_patient: dict[str, list[Note]] = {
            patient: [note for _, _, note in sorted(group, key=lambda t: (t[0], t[1]))]
            for patient, group in staged.items()
        }

        dx_by_patient: dict[str, list[Diagnosis]] = {}
        for row in diagnoses:
            patient_id = _blank(row.get("patient_id"))
            diagnosis_id = _blank(row.get("diagnosis_id"))
            if not patient_id or not diagnosis_id:
                continue
            dx_by_patient.setdefault(patient_id, []).append(
                Diagnosis(
                    diagnosis_id=diagnosis_id,
                    patient_id=patient_id,
                    code=_blank(row.get("code")),
                    description=_blank(row.get("description")),
                )
            )

        records: list[CanonicalRecord] = []
        for row in patients:
            patient_id = _blank(row.get("patient_id"))
            if not patient_id:
                continue
            patient_notes = notes_by_patient.get(patient_id, [])
            # Only the practitioners who actually authored this subject's notes.
            # The full table stays available on the adapter for cross-record
            # queries, but a record's own practitioner set must mean "authors
            # of my notes" or the two adapters disagree.
            authors = {
                n.author_id for n in patient_notes if n.author_id is not None
            }
            records.append(
                CanonicalRecord(
                    record_id=patient_id,
                    kind=location.name,
                    patient=Patient(
                        patient_id=patient_id,
                        sex=_blank(row.get("sex")),
                        age_years=_int_or_none(row.get("age_years")),
                        birth_date=parse_date(row.get("birth_date")),
                        notes=tuple(patient_notes),
                        diagnoses=tuple(dx_by_patient.get(patient_id, [])),
                    ),
                    practitioners={
                        pid: pract_by_id[pid]
                        for pid in authors
                        if pid in pract_by_id
                    },
                    path=location,
                )
            )
        validate_dataset(records, context=location.name)
        return records

    def _clean(self, path: Path) -> list[dict[str, str]]:
        """Read a table, dropping declared and pattern-matched lineage columns.

        Hard-fails if a lineage column is still reachable after removal, which
        cannot happen today but is the property we want to hold for a source
        whose naming we have not seen.
        """
        if not path.is_file():
            return []
        rows = _read_table(path)
        spec = self.spec
        if not rows:
            return rows
        for row in rows:
            for key in list(row.keys()):
                if classify_path(key, spec) == "lineage":
                    del row[key]
        survivors = {
            key
            for row in rows
            for key in row
            if classify_path(key, spec) == "lineage"
        }
        if survivors:
            raise LineageLeakError(
                f"{path.name}: lineage column(s) survived stripping: "
                f"{sorted(survivors)}"
            )
        return rows


def write_sample(
    records: list[CanonicalRecord],
    location: Path,
) -> None:
    """Export canonical records to the flat CSV layout.

    Useful both for fixtures and for handing a client a readable copy of what
    the framework actually consumed.
    """
    location = Path(location)
    location.mkdir(parents=True, exist_ok=True)

    patients: list[dict[str, Any]] = []
    notes: list[dict[str, Any]] = []
    sections: list[dict[str, Any]] = []
    practitioners: dict[str, dict[str, Any]] = {}
    diagnoses: list[dict[str, Any]] = []

    for record in records:
        p = record.patient
        patients.append(
            {
                "patient_id": record.record_id,
                "sex": p.sex or "",
                "age_years": "" if p.age_years is None else p.age_years,
                "birth_date": p.birth_date.isoformat() if p.birth_date else "",
            }
        )
        for practitioner in record.practitioners.values():
            practitioners[practitioner.practitioner_id] = {
                "practitioner_id": practitioner.practitioner_id,
                "profession": practitioner.profession or "",
                "display_name": practitioner.display_name or "",
            }
        for note_order, note in enumerate(p.notes):
            notes.append(
                {
                    "note_id": note.note_id,
                    "patient_id": note.patient_id,
                    "note_order": note_order,
                    "author_id": note.author_id or "",
                    "note_type": note.note_type or "",
                    "created_at": note.created_at.isoformat() if note.created_at else "",
                }
            )
            for section in note.sections:
                sections.append(
                    {
                        "section_id": section.section_id,
                        "note_id": section.note_id,
                        "heading": section.heading,
                        "text": section.text,
                        "order": section.order,
                    }
                )
        for diagnosis in p.diagnoses:
            diagnoses.append(
                {
                    "diagnosis_id": diagnosis.diagnosis_id,
                    "patient_id": diagnosis.patient_id,
                    "code": diagnosis.code or "",
                    "description": diagnosis.description or "",
                }
            )

    _write(location / "patient.csv", patients)
    _write(location / "note.csv", notes)
    _write(location / "section.csv", sections)
    _write(
        location / "practitioner.csv",
        list(practitioners.values()),
    )
    _write(location / "diagnosis.csv", diagnoses)


def _write(path: Path, rows: list[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
