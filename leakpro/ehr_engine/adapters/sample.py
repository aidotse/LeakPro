"""Adapter for the simulation EHR sample.

Handles both record shapes in one place, this is the divergence the attack
code used to patch over with profile.get(...) or data.get(...):

mock: (``source_records/``): personal_information at top level, no
patient_profile wrapper, no staff_by_profession.

synthetic: (``synthetic_records/``): everything demographic nested under
patient_profile, plus staff_by_profession and six export-timer fields.

Both are normalized onto the same canonical entities here, so nothing
downstream has to branch on record kind.

Two shapes are absent from the source and therefore synthesised:

section ids: mock sections carry only heading / content; synthetic
sections carry idx and a parent_id that points at their note, not
at themselves. Section identity is derived as <note_id>#<position>.

age: mock stores "67 years" as a string; parsed to an int.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from leakpro.ehr_engine.data.canonical import (
    CanonicalRecord,
    Diagnosis,
    Note,
    Patient,
    Practitioner,
    Section,
    parse_age,
    parse_date,
    parse_datetime,
    validate_dataset,
)
from leakpro.ehr_engine.data.loader import _list_json, read_json

from .base import SchemaSpec, strip_fields

BRIDGE_FILENAME = "profile_id_to_source_ehr_id.json"

SPEC = SchemaSpec(
    name="ehr_sample",
    lineage_paths=frozenset(
        {
            "main_story_source_ehrs",
            "patient_profile.parent_patient_keys",
            "notes[].original_note_ids",
            "notes[].sections[].original_section_ids",
            "notes[].sections[].author_inspiration_section_ids",
            "staff_by_profession.*[].parent_staff_keys",
        }
    ),
    harness_paths=frozenset(
        {
            "created_at",
            "source_patient_index",
            "notes[].processed",
            "notes[].failed",
            "notes[].error_message",
            "notes[].processing_time_seconds",
            "notes[].prompting_time_seconds",
            "notes[].retrieval_time_seconds",
            "staff_by_profession.*[].staff_to_ehr_index",
            "staff_by_profession.*[].personal_information.age",
            "staff_by_profession.*[].personal_information.sex",
        }
    ),
    identity_paths=frozenset(
        {
            # synthetic side (nested profile)
            "record_id",
            "patient_profile.profile_id",
            "notes[].note_id",
            "notes[].sections[].parent_id",
        }
    ),
    suspect_pattern=re.compile(
        r"""^(
              parent_.*
            | original_.*
            | .*_source_.*
            | .*inspiration.*
        )$""",
        re.VERBOSE | re.IGNORECASE,
    ),
    suspect_allowlist=frozenset({"notes[].sections[].parent_id"}),
)

def _personal_information(raw: dict) -> dict:
    """Mock keeps this at top level; synthetic nests it under patient_profile."""
    nested = (raw.get("patient_profile") or {}).get("personal_information")
    if isinstance(nested, dict) and nested:
        return nested
    top = raw.get("personal_information")
    return top if isinstance(top, dict) else {}


def _profile(raw: dict) -> dict:
    profile = raw.get("patient_profile")
    return profile if isinstance(profile, dict) else {}


def _practitioner_id(profession: object, name: object) -> str | None:
    prof = str(profession or "").strip()
    who = str(name or "").strip()
    if not prof and not who:
        return None
    return f"{prof.lower()}|{who.lower()}"


def _sections_for(note_id: str, raw_note: dict) -> tuple[Section, ...]:
    out: list[Section] = []
    for position, raw_section in enumerate(raw_note.get("sections") or []):
        if not isinstance(raw_section, dict):
            continue
        heading = str(raw_section.get("heading") or "")
        text = str(raw_section.get("content") or "")
        out.append(
            Section(
                section_id=f"{note_id}#{position}",
                note_id=note_id,
                heading=heading,
                text=text,
                order=position,
            )
        )
    return tuple(out)


def _diagnoses(patient_id: str, profile: dict) -> tuple[Diagnosis, ...]:
    chronic = profile.get("chronic_diseases")
    if not isinstance(chronic, list):
        return ()
    out: list[Diagnosis] = []
    for index, entry in enumerate(chronic):
        if not isinstance(entry, dict):
            continue
        code = entry.get("icd")
        description = entry.get("name")
        if code is None and description is None:
            continue
        out.append(
            Diagnosis(
                diagnosis_id=f"{patient_id}#dx{index}",
                patient_id=patient_id,
                code=str(code) if code is not None else None,
                description=str(description) if description is not None else None,
            )
        )
    return tuple(out)


def _promote(raw: dict, kind: str, path: Path) -> CanonicalRecord:
    record_id = str(raw.get("record_id") or path.stem)
    personal = _personal_information(raw)
    profile = _profile(raw)

    age = parse_age(personal.get("age"))
    sex = personal.get("sex")
    sex_text = str(sex).strip() if sex is not None else None

    notes: list[Note] = []
    practitioners: dict[str, Practitioner] = {}
    for raw_note in raw.get("notes") or []:
        if not isinstance(raw_note, dict):
            continue
        note_id = str(raw_note.get("note_id") or f"{record_id}#note{len(notes)}")
        author_id = _practitioner_id(
            raw_note.get("author_profession"), raw_note.get("author_name")
        )
        if author_id is not None:
            practitioners[author_id] = Practitioner(
                practitioner_id=author_id,
                profession=str(raw_note.get("author_profession") or "") or None,
                display_name=str(raw_note.get("author_name") or "") or None,
            )
        notes.append(
            Note(
                note_id=note_id,
                patient_id=record_id,
                author_id=author_id,
                note_type=str(raw_note.get("note_type") or "") or None,
                created_at=parse_datetime(raw_note.get("created_at")),
                sections=_sections_for(note_id, raw_note),
            )
        )

    attributes: dict[str, Any] = {}
    for key, value in profile.items():
        if key in {"personal_information", "chronic_diseases", "profile_id"}:
            continue
        attributes[key] = value
    for key in ("first_name", "last_name"):
        if key in personal:
            attributes[key] = personal[key]

    patient = Patient(
        patient_id=record_id,
        sex=sex_text,
        age_years=age,
        birth_date=parse_date(personal.get("birthday")),
        notes=tuple(notes),
        diagnoses=_diagnoses(record_id, profile),
        attributes=attributes,
    )
    return CanonicalRecord(
        record_id=record_id,
        kind=kind,
        patient=patient,
        practitioners=practitioners,
        path=path,
    )


class SampleAdapter:
    """Loads the simulation JSON sample onto the canonical model."""

    spec = SPEC

    def load(self, location: Path) -> list[CanonicalRecord]:
        """Read every JSON file under location into a canonical record (lineage stripped)."""
        location = Path(location)
        records: list[CanonicalRecord] = []
        for path in _list_json(location):
            raw = read_json(path)
            if not isinstance(raw, dict):
                raise TypeError(f"{path.name}: expected a JSON object")
            stripped, _ = strip_fields(
                raw, self.spec, classes=("lineage", "harness")
            )
            records.append(_promote(stripped, self._kind(location), path))
        validate_dataset(records, context=location.name)
        return records

    @staticmethod
    def _kind(directory: Path) -> str:
        return {
            "synthetic_records": "synthetic",
            "source_records": "mock",
            "source_records_censored": "censored",
        }.get(directory.name, directory.name)


def load_sample(data_dir: Path) -> dict[str, list[CanonicalRecord]]:
    """Load whichever of the known subdirectories exist."""
    data_dir = Path(data_dir)
    adapter = SampleAdapter()
    out: dict[str, list[CanonicalRecord]] = {}
    for sub in ("synthetic_records", "source_records", "source_records_censored"):
        directory = data_dir / sub
        if directory.is_dir():
            out[adapter._kind(directory)] = adapter.load(directory)
    if not out:
        raise FileNotFoundError(f"no known record directories under {data_dir}")
    return out
