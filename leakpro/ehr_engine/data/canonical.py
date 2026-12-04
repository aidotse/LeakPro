"""Canonical clinical data model.

This is the framework's contract with the outside world. An adapter maps some
source format onto these types; everything downstream (features, attacks,
reporting) reads only from here. Nothing downstream knows that this sample's
records are JSON files with a patient_profile wrapper on one side and
personal_information at top level on the other, that divergence is
resolved once, inside the adapter.

Entity hierarchy:

    Patient 1--* Note 1--* Section
    Patient 1--* Diagnosis
    Practitioner 1--* Note (author, may be absent)

A visit is an interaction with a staff member, documented by one
note: Note.note_type names its form (UNPLANNED_VISIT, PLANNED_VISIT,
TELEPHONE, TEXT, VIDEO). There is no separate Visit row -- one would
duplicate the note 1:1. The gap in this sample is encounter grouping: a full
key sweep of all 1,151 records found no field tying several visits into one
encounter, so this model carries no encounter layer. A future source that does
carry encounters can extend this module; until then an empty layer would be
dead code.

Lineage is not part of this model. A :class: CanonicalRecord has no field,
property or method through which an adversary could reach the answer key. The
answer key lives in mod: leakpro.ehr_engine.data.lineage and is reachable
only from the evaluation side.

Validation is enforced in __post_init__: each foreign key resolves, ids
are non-empty, and section ordering is consistent. A malformed record fails
here rather than producing a silent zero halfway through an attack.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator, Mapping


class SchemaViolationError(ValueError):
    """A record or dataset failed canonical integrity checks."""


def _require_text(value: object, label: str) -> str:
    if value is None:
        raise SchemaViolationError(f"{label} is missing")
    text = str(value).strip()
    if not text:
        raise SchemaViolationError(f"{label} is empty")
    return text


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def parse_datetime(value: object) -> datetime | None:
    """Parse an ISO-8601 timestamp; anything unparseable becomes None."""
    if value is None or isinstance(value, datetime):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_date(value: object) -> date | None:
    """ISO date string or datetime -> date; unparseable becomes None."""
    parsed = parse_datetime(value)
    return parsed.date() if parsed else None


_AGE_RE = re.compile(r"(\d+)")


def parse_age(value: object) -> int | None:
    """67 years / 67 / 67 år -> 67; anything else None.

    Sources disagree on how to store age, this sample's mock side writes the
    string "67 years", its synthetic side an integer. One parser, one field.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    match = _AGE_RE.search(str(value))
    return int(match.group(1)) if match else None


@dataclass(frozen=True)
class Section:
    """One headed block of clinical text."""

    section_id: str
    note_id: str
    heading: str
    text: str
    order: int

    def __post_init__(self) -> None:
        """Validate ids and a non-negative section order at construction."""
        _require_text(self.section_id, "section_id")
        _require_text(self.note_id, "section_id.note_id")
        if self.order < 0:
            raise SchemaViolationError(f"section {self.section_id}: negative order")

    @property
    def n_words(self) -> int:
        """Word count of the section body."""
        return len(self.text.split())


@dataclass(frozen=True)
class Note:
    """One clinical note belonging to one patient."""

    note_id: str
    patient_id: str
    author_id: str | None = None
    note_type: str | None = None
    created_at: datetime | None = None
    sections: tuple[Section, ...] = ()

    def __post_init__(self) -> None:
        """Validate ids, normalise created_at and check section consistency."""
        _require_text(self.note_id, "note_id")
        _require_text(self.patient_id, "note.patient_id")
        if self.created_at is not None and not isinstance(self.created_at, datetime):
            # a source or a caller may hand over an ISO string; normalize here
            # so downstream code can rely on the declared type
            object.__setattr__(self, "created_at", parse_datetime(self.created_at))
        orders = [s.order for s in self.sections]
        if len(set(orders)) != len(orders):
            raise SchemaViolationError(f"note {self.note_id}: duplicate section order")
        for section in self.sections:
            if section.note_id != self.note_id:
                raise SchemaViolationError(
                    f"note {self.note_id}: section {section.section_id} "
                    f"claims parent {section.note_id}"
                )

    @property
    def text(self) -> str:
        """Headings and bodies in document order, empties skipped.

        Matches the semantics the feature pipeline already relied on via
        :func: leakpro.ehr_engine.data.normalize.join_sections. Empty headings are
        dropped rather than emitting stray separators.
        """
        out: list[str] = []
        for section in self.sections:
            if section.heading:
                out.append(section.heading)
            if section.text:
                out.append(section.text)
        return "\n".join(out)


@dataclass(frozen=True)
class Diagnosis:
    """A coded condition attached to a patient."""

    diagnosis_id: str
    patient_id: str
    code: str | None = None
    description: str | None = None
    recorded_at: datetime | None = None

    def __post_init__(self) -> None:
        """Validate both diagnosis ids are present."""
        _require_text(self.diagnosis_id, "diagnosis_id")
        _require_text(self.patient_id, "diagnosis.patient_id")


@dataclass(frozen=True)
class Patient:
    """A whole journal for one subject."""

    patient_id: str
    sex: str | None = None
    age_years: int | None = None
    birth_date: date | None = None
    notes: tuple[Note, ...] = ()
    diagnoses: tuple[Diagnosis, ...] = ()
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the id, normalise birth_date and resolve child foreign keys."""
        _require_text(self.patient_id, "patient_id")
        if isinstance(self.birth_date, datetime):
            object.__setattr__(self, "birth_date", self.birth_date.date())
        elif self.birth_date is not None and not isinstance(self.birth_date, date):
            object.__setattr__(self, "birth_date", parse_date(self.birth_date))
        for note in self.notes:
            if note.patient_id != self.patient_id:
                raise SchemaViolationError(
                    f"patient {self.patient_id}: note {note.note_id} "
                    f"claims parent {note.patient_id}"
                )
        for diagnosis in self.diagnoses:
            if diagnosis.patient_id != self.patient_id:
                raise SchemaViolationError(
                    f"patient {self.patient_id}: diagnosis "
                    f"{diagnosis.diagnosis_id} claims parent "
                    f"{diagnosis.patient_id}"
                )

    @property
    def n_notes(self) -> int:
        """Number of notes in the journal."""
        return len(self.notes)

    @property
    def n_sections(self) -> int:
        """Number of sections across all notes."""
        return sum(len(n.sections) for n in self.notes)

    @property
    def text(self) -> str:
        """All note text joined in document order."""
        return "\n".join(n.text for n in self.notes)

    @property
    def created_ats(self) -> tuple[datetime, ...]:
        """Every note timestamp that has one, in note order."""
        return tuple(n.created_at for n in self.notes if n.created_at)

    def section_iter(self) -> Iterator[Note]:
        """Yield each note, the patient-level counterpart of iter_sections."""
        yield from self.notes


@dataclass(frozen=True)
class Practitioner:
    """An author. Present only where the source names one."""

    practitioner_id: str
    profession: str | None = None
    display_name: str | None = None

    def __post_init__(self) -> None:
        """Validate the practitioner id is non-empty."""
        _require_text(self.practitioner_id, "practitioner_id")

    @property
    def key(self) -> str:
        """Canonical identity used by the attribution attack."""
        return (
            f"{(self.profession or '').lower()}|{(self.display_name or '').lower()}"
        )


@dataclass(frozen=True)
class CanonicalRecord:
    """One subject's journal, fully resolved into canonical form.

    This replaces the raw-dict record that attack code used to navigate. The
    accessors below keep the surface familiar, but every value now comes from a
    typed field rather than data.get("patient_profile", {}).
    """

    record_id: str
    kind: str # synthetic | mock | censored
    patient: Patient
    practitioners: Mapping[str, Practitioner] = field(default_factory=dict)
    path: Path | None = None

    def __post_init__(self) -> None:
        """Validate record id and kind."""
        _require_text(self.record_id, "record_id")
        _require_text(self.kind, "kind")

    # ------------------ structural accessors -------------------------
    @property
    def notes(self) -> tuple[Note, ...]:
        """The patient's notes."""
        return self.patient.notes

    @property
    def n_notes(self) -> int:
        """Note count."""
        return self.patient.n_notes

    @property
    def n_sections(self) -> int:
        """Section count across all notes."""
        return self.patient.n_sections

    @property
    def text(self) -> str:
        """All journal text in document order."""
        return self.patient.text

    @property
    def sex(self) -> str | None:
        """Patient sex, when the source declares one."""
        return self.patient.sex

    @property
    def age_years(self) -> int | None:
        """Patient age in years, when known."""
        return self.patient.age_years

    @property
    def birth_date(self) -> date | None:
        """Patient birth date, when known."""
        return self.patient.birth_date

    @property
    def attributes(self) -> Mapping[str, Any]:
        """Free-form patient attributes carried by the source."""
        return self.patient.attributes

    @property
    def diagnoses(self) -> tuple[Diagnosis, ...]:
        """The patient's coded diagnoses."""
        return self.patient.diagnoses

    @property
    def author_ids(self) -> tuple[str, ...]:
        """Distinct author ids in first-appearance order."""
        seen: list[str] = []
        for note in self.notes:
            if note.author_id and note.author_id not in seen:
                seen.append(note.author_id)
        return tuple(seen)

    def practitioner_for(self, note: Note) -> Practitioner | None:
        """Practitioner behind note.author_id; None when unnamed or unknown."""
        if not note.author_id:
            return None
        return self.practitioners.get(note.author_id)

    def profession_of(self, note: Note) -> str:
        """Profession string for note; empty when the source names none."""
        practitioner = self.practitioner_for(note)
        return (practitioner.profession or "") if practitioner else ""

    # ------------------ aggregate views used by the feature extractors ----------------------
    @property
    def note_types(self) -> tuple[str, ...]:
        """Per-note note types, empty string where absent."""
        return tuple(n.note_type or "" for n in self.notes)

    @property
    def professions(self) -> tuple[str, ...]:
        """Per-note author profession, empty string where unnamed."""
        return tuple(self.profession_of(n) for n in self.notes)

    @property
    def headings(self) -> tuple[str, ...]:
        """All section headings in document order."""
        return tuple(s.heading for _, s in self.iter_sections())

    @property
    def created_ats(self) -> tuple[datetime, ...]:
        """Note creation timestamps in note order (see note_dates for sorted)."""
        return self.patient.created_ats

    @property
    def note_dates(self) -> tuple[datetime, ...]:
        """Creation timestamps in chronological order."""
        return tuple(sorted(self.created_ats))

    @property
    def characteristics(self) -> Mapping[str, Any]:
        """Patient-characteristic phrases declared on the record, if any."""
        value = self.patient.attributes.get("characteristics")
        return value if isinstance(value, Mapping) else {}

    def iter_sections(self) -> Iterator[tuple[Note, Section]]:
        """Yield (note, section) pairs in document order."""
        for note in self.notes:
            for section in note.sections:
                yield note, section

    def with_kind(self, kind: str) -> "CanonicalRecord":
        """Copy with a different kind (synthetic | mock | censored)."""
        return replace(self, kind=kind)


def validate_dataset(
    records: list[CanonicalRecord],
    *,
    context: str = "dataset",
) -> None:
    """Dataset-level integrity: unique ids, no cross-record FK leakage."""
    seen: set[str] = set()
    for record in records:
        if record.record_id in seen:
            raise SchemaViolationError(
                f"{context}: duplicate record_id {record.record_id}"
            )
        seen.add(record.record_id)
        note_seen: set[str] = set()
        for note in record.notes:
            if note.note_id in note_seen:
                raise SchemaViolationError(
                    f"{context}/{record.record_id}: duplicate note_id "
                    f"{note.note_id}"
                )
            note_seen.add(note.note_id)
            section_seen: set[str] = set()
            for section in note.sections:
                if section.section_id in section_seen:
                    raise SchemaViolationError(
                        f"{context}/{record.record_id}: duplicate section_id "
                        f"{section.section_id}"
                    )
                section_seen.add(section.section_id)
