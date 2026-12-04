"""Canonical-record factories for the test suite.

Building records through the real model -- rather than hand-assembling the
dict shape one sample happens to use -- keeps the fixtures honest. A test that
forged a raw dict would silently stop exercising the adapter path.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from leakpro.ehr_engine.data.canonical import (
    CanonicalRecord,
    Diagnosis,
    Note,
    Patient,
    Practitioner,
    Section,
    parse_age,
)


def make_note(
    note_id: str,
    patient_id: str,
    *,
    heading: str,
    body: str,
    note_type: str = "TELEPHONE",
    profession: str = "NURSE",
    author_name: str = "Test Author",
    created_at: str | None = None,
    n_sections: int = 1,
) -> Note:
    sections = tuple(
        Section(
            section_id=f"{note_id}#{i}",
            note_id=note_id,
            heading=heading,
            text=f"{body} rad {i}" if n_sections > 1 else body,
            order=i,
        )
        for i in range(n_sections)
    )
    return Note(
        note_id=note_id,
        patient_id=patient_id,
        author_id=f"{profession.lower()}|{author_name.lower()}",
        note_type=note_type,
        created_at=created_at,
        sections=sections,
    )


def make_record(
    rid: str,
    kind: str = "mock",
    *,
    sex: str | None = "Female",
    age: int | str | None = 50,
    heading: str = "Kontaktorsak",
    body: str = "innehåll",
    n_notes: int = 3,
    professions: Sequence[str] = ("NURSE",),
    note_types: Sequence[str] = ("PLANNED_VISIT", "TELEPHONE"),
    n_sections: int = 1,
    diagnoses: Sequence[tuple[str, str]] = (),
    characteristics: dict | None = None,
    created_ats: Sequence[str] | None = None,
) -> CanonicalRecord:
    """A validated canonical record, wired the way the sample adapter wires one."""
    notes: list[Note] = []
    practitioners: dict[str, Practitioner] = {}
    for i in range(n_notes):
        profession = professions[i % len(professions)]
        note = make_note(
            f"{rid}-n{i}",
            rid,
            heading=heading,
            body=f"{body} {rid} ålder {age}",
            note_type=note_types[i % len(note_types)],
            profession=profession,
            author_name=f"Author{i % 3}",
            created_at=(
                created_ats[i]
                if created_ats and i < len(created_ats)
                else f"2019-{i + 1:02d}-10T00:00:00"
            ),
            n_sections=n_sections,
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
            sex=sex,
            age_years=parse_age(age),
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
            attributes={"characteristics": characteristics} if characteristics else {},
        ),
        practitioners=practitioners,
    )


def make_population(
    kind: str,
    n: int,
    *,
    seed: int = 7,
    **kwargs,
) -> list[CanonicalRecord]:
    """A small population with a reproducible spread of sexes and ages."""
    import numpy as np

    rng = np.random.default_rng(seed)
    out: list[CanonicalRecord] = []
    for i in range(n):
        merged = dict(kwargs)
        merged.setdefault("sex", "Male" if rng.random() < 0.5 else "Female")
        merged.setdefault("age", int(rng.integers(20, 80)))
        merged.setdefault("n_notes", int(rng.integers(2, 8)))
        out.append(make_record(f"{kind[0]}{i}", kind, **merged))
    return out
