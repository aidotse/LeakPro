"""Visit-day encoding: one multivariate series per record.

Each distinct note day is one time step. The step's variables are the contact
types, section headings and professions recorded that day, plus the day's
note/section volume, the clinical content of that day's visits in the order
they happened, independent of the calendar year they happened in.

The raw sample does contain date context for diagnosis text: a Diagnos
section belongs to a note and notes[].created_at is the visit date. Those
sections remain available to the text and structural feature paths. The
separate canonical Diagnosis rows are narrower: the adapter builds them
from synthetic profile chronic_diseases and leaves recorded_at empty.
This event representation does not turn ICD codes or lab analyte/value pairs
into per-visit observation series. It does count section headings, including
Diagnos. A future adapter can populate dated clinical observations when a
source provides them explicitly.

The vocabulary is fitted once on the pooled candidate and query cohort (the
one-transform rule, FeatureSpace precedent) and applied to both sides.
A per-side vocabulary would put the two sides in different coordinate systems.

Column layout, fixed given a fitted vocabulary:

one count column per value of note_type, heading, profession,
in that block order, values sorted within each block; log1p(n_notes) and log1p(n_sections) for the day.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np

from .temporal import MIN_DAYS, note_days

# The name this representation answers to in configuration and reports.
EVENT_REPRESENTATION = "events"

# Categorical vocabularies, in fixed column-block order.
EVENT_VOCABS: tuple[str, ...] = ("note_type", "heading", "profession")

# Trailing numeric columns, appended after the vocabulary blocks.
EVENT_VOLUME_COLUMNS: tuple[str, ...] = ("n_notes", "n_sections")


class EventSpace:
    """One pooled vocabulary; multivariate per-day series for any record.

    Fitted on the whole cohort, then applied record by record. Records with
    fewer than MIN_DAYS distinct note days are dropped from transform
    the same way encode_all drops them for the univariate representations.
    """

    def __init__(self) -> None:
        self.vocab: dict[str, tuple[str, ...]] = dict.fromkeys(EVENT_VOCABS, ())

    @property
    def width(self) -> int:
        """Total columns of one day vector: vocabulary counts plus volume."""
        return sum(len(values) for values in self.vocab.values()) + len(EVENT_VOLUME_COLUMNS)

    def fit(self, records: Sequence) -> EventSpace:
        """Build the vocabulary from the pooled cohort.

        Args:
            records (Sequence): Candidate and query records together, candidates
                first, matching features/aggregate.py::fit_structural_matrices.

        Returns:
            EventSpace: self, fitted.

        """
        buckets: dict[str, set[str]] = {name: set() for name in EVENT_VOCABS}
        for record in records:
            for note in record.notes:
                buckets["note_type"].add(note.note_type or "")
                buckets["profession"].add(record.profession_of(note) or "")
                for section in note.sections:
                    buckets["heading"].add(section.heading or "")
        self.vocab = {name: tuple(sorted(values)) for name, values in buckets.items()}
        return self

    def transform(self, records: Sequence) -> tuple[list[str], list[np.ndarray]]: # noqa: C901, PLR0912
        """Encode records into per-day series, dropping non-encodable ones.

        Args:
            records (Sequence): CanonicalRecord objects.

        Returns:
            tuple: (record_ids, series), aligned and in input order,
                containing only the records with at least MIN_DAYS note
                days. Each series is shape (n_days, width): axis 0 is time,
                axis 1 is variables, the convention mv_dtw / mv_msm require.

        Raises:
            ValueError: If no record is encodable.

        """
        offsets: dict[str, int] = {}
        cursor = 0
        for name in EVENT_VOCABS:
            offsets[name] = cursor
            cursor += len(self.vocab[name])
        volume_offset = cursor
        indices = {name: {v: i for i, v in enumerate(values)} for name, values in self.vocab.items()}

        ids: list[str] = []
        series: list[np.ndarray] = []
        for record in records:
            days = note_days(record)
            if days.size < MIN_DAYS:
                continue
            by_day: dict[int, list] = defaultdict(list)
            for note in record.notes:
                if note.created_at is not None:
                    by_day[note.created_at.date().toordinal()].append(note)

            matrix = np.zeros((days.size, self.width), dtype=float)
            row_of = {int(day): i for i, day in enumerate(days)}
            for ordinal, notes in by_day.items():
                row = row_of.get(ordinal)
                if row is None:
                    continue
                for note in notes:
                    for name, value in (
                        ("note_type", note.note_type or ""),
                        ("profession", record.profession_of(note) or ""),
                    ):
                        position = indices[name].get(value)
                        if position is not None:
                            matrix[row, offsets[name] + position] += 1.0
                    for section in note.sections:
                        position = indices["heading"].get(section.heading or "")
                        if position is not None:
                            matrix[row, offsets["heading"] + position] += 1.0
                matrix[row, volume_offset] = np.log1p(len(notes))
                matrix[row, volume_offset + 1] = np.log1p(sum(len(n.sections) for n in notes))
            ids.append(record.record_id)
            series.append(matrix)

        if not series:
            raise ValueError(f"no record has the {MIN_DAYS} note days '{EVENT_REPRESENTATION}' needs.")
        return ids, series
