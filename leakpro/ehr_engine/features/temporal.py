"""Time representations of an EHR record.

Five univariate representations, deliberately kept separate rather than fused
into one vector. Each answers a different question and combining them up front
would make it impractical to say which kind of evidence carried a link.

absolute:
    The raw calendar position of every note, in days since the epoch. Tests
    direct date leakage. On this sample mock notes fall in 1998-2003 and
    synthetic notes in 2018-2022 with no shared year, so this representation
    separates the two corpora rather than identifying a patient -- which is
    itself the measurement worth reporting.

elapsed:
    r_i = t_i - t_1, days since the first note. Calendar year disappears,
    chronology stays.

gaps:
    g_i = t_i - t_{i-1}, the interval between consecutive notes. Spacing
    rather than position.

normalized:
    u_i = (t_i - t_1) / (t_last - t_1), each note's position within the
    whole history. Comparable across histories of different length; discards
    the actual duration.

summary:
    (visit-day count, history duration in days), the two scalars that describe
    the shape of a history without describing its shape.

A "visit day" is a distinct calendar day carrying at least one note. A visit
itself is one note (leakpro.ehr_engine.data.canonical maps each visit to
its note) and several visits may fall on the same day, so the day is the
finest coarse unit the data supports.

Records with fewer than :data: MIN_DAYS distinct note days cannot be encoded
and are dropped from both sides by :func: encode_all.

The sixth representation, events, is the multivariate visit-day content
series and lives in :mod: leakpro.ehr_engine.features.events: it needs a
pooled vocabulary fit and so cannot be a pure record-to-series function like
the five here.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from leakpro.ehr_engine.data.canonical import CanonicalRecord

# Encodable representations, in report order.
REPRESENTATIONS: tuple[str, ...] = ("absolute", "elapsed", "gaps", "normalized", "summary")

# Distinct note days required before a record yields a usable series.
MIN_DAYS = 2


def note_days(record: CanonicalRecord) -> np.ndarray:
    """Distinct calendar days carrying at least one note, ascending, as ordinals.

    Args:
        record: A CanonicalRecord.

    Returns:
        np.ndarray: Integer day ordinals, shape (n_days,).

    """
    return np.array(sorted({d.toordinal() for d in record.note_dates}), dtype=np.int64)


def is_encodable(record: CanonicalRecord) -> bool:
    """Whether the record yields at least :data: MIN_DAYS distinct note days.

    Args:
        record: A CanonicalRecord.

    Returns:
        bool: True when the record can be turned into a temporal series.

    """
    return note_days(record).size >= MIN_DAYS


def encode(record: CanonicalRecord, representation: str) -> np.ndarray:
    """Turn one record into one temporal series.

    Args:
        record: A CanonicalRecord.
        representation (str): One of :data: REPRESENTATIONS.

    Returns:
        np.ndarray: Float array. Each representation except summary is a
        1-D sequence of time steps; summary is shape (1, 2) so that a
        pairwise distance treats visit-day count and duration as two variables of a
        single observation rather than as two time steps.

    Raises:
        ValueError: If representation is not in :data: REPRESENTATIONS or
            the record has fewer than :data: MIN_DAYS note days.

    """
    if representation not in REPRESENTATIONS:
        raise ValueError(f"unknown representation {representation!r}; expected one of {REPRESENTATIONS}.")
    days = note_days(record)
    if days.size < MIN_DAYS:
        raise ValueError(f"record has {days.size} distinct note days; {MIN_DAYS} required.")

    if representation == "absolute":
        return days.astype(float)
    if representation == "elapsed":
        return (days - days[0]).astype(float)
    if representation == "gaps":
        return np.diff(days).astype(float)
    if representation == "normalized":
        elapsed = days - days[0]
        return (elapsed / elapsed[-1]).astype(float)
    return np.array([[float(days.size), float(days[-1] - days[0])]], dtype=float)


def encode_all(records: Sequence[CanonicalRecord], representation: str) -> tuple[list[str], list[np.ndarray]]:
    """Encode a whole cohort, dropping records the representation cannot carry.

    Args:
        records (Sequence): CanonicalRecord objects.
        representation (str): One of :data: REPRESENTATIONS.

    Returns:
        tuple: (record_ids, series), aligned and in input order, containing
        only the records that were encodable.

    Raises:
        ValueError: If representation is not in :data: REPRESENTATIONS or
            no record at all is encodable.

    """
    if representation not in REPRESENTATIONS:
        raise ValueError(f"unknown representation {representation!r}; expected one of {REPRESENTATIONS}.")
    ids: list[str] = []
    series: list[np.ndarray] = []
    for record in records:
        if not is_encodable(record):
            continue
        ids.append(record.record_id)
        series.append(encode(record, representation))
    if not series:
        raise ValueError(f"no record has the {MIN_DAYS} note days '{representation}' needs.")
    return ids, series
