"""Compressed views of the structural feature space (specification experiment 4).

Two guardrails govern everything here, both set by the adopted specification:

1. One transformation, both sides. Each fit, the FeatureSpace
   vocabulary, the PCA basis, the copula's rank transform, is computed on the
   pooled query and candidate matrix and then applied to each side. A per-side
   fit would put the two sides in different coordinate systems; on a single-row
   query side it collapses the projection entirely (the defect the temporal
   suite caught in _standardize).

2. A drop is evidence lost, not privacy gained. The uncompressed control
   always ships beside each compressed number. Compression that lowers a
   linkage success rate has discarded distinguishing information; the privacy
   question is answered by the uncompressed figure, not by the compressed one.

The pooled matrix is the structural feature space itself each block
leakpro.ehr_engine.features.structural builds, concatenated in a fixed column
order so two runs produce identical matrices from identical records.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy import sparse

from leakpro.ehr_engine.data.canonical import CanonicalRecord

from .events import EventSpace
from .structural import Block, FeatureSpace
from .temporal import note_days

# Column order of the pooled matrix. Fixed so a run is byte-reproducible.
STRUCTURAL_BLOCKS: tuple[str, ...] = (
    "sex",
    "age",
    "note_type",
    "profession",
    "heading",
    "calendar",
    "scale",
    "cadence",
    "icd",
    "diagnosis",
    "traits",
)


@dataclass(frozen=True)
class PatientFeatureTables:
    """Aligned synthetic and source-side rows after bottom-up EHR aggregation.

    Each row represents one canonical patient record. The text block is pooled
    from section vectors to notes and then patients; the event block represents
    visit-day sequences on a relative timeline; and the structural block is the
    existing record-level feature view. metadata records dimensions and
    coverage so downstream results can disclose what entered the table.
    """

    queries: np.ndarray
    candidates: np.ndarray
    query_ids: list[str]
    candidate_ids: list[str]
    metadata: dict[str, Any]


def _normalise_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalise rows, leaving empty rows as zeros."""
    values = np.asarray(matrix, dtype=float)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norms, out=np.zeros_like(values), where=norms > 0)


def _pooled_text_matrix(
    records: Sequence,
    *,
    kind: str,
    max_features: int,
) -> tuple[np.ndarray, int]:
    """Encode sections and pool them equally through note to patient.

    The vocabulary is fitted over the pooled candidate and query sections. A
    note with many sections does not outweigh a short note: section vectors are
    averaged within note, then note vectors are averaged within patient.
    """
    from .lexical import TextSpace  # noqa: PLC0415

    if kind not in {"char", "word"}:
        raise ValueError(f"unknown text vectorizer {kind!r}; expected 'char' or 'word'.")
    n_records = len(records)
    note_record: list[int] = []
    note_section_counts: list[int] = []
    section_note: list[int] = []
    section_text: list[str] = []

    for record_index, record in enumerate(records):
        for note in record.notes:
            note_index = len(note_record)
            note_record.append(record_index)
            nonempty = [section.text for section in note.sections if section.text.strip()]
            note_section_counts.append(len(nonempty))
            for text in nonempty:
                section_note.append(note_index)
                section_text.append(text)

    if not section_text:
        return np.zeros((n_records, 0), dtype=float), 0

    factory = TextSpace.char_ngrams if kind == "char" else TextSpace.word_ngrams
    space = factory(name=f"aggregate-{kind}", min_df=2, max_features=max_features)
    try:
        space.fit(section_text)
    except ValueError as exc:
        # A corpus made entirely of placeholders or one-character strings has
        # no lexical vocabulary. Keep all patients and expose the empty block.
        if "empty vocabulary" not in str(exc).lower():
            raise
        return np.zeros((n_records, 0), dtype=float), 0

    section_vectors = space.transform(section_text).tocsr()
    n_notes = len(note_record)
    note_weights = np.asarray([1.0 / note_section_counts[i] for i in section_note], dtype=float)
    section_to_note = sparse.csr_matrix(
        (note_weights, (np.arange(len(section_note)), np.asarray(section_note, dtype=int))),
        shape=(len(section_note), n_notes),
    )
    note_vectors = section_to_note.T @ section_vectors

    notes_per_record = np.bincount(note_record, minlength=n_records)
    record_weights = np.asarray([1.0 / notes_per_record[i] for i in note_record], dtype=float)
    note_to_record = sparse.csr_matrix(
        (record_weights, (np.arange(n_notes), np.asarray(note_record, dtype=int))),
        shape=(n_notes, n_records),
    )
    patient_vectors = (note_to_record.T @ note_vectors).toarray()
    return patient_vectors, space.vocab_size


def _temporal_patient_matrix(
    records: Sequence,
    *,
    n_bins: int,
) -> tuple[np.ndarray, int, int]:
    """Pool visit-event sequences into a fixed-width relative-time patient view.

    Calendar dates are removed. Each event channel is interpolated at fixed
    positions between the patient's first and last observed note day. Summary
    columns retain visit-day count and relative gap statistics. Records with
    missing or single-day histories remain present with a zero event sequence
    and explicit coverage summaries.
    """
    if n_bins < 2:
        raise ValueError("temporal_bins must be at least 2.")
    event_space = EventSpace().fit(records)
    width = event_space.width
    if width == 0:
        return np.zeros((len(records), 0), dtype=float), 0, 0

    encoded, encodable = _encode_event_sequences(records, event_space)
    grid = np.linspace(0.0, 1.0, n_bins)
    summary_width = 6
    out = np.zeros((len(records), n_bins * width + summary_width), dtype=float)
    for i, record in enumerate(records):
        days = note_days(record)
        sequence = encoded.get(i)
        out[i, -summary_width:] = _temporal_summary(record, days)
        if sequence is None or days.size < 2:
            continue
        if sequence.shape != (days.size, width):
            raise ValueError(
                f"event sequence for record {record.record_id!r} has shape "
                f"{sequence.shape}; expected {(days.size, width)}."
            )
        positions = (days - days[0]).astype(float) / (days[-1] - days[0])
        resampled = np.column_stack(
            [np.interp(grid, positions, sequence[:, column]) for column in range(width)]
        )
        out[i, : n_bins * width] = resampled.ravel()
    return out, width, encodable


def _encode_event_sequences(
    records: Sequence,
    event_space: EventSpace,
) -> tuple[dict[int, np.ndarray], int]:
    """Map EventSpace sequences back to record positions, preserving alignment."""
    encoded: dict[int, np.ndarray] = {}
    try:
        ids, series = event_space.transform(records)
        cursor = 0
        for record_index, record in enumerate(records):
            if note_days(record).size < 2:
                continue
            if cursor >= len(ids) or ids[cursor] != record.record_id:
                raise ValueError("event encoder output does not preserve input record order.")
            encoded[record_index] = series[cursor]
            cursor += 1
        if cursor != len(ids):
            raise ValueError("event encoder returned more sequences than encodable input records.")
    except ValueError as exc:
        if "no record has" not in str(exc):
            raise
        return {}, 0
    return encoded, len(ids)


def _temporal_summary(record: CanonicalRecord, days: np.ndarray) -> list[float]:
    """Summarize history length and relative gaps without retaining calendar dates."""
    n_days = int(days.size)
    duration = int(days[-1] - days[0]) if n_days > 1 else 0
    gaps = np.diff(days).astype(float) if n_days > 1 else np.zeros(0, dtype=float)
    return [
        float(n_days >= 2),
        np.log1p(n_days),
        np.log1p(duration),
        np.log1p(float(np.median(gaps))) if gaps.size else 0.0,
        np.log1p(float(np.quantile(gaps, 0.75) - np.quantile(gaps, 0.25))) if gaps.size else 0.0,
        np.log1p(len(record.notes)),
    ]


def fit_patient_tables(
    queries: Sequence,
    candidates: Sequence,
    *,
    text_max_features: int = 1024,
    temporal_bins: int = 16,
) -> PatientFeatureTables:
    """Build two comparable patient-level tables by aggregating child data up.

    A single structural vocabulary, text vocabulary and event vocabulary is
    fitted over the pooled cohorts. Child text is aggregated section->note->
    patient; visit events are encoded on relative time; then all modalities
    are row-normalized and given equal weight. Row order and IDs remain aligned
    with the input query and candidate lists.
    """
    queries, candidates = list(queries), list(candidates)
    if not queries or not candidates:
        raise ValueError("both query and candidate cohorts are required for patient aggregation.")
    if text_max_features < 1:
        raise ValueError("text_max_features must be positive.")

    records = candidates + queries
    candidate_matrix, query_matrix = fit_structural_matrices(queries, candidates)
    structural = np.vstack([candidate_matrix, query_matrix])
    char_text, char_vocab = _pooled_text_matrix(
        records, kind="char", max_features=text_max_features
    )
    word_text, word_vocab = _pooled_text_matrix(
        records, kind="word", max_features=text_max_features
    )
    text_patients = np.zeros(len(records), dtype=bool)
    for block in (char_text, word_text):
        if block.shape[1]:
            text_patients |= np.linalg.norm(block, axis=1) > 0
    n_text_patients = int(text_patients.sum())
    text_blocks = [_normalise_rows(block) for block in (char_text, word_text) if block.shape[1]]
    text = np.hstack(text_blocks) if text_blocks else np.zeros((len(records), 0), dtype=float)
    text = _normalise_rows(text)

    temporal, event_width, n_temporal = _temporal_patient_matrix(records, n_bins=temporal_bins)
    blocks = [
        ("structural", structural),
        ("text", text),
        ("temporal", temporal),
    ]
    active = [(name, _normalise_rows(block)) for name, block in blocks if block.shape[1]]
    if not active:
        raise ValueError("patient aggregation produced no features.")
    modality_weight = 1.0 / np.sqrt(len(active))
    combined = np.hstack([block * modality_weight for _, block in active])
    n_candidates = len(candidates)

    return PatientFeatureTables(
        queries=combined[n_candidates:],
        candidates=combined[:n_candidates],
        query_ids=[record.record_id for record in queries],
        candidate_ids=[record.record_id for record in candidates],
        metadata={
            "representation": "patient_multimodal",
            "modalities": [name for name, _ in active],
            "modality_dimensions": {name: int(block.shape[1]) for name, block in active},
            "n_features": int(combined.shape[1]),
            "text_vectorizer": "section-level char/word TF-IDF, mean sections within note then notes within patient",
            "text_max_features_per_view": int(text_max_features),
            "text_char_vocabulary": int(char_vocab),
            "text_word_vocabulary": int(word_vocab),
            "patients_with_text": int(n_text_patients),
            "temporal_encoding": "event channels interpolated over relative note-history time",
            "temporal_bins": int(temporal_bins),
            "temporal_event_channels": int(event_width),
            "temporal_records_encodable": int(n_temporal),
            "n_queries": len(queries),
            "n_candidates": len(candidates),
            "equal_modality_weight": float(modality_weight),
        },
    )


def structural_matrix(blocks: dict[str, Block]) -> np.ndarray:
    """One dense float matrix from fitted structural blocks, in fixed column order.

    Args:
        blocks (dict[str, Block]): Output of ``FeatureSpace.transform``.

    Returns:
        np.ndarray: Shape ``(n_records, sum of block widths)``.

    Raises:
        KeyError: If a block named in :data:`STRUCTURAL_BLOCKS` is missing.

    """
    columns = [blocks[name].matrix.astype(float) for name in STRUCTURAL_BLOCKS]
    return np.hstack(columns)


def fit_structural_matrices(
    queries: Sequence,
    candidates: Sequence,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one feature space on the pooled cohort and project both sides through it.

    The fit sees candidates first, matching ``linkage_record._structural_scores``
    so the two paths share a vocabulary given the same records.

    Args:
        queries (Sequence): Synthetic records.
        candidates (Sequence): Mock records.

    Returns:
        tuple: ``(X_query, X_candidate)``, aligned with the inputs.

    """
    space = FeatureSpace().fit(list(candidates) + list(queries))
    return structural_matrix(space.transform(queries)), structural_matrix(space.transform(candidates))


def gaussian_copula(matrix: np.ndarray) -> np.ndarray:
    """Gaussian-copula scores: per column, mid-ranks pushed through the probit.

    Constant columns map to zero, they carry no dependence information and a
    zero column is the honest representation of that.

    Args:
        matrix (np.ndarray): Shape (n, d).

    Returns:
        np.ndarray: Same shape; each non-constant column is standard normal.

    """
    from scipy.stats import norm, rankdata  # noqa: PLC0415

    matrix = np.asarray(matrix, dtype=float)
    out = np.zeros_like(matrix)
    n = matrix.shape[0]
    if n < 2:
        return out
    for j in range(matrix.shape[1]):
        column = matrix[:, j]
        if np.all(column == column[0]):
            continue
        ranks = rankdata(column, method="average")
        out[:, j] = norm.ppf((ranks - 0.5) / n)
    return out


def fit_pca(matrix: np.ndarray, n_components: int) -> tuple[np.ndarray, float]:
    """One PCA on the pooled matrix; returns the projection and explained variance.

    The full SVD solver is requested so the basis is deterministic, the
    randomized solver would make two runs of the same audit disagree.

    Args:
        matrix (np.ndarray): Pooled matrix, shape (n, d).
        n_components (int): Requested rank; clipped to the data.

    Returns:
        tuple: (projected, explained_variance_ratio_sum) where the projected
        matrix has the clipped number of columns.

    Raises:
        ValueError: If the matrix has no rows or no columns.

    """
    from sklearn.decomposition import PCA  # noqa: PLC0415

    if matrix.size == 0 or matrix.shape[1] == 0:
        raise ValueError(f"cannot fit PCA to shape {matrix.shape}.")
    k = int(min(n_components, matrix.shape[0] - 1, matrix.shape[1]))
    k = max(k, 1)
    pca = PCA(n_components=k, svd_solver="full")
    projected = pca.fit_transform(matrix)
    return projected, float(pca.explained_variance_ratio_.sum())


def cosine_matrix(queries: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Cosine similarity of every query row against every candidate row.

    Zero rows stay zero (similarity 0 to everything) rather than producing NaN.

    Args:
        queries (np.ndarray): Shape (n, d).
        candidates (np.ndarray): Shape (m, d).

    Returns:
        np.ndarray: Shape (n, m).

    """
    def _normalise(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return x / norms

    return _normalise(np.asarray(queries, dtype=float)) @ _normalise(np.asarray(candidates, dtype=float)).T
