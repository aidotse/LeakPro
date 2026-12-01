"""Route 5: who wrote this? Note-level authorship attribution.

The synthetic record cannot be matched to a patient clinician it was drawn
from 19 to 21 of the 23, which is not a label. The usable question is one level
down: each synthetic note drew its sections from the notes of 2 to 4 real
mock clinicians (modal 2). So we ask: rank all 23 mock clinicians by how much
their accumulated writing resembles this one synthetic note.

Candidates are built the only way an auditor can build them: group the mock
notes they wrote. The attack never sees author_inspiration_section_ids.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy import sparse as sp
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from leakpro.ehr_engine.data.canonical import Note
from leakpro.ehr_engine.evaluate import AttackResult
from leakpro.ehr_engine.features.lexical import TextSpace

BACKENDS = ("char", "word", "ensemble")


def _note_text(note: Note) -> str:
    """Note type plus every heading and body, empties skipped."""
    parts = [note.note_type or ""]
    for section in note.sections:
        if section.heading:
            parts.append(section.heading)
        if section.text:
            parts.append(section.text)
    return "\n".join(p for p in parts if p)


def _flatten(records: Iterable) -> tuple[list[str], list[str], list[str]]:
    """(note_ids, texts, clinician_keys) for every note in records.

    The clinician key is the practitioner identity derived at load time
    (profession|name, lowercased) the same formula the evaluation side
    uses to name a mock author, so candidate ids and truth ids line up.
    """
    ids: list[str] = []
    texts: list[str] = []
    keys: list[str] = []
    for record in records:
        for note in record.notes:
            ids.append(note.note_id)
            texts.append(_note_text(note))
            keys.append(note.author_id or "")
    return ids, texts, keys


def _score_matrix(
    q_texts: Sequence[str],
    c_texts: Sequence[str],
    c_keys: Sequence[str],
    backend: str,
) -> tuple[np.ndarray, list[str], dict]:
    candidate_ids = sorted(set(c_keys))
    key_col = {k: i for i, k in enumerate(candidate_ids)}

    if backend in ("char", "word"):
        spaces = [TextSpace.char_ngrams() if backend == "char" else TextSpace.word_ngrams()]
        weights = [1.0]
    else:
        spaces = [TextSpace.char_ngrams(), TextSpace.word_ngrams()]
        weights = [0.5, 0.5]

    all_texts = list(c_texts) + list(q_texts)
    rows = np.array([key_col[k] for k in c_keys], dtype=np.intp)
    ones = np.ones(len(rows))

    scores = None
    meta: dict = {"backend": backend, "spaces": []}
    for space, w in zip(spaces, weights):
        space.fit(all_texts)
        c_mat = space.transform(c_texts)
        q_mat = space.transform(q_texts)

        # one centroid per clinician: the mean of each note they wrote
        agg = sp.csr_matrix(
            (ones, (rows, np.arange(len(rows)))),
            shape=(len(candidate_ids), len(rows)),
        ) @ c_mat
        counts = np.maximum(
            np.bincount(rows, minlength=len(candidate_ids)).astype(float), 1.0
        )
        centroids = normalize(agg.toarray() / counts[:, None])

        block = cosine_similarity(q_mat, centroids)
        scores = block if scores is None else scores + w * block
        meta["spaces"].append({"name": space.name, "vocab": space.vocab_size})
    assert scores is not None
    return scores / sum(weights), candidate_ids, meta


def clinician_attribution(
    queries: Sequence,
    candidates: Sequence,
    *,
    backend: str = "word",
    k_values: Sequence[int] = (1, 3, 5, 10),
) -> AttackResult:
    """Rank the 23 mock clinicians for every synthetic note."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")

    q_ids, q_texts, _ = _flatten(queries)
    _, c_texts, c_keys = _flatten(candidates)
    if not c_texts:
        raise ValueError("no mock notes to build clinician profiles from")
    if not q_texts:
        raise ValueError("no synthetic notes to attribute")

    scores, candidate_ids, meta = _score_matrix(
        q_texts, c_texts, c_keys, backend
    )
    meta["n_query_notes"] = len(q_ids)
    meta["n_profile_notes"] = len(c_texts)
    meta["n_clinicians"] = len(candidate_ids)

    return AttackResult(
        attack="clinician_attribution",
        route="clinician",
        scores=scores,
        query_ids=q_ids,
        candidate_ids=candidate_ids,
        truth_key="clinician_note_truth",
        k_values=tuple(k_values),
        features=backend,
        extra=meta,
    )
