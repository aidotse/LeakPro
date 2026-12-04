"""Record-level linkage: which mock journal(s) this synthetic record comes from.

Routes
------
profile route 1 truth is parent_patient_keys, 2 to 5 parents.
story route 2 truth is main_story_source_ehrs, 3 to 15 parents.

Backends
--------
char / word
    TF-IDF cosine over the whole journal.
structural
    Weighted combination of demographic, calendar, clinical and trait blocks.
ensemble
    Mean of all three - the strongest single number we report.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from leakpro.ehr_engine.evaluate import AttackResult
from leakpro.ehr_engine.features.lexical import TextSpace, texts_of
from leakpro.ehr_engine.features.structural import FeatureSpace, block_scores, combine

BACKENDS = ("char", "word", "structural", "ensemble", "embed")

_ROUTES = {
    "profile": {"truth_key": "profile_parents", "default_k": (1, 5, 10)},
    "story": {"truth_key": "story_parents", "default_k": (1, 5, 10)},
}


def _lexical_scores(
    queries: Sequence,
    candidates: Sequence,
    *,
    analyzer: str,
) -> tuple[np.ndarray, dict]:
    space = (
        TextSpace.char_ngrams()
        if analyzer == "char"
        else TextSpace.word_ngrams()
    )
    q_text = texts_of(queries)
    c_text = texts_of(candidates)
    space.fit(list(c_text) + list(q_text))
    scores = space.similarity(q_text, c_text)
    return scores, {"vocab_size": space.vocab_size, "analyzer": analyzer}


def _structural_scores(
    queries: Sequence,
    candidates: Sequence,
    *,
    space: FeatureSpace | None = None,
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    space = space or FeatureSpace()
    if not space.vocab:
        space.fit(list(candidates) + list(queries))
    q_blocks = space.transform(queries)
    c_blocks = space.transform(candidates)
    scores = combine(q_blocks, c_blocks)
    return scores, {"vocab_sizes": {k: len(v) for k, v in space.vocab.items()}}, block_scores(q_blocks, c_blocks)


def record_linkage(
    queries: Sequence,
    candidates: Sequence,
    *,
    route: str = "profile",
    backend: str = "structural",
    k_values: Sequence[int] = (1, 5, 10),
    space: FeatureSpace | None = None,
) -> AttackResult:
    """Rank every candidate journal for every query."""
    if route not in _ROUTES:
        raise ValueError(f"unknown route {route!r}; expected one of {tuple(_ROUTES)}")
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")

    query_ids = [r.record_id for r in queries]
    candidate_ids = [r.record_id for r in candidates]

    extra: dict = {"backend": backend}
    if backend in ("char", "word"):
        scores, meta = _lexical_scores(queries, candidates, analyzer=backend)
        extra.update(meta)
    elif backend == "embed":
        from leakpro.ehr_engine.features.embeddings import EmbeddingSpace  # noqa: PLC0415

        space_e = EmbeddingSpace()
        scores = space_e.similarity(queries, candidates)
        extra.update(space_e.status())
        extra["kind"] = "sentence-embedding"
    elif backend == "structural":
        scores, meta, per_block = _structural_scores(
            queries, candidates, space=space
        )
        extra.update(meta)
        extra["per_block_mean"] = {
            k: float(v.mean()) for k, v in per_block.items()
        }
    else: # ensemble
        char_s, char_meta = _lexical_scores(queries, candidates, analyzer="char")
        word_s, word_meta = _lexical_scores(queries, candidates, analyzer="word")
        struct_s, struct_meta, per_block = _structural_scores(
            queries, candidates, space=space
        )
        scores = (char_s + word_s + struct_s) / 3.0
        extra.update(
            {
                "char": char_meta,
                "word": word_meta,
                "structural": struct_meta,
                "per_block_mean": {k: float(v.mean()) for k, v in per_block.items()},
            }
        )

    return AttackResult(
        attack="record_linkage",
        route=route,
        scores=scores,
        query_ids=query_ids,
        candidate_ids=candidate_ids,
        truth_key=_ROUTES[route]["truth_key"],
        k_values=tuple(k_values),
        features=backend,
        extra=extra,
    )


def ablation_results(
    queries: Sequence,
    candidates: Sequence,
    *,
    route: str = "profile",
    space: FeatureSpace | None = None,
    k_values: Sequence[int] = (1, 5, 10),
) -> list[AttackResult]:
    """One result per backend, for the ablation table."""
    space = space or FeatureSpace()
    if not space.vocab:
        space.fit(list(candidates) + list(queries))
    results = []
    for backend in BACKENDS:
        if backend == "embed":
            from leakpro.ehr_engine.features.embeddings import available  # noqa: PLC0415

            ok, _ = available()
            if not ok:
                continue
        try:
            results.append(
                record_linkage(
                    queries,
                    candidates,
                    route=route,
                    backend=backend,
                    k_values=k_values,
                    space=space,
                )
            )
        except Exception: # noqa: S112 - an unavailable tier must not sink the ablation
            # an unavailable optional tier must not sink the whole ablation
            continue
    return results
