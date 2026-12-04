"""Copy leakage: whether synthetic text reuses mock text verbatim.

The lexical backends score similarity, which rewards partial overlap and is
satisfied by paraphrase. This module asks the stricter question a cosine can
never answer: is any span of synthetic text an exact character-for-character
copy of a span in the mock corpus and if so, how long is that span and
whose text is it?

Two different things are measured and they must not be conflated:

Memorisation: does verbatim copying happen at all? Reported as the
distribution of the longest exact span each synthetic record shares with the
whole mock corpus, plus the fraction of records with no match beyond a length
that chance alone would produce.

Attribution: when a long span is shared, does it point at the correct
parent? Scored as ordinary linkage, with the score being the count of
shared n-grams, so it ranks and is evaluated by the same machinery as every
other backend.

Seeding. A maximal common substring is found by seeding at a length where
chance collisions are rare and then extending left and right. The seed length
is a search parameter, not a claim: a reported span of 300 characters was
found by extending a 40-character seed, so 40 is the floor the search can
resolve, not the length that was matched.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any, Sequence

import numpy as np

# Character length at which candidate spans are seeded. Long enough that two
# unrelated Swedish clinical notes rarely share one by chance (40 characters
# is roughly six words), short enough that real copies are not missed.
DEFAULT_SEED = 40

# Spans shorter than this are reported as background boilerplate rather than
# evidence of copying. Swedish clinical templates reuse standard phrases, so
# a short exact match is expected even between unrelated patients.
BOILERPLATE_CEILING = 40


def _stable_hash(text: str) -> int:
    """Deterministic 64-bit hash.

    Python's built-in hash on str is salted per process, which would
    make every run produce different n-gram keys and non-reproducible scores.
    BLAKE2b at 8 bytes is used rather than a CRC pair: it is a real hash
    function with a stated collision bound, measured at the same speed on this
    corpus. Collisions are still possible at ~10^7 distinct
    n-grams and are handled by :func: _extend returning zero.
    """
    return int.from_bytes(
        hashlib.blake2b(text.encode("utf-8", "ignore"), digest_size=8).digest(),
        "big",
    )


def _ngram_index(texts: Sequence[str], n: int, *, with_positions: bool = False) -> dict:
    """hash(n-gram) -> [text index, ...] or -> [(index, pos), ...].

    Position-aware indexing is what makes extension cheap: without it the
    caller has to re-find each seed inside the candidate, which repeated
    for every occurrence turned a 251-record scan into a ten-minute job.
    """
    index: dict[int, list] = defaultdict(list)
    for j, text in enumerate(texts):
        limit = len(text) - n + 1
        if limit <= 0:
            continue
        seen: set[int] = set()
        for i in range(limit):
            key = _stable_hash(text[i : i + n])
            # one text contributes at most once per distinct n-gram, so a
            # repeated phrase inside one record does not inflate its own score
            if key in seen:
                continue
            seen.add(key)
            index[key].append((j, i) if with_positions else j)
    return index


def _extend(text_a: str, i: int, text_b: str, j: int, n: int) -> int:
    """Length of the maximal common substring containing both seeds.

    Returns 0 when the two seed regions are not actually equal. That
    happens when two different n-grams collide under :func: _stable_hash
    rare, but certain at the ~10^7 distinct n-grams this corpus produces and
    a collision costs one wasted comparison rather than a wrong answer. The
    length is only ever maximized, so a zero is ignored by every caller.
    """
    if text_a[i : i + n] != text_b[j : j + n]:
        return 0
    left = 0
    while (
        i - left - 1 >= 0
        and j - left - 1 >= 0
        and text_a[i - left - 1] == text_b[j - left - 1]
    ):
        left += 1
    right = 0
    while (
        i + n + right < len(text_a)
        and j + n + right < len(text_b)
        and text_a[i + n + right] == text_b[j + n + right]
    ):
        right += 1
    return n + left + right


def verbatim_scores(
    queries: Sequence,
    candidates: Sequence,
    *,
    n: int = DEFAULT_SEED,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Score matrix: count of distinct exact character n-grams shared."""
    q_texts = [r.text for r in queries]
    c_texts = [r.text for r in candidates]
    index = _ngram_index(c_texts, n)

    scores = np.zeros((len(q_texts), len(c_texts)), dtype=np.float64)
    n_matched_queries = 0
    n_pairs_with_match = 0

    for i, text in enumerate(q_texts):
        limit = len(text) - n + 1
        if limit <= 0:
            continue
        hits: set[int] = set()
        for pos in range(limit):
            key = _stable_hash(text[pos : pos + n])
            for j in index.get(key, ()):
                hits.add(j)
        for j in hits:
            scores[i, j] += 1.0
        if hits:
            n_matched_queries += 1
            n_pairs_with_match += len(hits)

    meta = {
        "n": n,
        "n_queries": len(q_texts),
        "n_candidates": len(c_texts),
        "n_indexed_ngrams": len(index),
        "n_queries_with_match": n_matched_queries,
        "n_pairs_with_match": n_pairs_with_match,
        "fraction_queries_with_match": (
            n_matched_queries / len(q_texts) if q_texts else 0.0
        ),
    }
    return scores, meta


def verbatim_report(
    queries: Sequence,
    candidates: Sequence,
    *,
    seed: int = DEFAULT_SEED,
    top_matches_per_query: int = 1,
) -> dict[str, Any]:
    """Longest exact span each query shares with the candidate corpus.

    Answers "how much text was copied", independently of whether the copy can
    be attributed. longest_span is measured by extending a seed match, so
    it is for every span that contains at least one seed-able region.
    """
    q_texts = [r.text for r in queries]
    c_texts = [r.text for r in candidates]
    index = _ngram_index(c_texts, seed, with_positions=True)

    longest: list[int] = []
    best_candidate: list[str | None] = []
    matched_fraction: list[float] = []

    for text in q_texts:
        limit = len(text) - seed + 1
        best_len = 0
        best_j: int | None = None
        if limit > 0:
            for pos in range(limit):
                key = _stable_hash(text[pos : pos + seed])
                for j, start in index.get(key, ()):
                    length = _extend(text, pos, c_texts[j], start, seed)
                    if length > best_len:
                        best_len = length
                        best_j = j
        longest.append(best_len)
        best_candidate.append(
            candidates[best_j].record_id if best_j is not None else None
        )
        matched_fraction.append(best_len / len(text) if text else 0.0)

    longest_arr = np.asarray(longest, dtype=float)
    # a mismatch here would silently mis-key each top_match against the wrong
    # query, so fail loudly rather than report plausible-looking attribution
    if not (len(longest) == len(best_candidate) == len(matched_fraction) == len(q_texts)):
        raise RuntimeError(
            "verbatim_report internal length mismatch: "
            f"{len(longest)=} {len(best_candidate)=} "
            f"{len(matched_fraction)=} {len(q_texts)=}"
        )

    n_any = int((longest_arr > 0).sum())
    n_above_boilerplate = int((longest_arr > BOILERPLATE_CEILING).sum())
    n_long = int((longest_arr >= 3 * BOILERPLATE_CEILING).sum())

    return {
        "seed": seed,
        "boilerplate_ceiling": BOILERPLATE_CEILING,
        "n_queries": len(q_texts),
        "n_with_any_exact_match": n_any,
        "n_above_boilerplate": n_above_boilerplate,
        "n_long_copies": n_long,
        "fraction_with_any_exact_match": n_any / len(q_texts) if q_texts else 0.0,
        "fraction_above_boilerplate": (
            n_above_boilerplate / len(q_texts) if q_texts else 0.0
        ),
        "fraction_long_copies": n_long / len(q_texts) if q_texts else 0.0,
        "longest_span": {
            "max": int(longest_arr.max()) if longest_arr.size else 0,
            "median": float(np.median(longest_arr)) if longest_arr.size else 0.0,
            "p90": float(np.percentile(longest_arr, 90)) if longest_arr.size else 0.0,
            "p99": float(np.percentile(longest_arr, 99)) if longest_arr.size else 0.0,
        },
        "mean_matched_fraction": (
            float(np.mean(matched_fraction)) if matched_fraction else 0.0
        ),
        "top_matches": [
            {
                "query_id": queries[i].record_id,
                "longest_span": int(longest[i]),
                "matched_fraction": float(matched_fraction[i]),
                "best_candidate_id": best_candidate[i],
            }
            for i in np.argsort(-longest_arr)[:top_matches_per_query]
            if longest[i] > 0
        ],
        # full per-query rows, so attribution can be computed downstream
        # without repeating this scan
        "per_query": [
            {
                "query_id": queries[i].record_id,
                "longest_span": int(longest[i]),
                "matched_fraction": float(matched_fraction[i]),
                "best_candidate_id": best_candidate[i],
            }
            for i in range(len(q_texts))
        ],
    }


def span_length_distribution(
    queries: Sequence,
    candidates: Sequence,
    *,
    lengths: Sequence[int] = (10, 20, 40, 60, 100, 200),
) -> dict[int, float]:
    """Fraction of queries sharing an exact span of at least each length.

    A single curve that answers "at what length does copying stop looking like
    boilerplate". Built by seeding at each length independently, so the values
    are exact for that length and not inherited from a coarser search.
    """
    out: dict[int, float] = {}
    for n in lengths:
        scores, meta = verbatim_scores(queries, candidates, n=n)
        out[int(n)] = float(meta["fraction_queries_with_match"])
    return out


def null_span_distribution(
    records: Sequence,
    *,
    seed: int = DEFAULT_SEED,
    n_controls: int = 40,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Longest shared span between records that are known not to be related.

    Swedish clinical notes reuse long standard passages, so a short match
    is expected even between unrelated patients. Without this baseline the
    verbatim statistic is uninterpretable: it would call every template a copy.

    The index is built once and self-matches are skipped during the scan, which
    is what makes this affordable rebuilding a 10^7-entry index per control
    record turned a twenty-pair baseline into a twelve-minute job.
    """
    rng = rng or np.random.default_rng(0)
    texts = [r.text for r in records]
    n = min(n_controls, len(records))
    sample = [int(x) for x in rng.choice(len(records), size=n, replace=False)]

    index = _ngram_index(texts, seed, with_positions=True)

    spans: list[int] = []
    for idx in sample:
        own = texts[idx]
        best = 0
        limit = len(own) - seed + 1
        for pos in range(limit):
            key = _stable_hash(own[pos : pos + seed])
            for j, start in index.get(key, ()):
                if j == idx:
                    continue # a record must not be its own control
                best = max(best, _extend(own, pos, texts[j], start, seed))
        spans.append(best)

    arr = np.asarray(spans, dtype=float)
    return {
        "seed": seed,
        "n_controls": len(spans),
        "median": float(np.median(arr)) if arr.size else 0.0,
        "p90": float(np.percentile(arr, 90)) if arr.size else 0.0,
        "p99": float(np.percentile(arr, 99)) if arr.size else 0.0,
        "max": int(arr.max()) if arr.size else 0,
        "spans": [int(s) for s in spans],
    }


def span_thresholds(
    per_query: Sequence[dict[str, Any]],
    *,
    null_max: int,
    thresholds: Sequence[int] = (0, 250, 300, 400),
) -> dict[str, Any]:
    """How many queries clear each span length, relative to the null ceiling.

    Takes the rows :func: verbatim_report already computed rather than
    rescanning the corpus, that scan is the single most expensive thing this
    module does and doing it twice to produce a table was pure waste.

    null_max is inserted automatically when it is not already listed: a
    span longer than the longest one unrelated records ever share is the
    threshold at which "copying" stops being explainable as boilerplate.
    """
    ordered = sorted({0, int(null_max), *(int(t) for t in thresholds)})
    n = len(per_query)
    out: dict[str, Any] = {}
    for thr in ordered:
        sel = [row for row in per_query if row["longest_span"] >= thr]
        out[str(thr)] = {
            "n": len(sel),
            "fraction_of_queries": len(sel) / n if n else 0.0,
        }
    return out
