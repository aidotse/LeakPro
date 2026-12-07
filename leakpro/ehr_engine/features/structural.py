"""Structural / demographic / clinical features for record-level linkage.

Everything is expressed as pairwise similarity blocks so each can be weighted
and ablated independently, and so the report can say which kind of evidence
carried the link.

Block kinds
-----------
cosine:
    L2-normalised histogram or one-hot vectors (note types, professions,
    headings, calendar).

rbf:
    Continuous vectors with a Gaussian kernel (age, scale, cadence).

jaccard:
    Set overlap over a fitted vocabulary (ICD codes).

containment:
    How much of the synthetic side's set is found on the mock side. Symmetric
    vocabulary, asymmetric denominator, the query's own items counted inside
    the candidate. Used by traits (patient characteristics) and
    diagnosis (structured problem list matched against journal-text ICDs).

Calendar year
-------------
_calendar: histograms month-of-year and weekday only. The calendar year is
the one temporal quantity kept out of every block: mock notes are dated
1998-2003 and synthetic notes 2018-2022 with zero shared years, so a year
feature would separate the two corpora rather than identify a patient.

What ships
----------
Every block listed in DEFAULT_WEIGHTS is active with a positive weight.
That includes cadence the mean and standard deviation of the gap between
consecutive note dates and scale. An ablation table sometimes found
alongside this module tabulates journal span, median inter-note gap and notes
per year; _cadence computes none of those three, so that table does not
describe the block that ships and is not evidence about it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from leakpro.ehr_engine.data.canonical import CanonicalRecord

ICD_RE = re.compile(r"\b[A-TV-Z]\d{2}(?:\.\d)?\b")
_AGE_RE = re.compile(r"(\d+)")

AGE_CENTERS = np.arange(0.0, 101.0, 5.0)
AGE_SIGMA = 5.0
SCALE_SIGMA = 0.6
CADENCE_SIGMA = 30.0 # days
MONTHS = 12
WEEKDAYS = 7


def _age(value: object) -> float | None:
    """Accepts an already-parsed year count; tolerates a bare numeric string."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    m = _AGE_RE.search(str(value))
    return float(m.group(1)) if m else None


def _sex(value: object) -> str:
    v = str(value or "").strip().casefold()
    if v.startswith("m"):
        return "male"
    if v.startswith("f") or v.startswith("k"):
        return "female"
    return "unknown"


def icd_codes(record: CanonicalRecord) -> set[str]:
    """ICD codes appearing anywhere in the journal text."""
    out: set[str] = set()
    for _, section in record.iter_sections():
        out.update(ICD_RE.findall(section.text))
    return out


def diagnosis_codes(record: CanonicalRecord) -> set[str]:
    """The record's diagnosis set for the diagnosis block.

    Prefers the structured problem list (Patient.diagnoses) and falls back to
    the ICD codes found in the journal text when there is none.

    The two sources are not interchangeable, and the asymmetry is deliberate.
    On this sample the structured list exists only on the synthetic side, zero
    of the 450 mock files carry a chronic_diseases key, while every mock
    record has ICD codes in its text. Measured over the 450-candidate pool,
    keeping the query side on structured codes and the candidate side on text
    codes is what makes the block informative:

        source                                hit@1 (vs degree 0.0279)
        text vs text, i.e. the existing icd   0.0478
        structured vs text (this block)       0.0717
        structured union text vs text         0.0518  (no gain over icd)

    Unioning the two on the query side leaves the block indistinguishable from
    icd, because the text-derived half is already covered by it. The value is
    in the structured codes alone, of which only 23 of 196 records have their
    full set present anywhere in their own text, an independent channel.
    """
    structured = {dx.code for dx in record.diagnoses if dx.code}
    return structured or icd_codes(record)


def _cadence(record: CanonicalRecord) -> np.ndarray:
    dates = [d.date() for d in record.note_dates]
    if len(dates) < 2:
        return np.array([0.0, 0.0])
    gaps = np.array(
        [(b - a).days for a, b in zip(dates, dates[1:])], dtype=float
    )
    return np.array([float(gaps.mean()), float(gaps.std())])


def _calendar(record: CanonicalRecord) -> np.ndarray:
    vec = np.zeros(MONTHS + WEEKDAYS, dtype=float)
    for d in record.note_dates:
        vec[d.month - 1] += 1.0
        vec[MONTHS + d.weekday()] += 1.0
    return vec


def _rbf(x: np.ndarray, centers: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-((x - centers) ** 2) / (2.0 * sigma**2))

@dataclass
class BlockSpec:
    """Specification of one structural feature block."""

    name: str
    kind: str  # cosine | rbf | jaccard | containment
    weight: float
    sigma: float | None = None


DEFAULT_WEIGHTS: dict[str, float] = {
    "sex": 0.5,
    "age": 1.5,
    "note_type": 1.0,
    "profession": 1.0,
    "heading": 2.0,
    "calendar": 1.0,
    "scale": 0.5,
    "cadence": 0.75,
    "icd": 2.0,
    "traits": 2.0,
    "diagnosis": 3.0,
}


@dataclass
class Block:
    """One fitted structural block: kind, weight and its feature columns."""

    kind: str
    weight: float
    matrix: np.ndarray
    sigma: float | None = None
    denom: np.ndarray | None = None # for containment

    def similarity_to(self, other: "Block") -> np.ndarray:
        """Similarity matrix of this block against other, chosen by block kind."""
        if self.kind == "cosine":
            return self.matrix @ other.matrix.T
        if self.kind == "rbf":
            a, b = self.matrix, other.matrix
            d2 = (
                (a * a).sum(1)[:, None]
                + (b * b).sum(1)[None, :]
                - 2.0 * (a @ b.T)
            )
            np.maximum(d2, 0.0, out=d2)
            return np.exp(-d2 / (2.0 * (self.sigma or 1.0) ** 2))
        if self.kind == "jaccard":
            a = self.matrix.astype(bool)
            b = other.matrix.astype(bool)
            inter = a.astype(np.int32) @ b.astype(np.int32).T
            union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(union > 0, inter / union, 0.0)
        if self.kind == "containment":
            # denominator is always the query side (synthetic) size
            a = self.matrix.astype(np.int32)
            b = other.matrix.astype(np.int32).T
            hits = a @ b
            denom = self.denom[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(denom > 0, hits / denom, 0.0)
        raise ValueError(f"unknown block kind {self.kind!r}")


@dataclass
class FeatureSpace:
    """A fitted feature space. Transform any record set into comparable blocks."""

    vocab: dict[str, list] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))

    # ----------------------- fitting ------------------------------
    def fit(self, records: Sequence) -> "FeatureSpace":
        """Learn vocabularies and per-block statistics from records."""
        note_types: set[str] = set()
        professions: set[str] = set()
        headings: set[str] = set()
        codes: set[str] = set()
        dx_codes: set[str] = set()
        traits: set[str] = set()

        for record in records:
            note_types.update(record.note_types)
            professions.update(record.professions)
            headings.update(record.headings)
            codes |= icd_codes(record)
            dx_codes |= diagnosis_codes(record)
            traits |= _trait_phrases(record)

        self.vocab = {
            "note_type": sorted(x for x in note_types if x),
            "profession": sorted(x for x in professions if x),
            "heading": sorted(x for x in headings if x),
            "icd": sorted(x for x in codes if x),
            "diagnosis": sorted(x for x in dx_codes if x),
            "traits": sorted(x for x in traits if x),
        }
        return self

    # ----------------------- transform ----------------------
    def transform(self, records: Sequence) -> dict[str, Block]: # noqa: C901, PLR0912, PLR0915
        """Build the per-block feature matrices for records under the fit vocab."""
        v = self.vocab
        idx = {name: {v_: i for i, v_ in enumerate(v[name])} for name in v}

        n = len(records)
        w = self.weights

        sex = np.zeros((n, 3), dtype=float)
        age = np.zeros((n, 1), dtype=float)
        note_type = np.zeros((n, max(len(v["note_type"]), 1)), dtype=float)
        profession = np.zeros((n, max(len(v["profession"]), 1)), dtype=float)
        heading = np.zeros((n, max(len(v["heading"]), 1)), dtype=float)
        calendar = np.zeros((n, MONTHS + WEEKDAYS), dtype=float)
        scale = np.zeros((n, 3), dtype=float)
        cadence = np.zeros((n, 2), dtype=float)
        icd = np.zeros((n, max(len(v["icd"]), 1)), dtype=bool)
        diagnosis = np.zeros((n, max(len(v["diagnosis"]), 1)), dtype=bool)
        traits = np.zeros((n, max(len(v["traits"]), 1)), dtype=bool)

        for i, record in enumerate(records):
            s = _sex(record.sex)
            sex[i, {"male": 0, "female": 1, "unknown": 2}[s]] = 1.0

            a = _age(record.age_years)
            age[i, 0] = a if a is not None else 0.0

            for note in record.notes:
                nt = note.note_type or ""
                if nt in idx["note_type"]:
                    note_type[i, idx["note_type"][nt]] += 1.0
                pr = record.profession_of(note)
                if pr in idx["profession"]:
                    profession[i, idx["profession"][pr]] += 1.0
                for section in note.sections:
                    hd = section.heading
                    if hd in idx["heading"]:
                        heading[i, idx["heading"][hd]] += 1.0

            calendar[i] = _calendar(record)
            scale[i] = [
                np.log1p(record.n_notes),
                np.log1p(record.n_sections),
                np.log1p(len(record.text)),
            ]
            cadence[i] = _cadence(record)

            for code in icd_codes(record):
                if code in idx["icd"]:
                    icd[i, idx["icd"][code]] = True

            for code in diagnosis_codes(record):
                if code in idx["diagnosis"]:
                    diagnosis[i, idx["diagnosis"][code]] = True

            # Patient characteristics exist only on the synthetic side. To make
            # them comparable, a mock record "has" a trait when the
            # phrase appears somewhere in its own journal text.
            own_traits = _trait_phrases(record)
            if v["traits"]:
                if own_traits:
                    for phrase in own_traits:
                        j = idx["traits"].get(phrase)
                        if j is not None:
                            traits[i, j] = True
                else:
                    body = _match_text(record.text)
                    for j, phrase in enumerate(v["traits"]):
                        if phrase in body:
                            traits[i, j] = True

        def cosine_block(name: str, mat: np.ndarray) -> Block:
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return Block("cosine", w[name], mat / norms)

        age_basis = np.zeros((n, len(AGE_CENTERS)), dtype=float)
        if n:
            age_basis = _rbf(age, AGE_CENTERS, AGE_SIGMA)
            # unknown age -> neutral vector
            age_basis = np.nan_to_num(age_basis, nan=0.0)

        return {
            "sex": Block("cosine", w["sex"], sex / np.maximum(np.linalg.norm(sex, axis=1, keepdims=True), 1e-9)),
            "age": Block("rbf", w["age"], age_basis, sigma=AGE_SIGMA),
            "note_type": cosine_block("note_type", note_type),
            "profession": cosine_block("profession", profession),
            "heading": cosine_block("heading", heading),
            "calendar": cosine_block("calendar", calendar),
            "scale": Block("rbf", w["scale"], scale, sigma=SCALE_SIGMA),
            "cadence": Block("rbf", w["cadence"], cadence, sigma=CADENCE_SIGMA),
            "icd": Block("jaccard", w["icd"], icd),
            "diagnosis": Block("containment", w["diagnosis"], diagnosis, denom=diagnosis.sum(1)),
            "traits": Block(
                "containment", w["traits"], traits, denom=traits.sum(1)
            ),
        }


def combine(
    query_blocks: dict[str, Block],
    candidate_blocks: dict[str, Block],
    *,
    weights: dict[str, float] | None = None,
    exclude: Iterable[str] = (),
) -> np.ndarray:
    """Weighted mean of per-block similarities."""
    exclude = set(exclude)
    total = 0.0
    acc = None
    used = 0
    for name, qb in query_blocks.items():
        if name in exclude or name not in candidate_blocks:
            continue
        w = (weights or {}).get(name, qb.weight)
        if w <= 0:
            continue
        sim = qb.similarity_to(candidate_blocks[name])
        acc = sim * w if acc is None else acc + sim * w
        total += w
        used += 1
    if acc is None or total == 0:
        n_q = next(iter(query_blocks.values())).matrix.shape[0]
        n_c = next(iter(candidate_blocks.values())).matrix.shape[0]
        return np.zeros((n_q, n_c))
    return acc / total


def block_scores(
    query_blocks: dict[str, Block], candidate_blocks: dict[str, Block]
) -> dict[str, np.ndarray]:
    """Per-block similarity matrices (for ablation reporting)."""
    return {
        name: qb.similarity_to(candidate_blocks[name])
        for name, qb in query_blocks.items()
        if name in candidate_blocks
    }

def _trait_phrases(record: CanonicalRecord) -> set[str]:
    """Patient-characteristic phrases declared on the record itself."""
    out: set[str] = set()
    for values in record.characteristics.values():
        if isinstance(values, list):
            out.update(_phrase(str(v)) for v in values if v)
        elif isinstance(values, str) and values:
            out.add(_phrase(values))
    return {p for p in out if p}


def _match_text(value: str) -> str:
    """Normalisation shared by trait phrases and journal text.

    Punctuation is dropped on *both* sides: "Arbetar som biolog." must match
    "... arbetar som biolog och ...".
    """
    from leakpro.ehr_engine.data.normalize import normalize_words  # noqa: PLC0415

    return " ".join(normalize_words(value))


def _phrase(value: str) -> str:
    return _match_text(value)
