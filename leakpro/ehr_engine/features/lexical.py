"""Lexical similarity spaces.

TF-IDF over character and word n-grams. No model download, no network.

Character n-grams are the workhorse: Swedish clinical text shares long
morphological runs (blodtrycksbehandling, förcdryckelse) and typos,
which word boundaries throw away.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from leakpro.ehr_engine.data.canonical import CanonicalRecord
from leakpro.ehr_engine.data.normalize import normalize_text


@dataclass
class TextSpace:
    """A fitted TF-IDF space with a cosine-similarity query interface."""

    name: str
    vectorizer: TfidfVectorizer
    _corpus_size: int = field(default=0, repr=False)

    # ------------------- construction --------------------------
    @classmethod
    def char_ngrams(
        cls,
        name: str = "char3-5",
        ngram_range: tuple[int, int] = (3, 5),
        min_df: int = 2,
        max_features: int | None = 200_000,
    ) -> "TextSpace":
        """Build a space over character n-grams (default range 3-5)."""
        vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=ngram_range,
            min_df=min_df,
            max_features=max_features,
            sublinear_tf=True,
            norm="l2",
            lowercase=False, # normalization already casefolds
        )
        return cls(name=name, vectorizer=vec)

    @classmethod
    def word_ngrams(
        cls,
        name: str = "word1-2",
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 2,
        max_features: int | None = 200_000,
    ) -> "TextSpace":
        """Build a space over word n-grams (default range 1-2)."""
        vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=ngram_range,
            min_df=min_df,
            max_features=max_features,
            sublinear_tf=True,
            norm="l2",
            lowercase=False,
        )
        return cls(name=name, vectorizer=vec)

    # --------------------- fit / transform --------------------------------
    def fit(self, texts: Sequence[str]) -> "TextSpace":
        """Fit the underlying TF-IDF vectorizer on ``texts``."""
        self.vectorizer.fit(_prep(texts))
        self._corpus_size = len(texts)
        return self

    def fit_transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        """Fit on ``texts`` and return their sparse matrix."""
        self.fit(texts)
        return self.transform(texts)

    def transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        """Vectorise ``texts`` with the fitted vectorizer."""
        return self.vectorizer.transform(_prep(texts))

    # ----------------------- query ------------------------
    def similarity(self, queries: Sequence[str], candidates: Sequence[str]) -> np.ndarray:
        """Dense ``(len(queries), len(candidates))`` cosine matrix."""
        q = self.transform(queries)
        c = self.transform(candidates)
        return cosine_similarity(q, c)

    def similarity_from_matrix(
        self, query_matrix: sparse.csr_matrix, candidate_matrix: sparse.csr_matrix
    ) -> np.ndarray:
        """Cosine similarity between two pre-vectorised sparse matrices."""
        return cosine_similarity(query_matrix, candidate_matrix)

    @property
    def vocab_size(self) -> int:
        """Vocabulary size; 0 before fit."""
        try:
            return len(self.vectorizer.vocabulary_)
        except AttributeError:
            return 0


def _prep(texts: Sequence[str]) -> list[str]:
    return [normalize_text(t) for t in texts]


def build_spaces(
    char_range: tuple[int, int] = (3, 5),
    word_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
) -> dict[str, TextSpace]:
    """The default lexical tier: character and word spaces, unfitted."""
    return {
        "char": TextSpace.char_ngrams(
            name=f"char{char_range[0]}-{char_range[1]}", ngram_range=char_range, min_df=min_df
        ),
        "word": TextSpace.word_ngrams(
            name=f"word{word_range[0]}-{word_range[1]}", ngram_range=word_range, min_df=min_df
        ),
    }


def texts_of(records: Iterable) -> list[str]:
    """Normalised full-journal text for a sequence of canonical records."""
    return [normalize_text(r.text) for r in records]


def section_texts_of(records: Iterable) -> list[str]:
    """Normalized text of every section, in document order across records.

    The unit the embedding tier should encode. Whole journals blow past the
    encoder's token limit and the tail is silently discarded; sections do not.
    """
    return [
        normalize_text(section.text)
        for record in records
        for _, section in record.iter_sections()
    ]


def sections_by_heading_of(record: CanonicalRecord) -> dict[str, str]:
    """Heading -> normalised section bodies (concatenated across notes)."""
    out: dict[str, list[str]] = {}
    for _, section in record.iter_sections():
        heading = section.heading.strip()
        if heading and section.text:
            out.setdefault(heading, []).append(section.text)
    return {h: " ".join(v) for h, v in out.items()}
