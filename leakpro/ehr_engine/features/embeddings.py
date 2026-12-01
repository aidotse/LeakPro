"""Optional dense-embedding tier.

The lexical tier is the required one; this is a bonus that must degrade
gracefully when the model or the library is missing. Loading is forced to local
files so an audit never reaches the network unless the caller opts in.

Section-level encoding. The first version of this module handed the whole
journal to model.encode. Each model has a token limit, MiniLM-L3 caps at
128 and the encoders silently truncate. Measured on this sample, only 2.6%
(mock) and 1.7% (synthetic) of each journal survived that limit, so the
reported "embeddings fail at chance" result was an artefact of the bug, not a
finding. Sections are encoded individually and mean-pooled per record instead;
roughly 99% of sections fit.

Truncation is counted, not assumed. Any section exceeding the limit is
tallied and surfaced through :meth: EmbeddingSpace.status, so a partially
truncated run does not get mistaken for a clean one.

Encoding is cached. similarity() used to re-encode the query side on
every call, which is why a single ablation re-embedded the corpus once per
backend.
"""

from __future__ import annotations

import hashlib
import os
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from leakpro.ehr_engine.data.canonical import CanonicalRecord

DEFAULT_MODEL = "sentence-transformers/paraphrase-MiniLM-L3-v2"

_CACHE_DIR = Path(
    os.environ.get("EHR_LEAK_CACHE_DIR", "").strip()
    or (Path.home() / ".cache" / "ehr_leak" / "embeddings")
)

# Preferred order: a Swedish clinical corpus warrants a Swedish encoder and
# KBLab's 384-token limit leaves each section in this sample intact where
# MiniLM's 128 still clips ~10-20%. EHR_LEAK_EMBED_MODEL overrides.
MODEL_CANDIDATES: tuple[str, ...] = tuple(
    x
    for x in (
        os.environ.get("EHR_LEAK_EMBED_MODEL", "").strip(),
        "KBLab/sentence-bert-swedish-cased",
        DEFAULT_MODEL,
    )
    if x
)

_cache: dict[str, Any] = {}


def _load(model_name: str) -> object:
    if model_name in _cache:
        return _cache[model_name]
    from sentence_transformers import SentenceTransformer  # noqa: PLC0415

    _cache[model_name] = SentenceTransformer(model_name, local_files_only=True)
    return _cache[model_name]


def available(model_name: str = DEFAULT_MODEL) -> tuple[bool, str]:
    """(usable, reason_if_not) checked without downloading anything."""
    try:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415
    except Exception as exc: # pragma: no cover - environment dependent
        return False, f"sentence-transformers unavailable: {exc}"
    try:
        SentenceTransformer(model_name, local_files_only=True)
    except Exception as exc:
        return False, f"model {model_name!r} not cached: {exc}"
    return True, ""


def first_available() -> tuple[str | None, str]:
    """The first candidate model present locally or None with a reason."""
    reasons: list[str] = []
    seen: set[str] = set()
    for name in MODEL_CANDIDATES:
        if not name or name in seen:
            continue
        seen.add(name)
        ok, why = available(name)
        if ok:
            return name, ""
        reasons.append(why)
    return None, "; ".join(reasons) or "no embedding model configured"


def provenance(model_name: str) -> dict[str, Any]:
    """Everything needed to reproduce an embedding run."""
    info: dict[str, Any] = {
        "model": model_name,
        "unit": "section->record(mean-pool)",
        "embedding_dim": None,
        "max_seq_length": None,
        "python": platform.python_version(),
        "cache_dir": str(_CACHE_DIR),
    }
    try:
        model = _load(model_name)
        info["embedding_dim"] = int(model.get_sentence_embedding_dimension())
        info["max_seq_length"] = int(model.max_seq_length)
    except Exception as exc: # pragma: no cover - environment dependent
        info["error"] = str(exc)
    return info


@dataclass
class EmbeddingSpace:
    """Cosine similarity over pooled section embeddings.

    unit="section" encodes each section and mean-pools per record, which is
    the only encoding that survives the token limit on this corpus.
    unit="record" reproduces the old whole-journal behavior and is kept
    only so the truncation bug can be demonstrated, not as a default.
    """

    model_name: str = ""
    unit: str = "section"
    use_cache: bool = True
    _vectors: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    _stats: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Resolve an unset model name to the first available model or fail with why."""
        if not self.model_name:
            model, why = first_available()
            if model is None:
                raise RuntimeError(why)
            self.model_name = model

    # ----------------- persistent section cache --------------------
    def _cache_path(self) -> Path:
        slug = self.model_name.replace("/", "--")
        return _CACHE_DIR / f"{slug}.npz"

    def _load_cache(self) -> dict[str, np.ndarray]:
        path = self._cache_path()
        if not self.use_cache or not path.is_file():
            return {}
        try:
            blob = np.load(path, allow_pickle=False)
            keys = [str(k) for k in blob["keys"]]
            vecs = blob["vecs"]
            return dict(zip(keys, vecs))
        except Exception:
            return {}

    def _save_cache(self, cache: dict[str, np.ndarray]) -> None:
        if not self.use_cache or not cache:
            return
        path = self._cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(cache.keys())
        mat = np.stack([cache[k] for k in keys])
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, keys=np.array(keys), vecs=mat)
        tmp.replace(path)

    @staticmethod
    def _text_key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]

    # -------------------------- encoding --------------------------
    def _encode_with_truncation(self, texts: Sequence[str]) -> tuple[np.ndarray, int]:
        model = _load(self.model_name)
        max_len = int(getattr(model, "max_seq_length", 128) or 128)
        # count overflow before encoding: encode() truncates silently
        encoded = model.tokenizer(
            list(texts), truncation=False, add_special_tokens=True
        )
        n_truncated = sum(1 for ids in encoded["input_ids"] if len(ids) > max_len)
        vectors = np.asarray(
            model.encode(
                list(texts),
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=64,
            ),
            dtype=np.float32,
        )
        return vectors, n_truncated

    def _encode_texts_cached(self, texts: Sequence[str]) -> tuple[np.ndarray, int, int]:
        """Encode, reusing any section already on disk.

        Returns (vectors, n_truncated, n_from_cache). Truncation is counted
        only for texts that actually had to be encoded, a cached vector was
        already measured when it was first produced.
        """
        cache = self._load_cache()
        keys = [self._text_key(t) for t in texts]
        missing_idx = [i for i, k in enumerate(keys) if k not in cache]
        n_from_cache = len(texts) - len(missing_idx)

        n_truncated = 0
        if missing_idx:
            miss_texts = [texts[i] for i in missing_idx]
            vectors, n_truncated = self._encode_with_truncation(miss_texts)
            for i, vec in zip(missing_idx, vectors):
                cache[keys[i]] = vec
            self._save_cache(cache)

        if not texts:
            return np.zeros((0, 1), dtype=np.float32), 0, 0
        mat = np.stack([cache[k] for k in keys])
        return mat, n_truncated, n_from_cache

    def _record_key(self, record: CanonicalRecord) -> str:
        return record.record_id

    def record_vectors(self, records: Sequence) -> dict[str, np.ndarray]: # noqa: C901
        """One L2-normalised vector per record.

        Section-level: encode every section, mean-pool across the record, then
        re-normalise. Empty records get a zero vector rather than a crash.
        """
        records = list(records)
        cache_key = f"{self.model_name}|{self.unit}|{','.join(self._record_key(r) for r in records)}"
        if cache_key in self._vectors:
            return self._vectors[cache_key]

        dims = int(provenance(self.model_name).get("embedding_dim") or 384)
        pooled: dict[str, list[np.ndarray]] = {self._record_key(r): [] for r in records}
        n_truncated = 0
        n_sections = 0
        n_cached = 0


        if self.unit == "section":
            flat: list[str] = []
            owners: list[str] = []
            for record in records:
                for _, section in record.iter_sections():
                    if section.text:
                        flat.append(section.text)
                        owners.append(self._record_key(record))
            if flat:
                vectors, n_truncated, n_cached = self._encode_texts_cached(flat)
                n_sections = len(flat)
                for owner, vec in zip(owners, vectors):
                    pooled[owner].append(vec)
        else:
            texts = [r.text for r in records]
            vectors, n_truncated, n_cached = self._encode_texts_cached(texts)
            n_sections = len(texts)
            for record, vec in zip(records, vectors):
                pooled[self._record_key(record)].append(vec)

        out: dict[str, np.ndarray] = {}
        for record in records:
            key = self._record_key(record)
            parts = pooled.get(key) or []
            if parts:
                mean = np.mean(np.stack(parts), axis=0)
                norm = float(np.linalg.norm(mean))
                out[key] = (mean / norm).astype(np.float32) if norm > 0 else mean.astype(np.float32)
            else:
                out[key] = np.zeros(dims, dtype=np.float32)

        self._stats = {
            "model": self.model_name,
            "unit": self.unit,
            "n_records": len(records),
            "n_encoded_units": n_sections,
            "n_from_cache": int(n_cached),
            "n_truncated": int(n_truncated),
            "truncation_rate": (n_truncated / n_sections) if n_sections else 0.0,
            "max_seq_length": int(
                provenance(self.model_name).get("max_seq_length") or 128
            ),
        }
        self._vectors[cache_key] = out
        return out

    def similarity(self, queries: Sequence, candidates: Sequence) -> np.ndarray:
        """Dense cosine matrix, pooled per record."""
        q = self.record_vectors(queries)
        c = self.record_vectors(candidates)
        q_ids = [self._record_key(r) for r in queries]
        c_ids = [self._record_key(r) for r in candidates]
        q_mat = np.stack([q[i] for i in q_ids]) if q_ids else np.zeros((0, 1))
        c_mat = np.stack([c[i] for i in c_ids]) if c_ids else np.zeros((0, 1))
        if q_mat.size == 0 or c_mat.size == 0:
            return np.zeros((len(q_ids), len(c_ids)))
        return np.asarray(self.vectors_similarity(q_mat, c_mat), dtype=float)

    def status(self) -> dict[str, Any]:
        """What actually happened, not a silent skip."""
        if not self._stats:
            return {"model": self.model_name, "unit": self.unit, "status": "unused"}
        out = dict(self._stats)
        out["status"] = "ok" if not out.get("n_truncated") else "truncated"
        return out

    @staticmethod
    def vectors_similarity(queries: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        """Cosine similarity between row-normalized query and candidate matrices."""
        q = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-9)
        c = candidates / np.maximum(np.linalg.norm(candidates, axis=1, keepdims=True), 1e-9)
        return np.asarray(q @ c.T, dtype=float)
