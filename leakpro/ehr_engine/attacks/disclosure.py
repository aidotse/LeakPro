"""Disclosure attacks that need no answer key.

These three do not use lineage, which is why they are the
cleanest TM-2 results, the adversary holds the synthetic set plus a handful
of facts about one person and nothing else.

attribute_inference:
    Train on the synthetic population, try to recover a held-out attribute of
    real records from the attributes that are visible. Wrapper around
    LeakPro's vendored InferenceEvaluator.

singling_out:
    Can predicates learned from the synthetic set single out an unusual real
    record? Wrapper around SinglingOutEvaluator.

Both evaluators draw from a seeded stream derived from the engine's seed
config, so two runs of the same code on the same data agree
(unseeded draws historically moved a finding across a severity band).
Both still run repeatedly, each repetition consumes a different child
seed and report the mean with a spread rather than a single draw; see
:func: _aggregate_reps.

k_anonymity:
    How many records share each record's quasi-identifier tuple? Reported for
    both datasets so the shift is visible.

Absolute calendar year is excluded from this QID table and from the
structural feature blocks: mock notes are dated 1998-2003 and synthetic notes
2018-2022, so a year column would let the model separate the two datasets
instead of learning anything about patients. Year is still measured once as
its own absolute temporal row and is not fused into any other
representation. Frequency features stay in scope: n_notes here,
elapsed / gaps/normalized in the temporal rows, cadence in the
structural block.
"""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from leakpro.ehr_engine.features.structural import icd_codes

CATEGORICAL = ("sex", "top_profession", "top_note_type", "top_heading")
NUMERIC = ("age", "n_notes", "n_sections", "n_chars", "n_headings", "n_icd")
FEATURE_COLUMNS = list(CATEGORICAL) + list(NUMERIC)


def _rep_seed(base: int, rep: int) -> int:
    """Stable child seed for repetition rep of a base seed.

    SeedSequence decorrelates adjacent entropy sequences; the plain uint32
    result is process-independent (no Python hash()).
    """
    return int(np.random.SeedSequence([int(base), int(rep)]).generate_state(1, dtype=np.uint32)[0])


def _top(values: Iterable[str]) -> str:
    counts = Counter(v for v in values if v)
    if not counts:
        return ""
    best = max(counts.values())
    return sorted(k for k, v in counts.items() if v == best)[0]


def feature_table(records: Sequence) -> pd.DataFrame:
    """Flat adversary-visible table, one row per record.

    This is the view a conventional tabular pipeline would see. Each column is
    derived from the canonical model, so it is the same table whichever adapter
    produced the records the LeakPro-compatible projection down the
    foreign-key chain to one row per subject.
    """
    rows = []
    for record in records:
        sections = [s for _, s in record.iter_sections()]
        text = " ".join(s.text for s in sections)

        sex = (record.sex or "").lower()
        sex_val = {"male": "male", "female": "female"}.get(sex, "unknown")

        rows.append(
            {
                "record_id": record.record_id,
                "sex": sex_val,
                "age": record.age_years if record.age_years is not None else np.nan,
                "top_profession": _top(record.profession_of(n) for n in record.notes),
                "top_note_type": _top(n.note_type or "" for n in record.notes),
                "top_heading": _top(s.heading for s in sections),
                "n_notes": record.n_notes,
                "n_sections": record.n_sections,
                "n_chars": len(text),
                "n_headings": len({s.heading for s in sections}),
                "n_icd": len(icd_codes(record)),
            }
        )
    frame = pd.DataFrame(rows)
    for col in CATEGORICAL:
        frame[col] = frame[col].astype("category")
    for col in NUMERIC:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame.drop(columns=["record_id"])


def _require(frame: pd.DataFrame, cols: Sequence[str], label: str) -> None:
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing columns {missing}")


def attribute_inference(
    ori: pd.DataFrame,
    syn: pd.DataFrame,
    aux_cols: Sequence[str],
    secret: str,
    *,
    regression: bool = False,
    n_attacks: int | None = None,
    confidence_level: float = 0.95,
    n_jobs: int = -2,
    n_reps: int = 1,
    seed: int | None = None,
) -> dict:
    """LeakPro's inference evaluator over our two feature tables.

    n_reps repeats the whole attack over distinct child seeds
    (SeedSequence([seed, i])) and reports the mean a single draw can
    land on either side of a severity threshold. seed=None keeps the
    legacy unseeded behaviour.
    """
    reps = [
        _attribute_inference_once(
            ori,
            syn,
            aux_cols,
            secret,
            regression=regression,
            n_attacks=n_attacks,
            confidence_level=confidence_level,
            n_jobs=n_jobs,
            seed=None if seed is None else _rep_seed(seed, i),
        )
        for i in range(max(1, int(n_reps)))
    ]
    return _aggregate_reps(reps)


def _attribute_inference_once(
    ori: pd.DataFrame,
    syn: pd.DataFrame,
    aux_cols: Sequence[str],
    secret: str,
    *,
    regression: bool = False,
    n_attacks: int | None = None,
    confidence_level: float = 0.95,
    n_jobs: int = -2,
    seed: int | None = None,
) -> dict:
    """A single attribute-inference draw (fixed child seed when seeded)."""
    from leakpro.ehr_engine.paths import ensure_leakpro_importable  # noqa: PLC0415

    ensure_leakpro_importable()
    from leakpro.synthetic_data_attacks.anonymeter.evaluators.inference_evaluator import (  # noqa: PLC0415
        InferenceEvaluator,
    )

    _require(ori, list(aux_cols) + [secret], "ori")
    _require(syn, list(aux_cols) + [secret], "syn")
    effective_aux = [c for c in aux_cols if c != secret]
    if not effective_aux:
        raise ValueError("aux_cols must contain at least one column besides the secret")
    clean_ori = ori[effective_aux + [secret]].dropna()
    clean_syn = syn[effective_aux + [secret]].dropna()
    if clean_ori.empty or clean_syn.empty:
        raise ValueError("no complete rows available for inference")

    kwargs: dict = {
        "ori": clean_ori,
        "syn": clean_syn,
        "aux_cols": effective_aux,
        "secret": secret,
        "regression": regression,
        "confidence_level": confidence_level,
        "n_jobs": n_jobs,
        "seed": seed,
    }
    if n_attacks is not None:
        kwargs["n_attacks"] = int(min(n_attacks, len(clean_ori), len(clean_syn)))
    evaluator = InferenceEvaluator(**kwargs)
    results = evaluator.evaluate()
    return _result_dict(
        evaluator,
        results,
        secret=secret,
        aux_cols=effective_aux,
        requested_aux_cols=list(aux_cols),
    )


def singling_out(
    ori: pd.DataFrame,
    syn: pd.DataFrame,
    *,
    n_cols: int = 1,
    n_attacks: int | None = None,
    confidence_level: float = 0.95,
    n_jobs: int = -2,
    numerical_to_categorical: bool = True,
    categorical_threshold: int = 2,
    max_attempts: int | None = 1_000_000,
    n_reps: int = 1,
    seed: int | None = None,
) -> dict:
    """LeakPro's singling-out evaluator over the same two tables.

    max_attempts bounds query generation: finding unique predicates that
    single out a record grows combinatorially with n_cols.

    n_reps repeats the whole attack over distinct child seeds and reports
    the mean; the two-column search is the least stable number in the audit.
    seed=None keeps the legacy unseeded behavior.
    """
    reps = [
        _singling_out_once(
            ori,
            syn,
            n_cols=n_cols,
            n_attacks=n_attacks,
            confidence_level=confidence_level,
            n_jobs=n_jobs,
            numerical_to_categorical=numerical_to_categorical,
            categorical_threshold=categorical_threshold,
            max_attempts=max_attempts,
            seed=None if seed is None else _rep_seed(seed, i),
        )
        for i in range(max(1, int(n_reps)))
    ]
    return _aggregate_reps(reps)


def _singling_out_once(
    ori: pd.DataFrame,
    syn: pd.DataFrame,
    *,
    n_cols: int = 1,
    n_attacks: int | None = None,
    confidence_level: float = 0.95,
    n_jobs: int = -2,
    numerical_to_categorical: bool = True,
    categorical_threshold: int = 2,
    max_attempts: int | None = 1_000_000,
    seed: int | None = None,
) -> dict:
    """A single singling-out draw (fixed child seed when seeded)."""
    from leakpro.ehr_engine.paths import ensure_leakpro_importable  # noqa: PLC0415

    ensure_leakpro_importable()
    from leakpro.synthetic_data_attacks.anonymeter.evaluators.singling_out_evaluator import (  # noqa: PLC0415
        SinglingOutEvaluator,
    )

    kwargs: dict = {
        "ori": ori,
        "syn": syn,
        "n_cols": n_cols,
        "confidence_level": confidence_level,
        "n_jobs": n_jobs,
        "numerical_to_categorical": numerical_to_categorical,
        "categorical_threshold": categorical_threshold,
        "max_attempts": max_attempts,
        "seed": seed,
    }
    if n_attacks is not None:
        kwargs["n_attacks"] = int(n_attacks)
    evaluator = SinglingOutEvaluator(**kwargs)
    results = evaluator.evaluate()
    return _result_dict(evaluator, results, secret=f"n_cols={n_cols}", aux_cols=[])


def _aggregate_reps(reps: Sequence[dict]) -> dict:
    """Collapse repeated draws of the same attack into a mean with a spread.

    The single-draw result is kept under reps so the spread is auditable,
    and each rate gains sd / min / max. n_reps of 1 leaves the
    dict as the evaluator produced it.
    """
    if len(reps) == 1:
        return {**reps[0], "n_reps": 1, "stochastic": True}

    out = dict(reps[0])
    out["n_reps"] = len(reps)
    out["stochastic"] = True
    for key in ("risk", "naive", "residual"):
        block = out.get(key)
        if not isinstance(block, dict) or block.get("rate") is None:
            continue
        values = [
            float(r[key]["rate"])
            for r in reps
            if isinstance(r.get(key), dict) and r[key].get("rate") is not None
        ]
        if not values:
            continue
        mean = statistics.fmean(values)
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        merged = dict(block)
        merged["rate"] = mean
        merged["sd"] = sd
        merged["min"] = min(values)
        merged["max"] = max(values)

        if len(values) > 1 and sd > 0:
            half = 1.96 * sd / (len(values) ** 0.5)
            merged["ci"] = [mean - half, mean + half]
        elif len(values) > 1:
            merged["ci"] = None
        out[key] = merged

    # Counts are summed: they describe how much work was done, not a rate.
    for key in ("n_main_success", "n_naive_success", "n_main_total"):
        values = [r[key] for r in reps if isinstance(r.get(key), (int, float))]
        if values:
            out[key] = sum(values)

    out["reps"] = [
        {
            "risk": (r.get("risk") or {}).get("rate"),
            "naive": (r.get("naive") or {}).get("rate"),
            "residual": (r.get("residual") or {}).get("rate"),
        }
        for r in reps
    ]
    return out


def _rate(value: object) -> dict | None:
    """SuccessRate -> plain dict; LeakPro exposes rate/error/ci."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return {"rate": float(value), "ci": None}
    out = {
        "rate": getattr(value, "rate", None),
        "error": getattr(value, "error", None),
        "ci": list(getattr(value, "ci", []) or []),
    }
    if out["rate"] is None:
        return None
    out["rate"] = float(out["rate"])
    out["error"] = float(out["error"]) if out["error"] is not None else None
    return out


def _result_dict(
    evaluator: object,
    results: object,
    *,
    secret: str,
    aux_cols: Sequence[str],
    requested_aux_cols: Sequence[str] | None = None,
) -> dict:
    res = evaluator.results
    out = {
        "secret": secret,
        "aux_cols": list(aux_cols),
        "requested_aux_cols": list(
            requested_aux_cols if requested_aux_cols is not None else aux_cols
        ),
        "results": results.to_dict() if hasattr(results, "to_dict") else dict(results),
        "confidence_level": getattr(evaluator, "confidence_level", None),
        "risk": _rate(getattr(res, "main_rate", None)),
        "naive": _rate(getattr(res, "naive_rate", None)),
        "residual": _rate(getattr(res, "residual_rate", None)),
    }
    if res is not None:
        for attr in (
            "n_main_success",
            "n_main_total",
            "n_naive_success",
            "n_naive_total",
        ):
            value = getattr(res, attr, None)
            if value is not None:
                out[attr] = int(value)
    return out


def k_anonymity(
    records: Sequence,
    quasi_identifiers: Sequence[str] = ("sex", "age", "top_profession", "top_note_type"),
) -> dict:
    """Equivalence-class sizes over the quasi-identifier tuple."""
    table = feature_table(records)
    _require(table, quasi_identifiers, "records")
    grouped = table.groupby(list(quasi_identifiers), observed=True)
    class_sizes = grouped.size()
    per_record = class_sizes.iloc[grouped.ngroup().to_numpy()].to_numpy()

    counts = Counter(int(k) for k in per_record)
    return {
        "n_records": int(len(table)),
        "n_equivalence_classes": int(class_sizes.size),
        "k_min": int(class_sizes.min()) if class_sizes.size else 0,
        "k_max": int(class_sizes.max()) if class_sizes.size else 0,
        "k_mean": float(per_record.mean()) if per_record.size else 0.0,
        "pct_k1": float((per_record == 1).mean()) if per_record.size else 0.0,
        "pct_k_le_5": float((per_record <= 5).mean()) if per_record.size else 0.0,
        "k_distribution": dict(sorted(counts.items())),
    }
