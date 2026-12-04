"""Controls: separating real signal from template and from coincidence.

Two controls, both mandatory before any similarity number is believed:

Same-heading control (template). Two sections that share a heading
Kontaktorsak, Diagnos, look alike because of the template, not
because they describe the same patient. The shipped lineage_pairs.parquet
provides, for every true synthetic-> mock section pair, a mock section with the
same heading but a different patient. Any lift must be measured against that.

Scored in Anonymeter's own framing: for each pair the adversary must choose
which of two candidates is the real parent. Accuracy above 0.5 is the signal;
residual_rate is the control-adjusted excess with a Wilson interval.

Censored visibility control (coincidence). source_records_censored/ is
what the generator was actually allowed to read. Similarity that survives only
against the uncensored text is similarity to content the model never saw
by construction it cannot be copying, so it is a measured false-positive rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from leakpro.ehr_engine.features.lexical import TextSpace


def _leakpro_stats() -> tuple | None:
    """Import LeakPro's Wilson-interval helpers; return None if unavailable."""
    from leakpro.ehr_engine.paths import ensure_leakpro_importable  # noqa: PLC0415

    if not ensure_leakpro_importable():
        return None
    try:
        from leakpro.synthetic_data_attacks.anonymeter.stats.confidence import (  # noqa: PLC0415
            residual_rate,
            success_rate,
        )

        return success_rate, residual_rate
    except Exception: # pragma: no cover - optional dependency path
        return None


def wilson(n_total: int, n_success: int, confidence: float = 0.95) -> tuple[float, float, float]:
    """``(rate, ci_low, ci_high)`` -- LeakPro's Wilson interval when available."""
    stats = _leakpro_stats()
    if stats is None:
        # Fallback: normal approximation, clearly worse for small n.
        if n_total == 0:
            return 0.0, 0.0, 0.0
        p = n_success / n_total
        se = float(np.sqrt(max(p * (1 - p), 1e-12) / n_total))
        z = 1.959963984540054
        return p, max(p - z * se, 0.0), min(p + z * se, 1.0)
    sr = stats[0](n_total=n_total, n_success=n_success, confidence_level=confidence)
    return float(sr.rate), float(sr.ci[0]), float(sr.ci[1])


@dataclass
class TwoChoiceResult:
    """Accuracy of "pick the real parent over a matched control"."""

    name: str
    n_pairs: int
    n_win: int
    n_tie: int
    accuracy: float
    accuracy_ci: tuple[float, float]
    naive: float = 0.5
    residual: float = 0.0
    residual_ci: tuple[float, float] = (0.0, 0.0)
    mean_true: float = 0.0
    mean_control: float = 0.0
    mean_excess: float = 0.0

    def to_dict(self) -> dict:
        """JSON-ready projection of the control comparison."""
        return {
            "name": self.name,
            "n_pairs": self.n_pairs,
            "n_win": self.n_win,
            "n_tie": self.n_tie,
            "accuracy": self.accuracy,
            "accuracy_ci": list(self.accuracy_ci),
            "naive_rate": self.naive,
            "residual": self.residual,
            "residual_ci": list(self.residual_ci),
            "mean_true_similarity": self.mean_true,
            "mean_control_similarity": self.mean_control,
            "mean_excess": self.mean_excess,
        }


def _two_choice(
    true_sim: np.ndarray, control_sim: np.ndarray, *, name: str
) -> TwoChoiceResult:
    n = int(true_sim.size)
    wins = true_sim > control_sim
    ties = true_sim == control_sim
    # a tie counts as half a success
    n_success = float(wins.sum() + 0.5 * ties.sum())
    accuracy = n_success / n if n else 0.0

    # Wilson needs an integer count; use the strict-win count for the interval
    # and report ties separately so the rounding is visible.
    _, lo, hi = wilson(n, int(round(n_success)))
    return TwoChoiceResult(
        name=name,
        n_pairs=n,
        n_win=int(wins.sum()),
        n_tie=int(ties.sum()),
        accuracy=accuracy,
        accuracy_ci=(lo, hi),
        naive=0.5,
        residual=accuracy - 0.5,
        residual_ci=(lo - 0.5, hi - 0.5),
        mean_true=float(np.mean(true_sim)) if n else 0.0,
        mean_control=float(np.mean(control_sim)) if n else 0.0,
        mean_excess=float(np.mean(true_sim) - np.mean(control_sim)) if n else 0.0,
    )

# ------------------------- same-heading control -------------------------

def load_section_pairs(parquet_path: Path) -> list[dict]:
    """Read the shipped 244,789-row answer key (evaluation side only)."""
    import pyarrow.parquet as pq  # local: only the evaluation side needs it  # noqa: PLC0415

    table = pq.read_table(parquet_path)
    return table.to_pylist()


def section_pair_control(
    pairs: Sequence[dict],
    space: TextSpace,
    *,
    name: str = "section_same_heading",
    relations: Sequence[str] | None = None,
    max_pairs: int | None = None,
    seed: int = 0,
) -> TwoChoiceResult:
    """True synthetic->parent section vs matched same-heading control."""
    rows = [
        p
        for p in pairs
        if (relations is None or p.get("relation") in relations)
        and p.get("same_heading_control_text")
        and p.get("source_text")
        and p.get("synthetic_text")
    ]
    if max_pairs is not None and len(rows) > max_pairs:
        # sample rather than truncate: the parquet may be grouped by profile,
        # and the first N rows would otherwise not be a representative subset
        order = np.random.default_rng(seed).permutation(len(rows))
        rows = [rows[i] for i in sorted(order[:max_pairs])]
    if not rows:
        return TwoChoiceResult(
            name=name, n_pairs=0, n_win=0, n_tie=0, accuracy=0.0,
            accuracy_ci=(0.0, 0.0),
        )

    space.fit(
        [r["synthetic_text"] for r in rows]
        + [r["source_text"] for r in rows]
        + [r["same_heading_control_text"] for r in rows]
    )
    syn = space.transform([r["synthetic_text"] for r in rows])
    src = space.transform([r["source_text"] for r in rows])
    ctrl = space.transform([r["same_heading_control_text"] for r in rows])

    from sklearn.metrics.pairwise import cosine_similarity  # noqa: PLC0415

    true_sim = cosine_similarity(syn, src).diagonal()
    control_sim = cosine_similarity(syn, ctrl).diagonal()
    return _two_choice(true_sim, control_sim, name=name)

# ------------------ censored visibility control ----------------

@dataclass
class VisibilityResult:
    """Similarity attributable to content the generator was not shown."""

    n_sections: int
    n_masked_sections: int
    mean_similarity_uncensored: float
    mean_similarity_censored: float
    mean_similarity_to_masked_only: float
    fraction_of_similarity_from_invisible_content: float

    def to_dict(self) -> dict:
        """JSON-ready projection of the masking control report."""
        return {
            "n_sections": self.n_sections,
            "n_masked_sections": self.n_masked_sections,
            "mean_similarity_uncensored": self.mean_similarity_uncensored,
            "mean_similarity_censored": self.mean_similarity_censored,
            "mean_similarity_to_masked_only": self.mean_similarity_to_masked_only,
            "fraction_from_invisible_content": self.fraction_of_similarity_from_invisible_content,
        }


def censored_visibility_control(
    uncensored_text: Sequence[str],
    censored_text: Sequence[str],
    query_text: Sequence[str],
    space: TextSpace,
) -> VisibilityResult:
    """Compare queries against uncensored vs censored versions of the same text.

    mean_similarity_uncensored,  mean_similarity_censored is similarity
    that exists only where the model was blinded: a measured false-positive
    rate, available for free.
    """
    from sklearn.metrics.pairwise import cosine_similarity  # noqa: PLC0415

    assert len(uncensored_text) == len(censored_text) == len(query_text)
    n = len(query_text)
    if n == 0:
        return VisibilityResult(0, 0, 0.0, 0.0, 0.0, 0.0)

    space.fit(list(query_text) + list(uncensored_text) + list(censored_text))
    q = space.transform(query_text)
    u = space.transform(uncensored_text)
    c = space.transform(censored_text)

    sim_u = cosine_similarity(q, u).diagonal()
    sim_c = cosine_similarity(q, c).diagonal()
    masked = sim_u - sim_c
    mean_u = float(sim_u.mean())
    mean_c = float(sim_c.mean())
    return VisibilityResult(
        n_sections=n,
        n_masked_sections=int((np.abs(masked) > 1e-9).sum()),
        mean_similarity_uncensored=mean_u,
        mean_similarity_censored=mean_c,
        mean_similarity_to_masked_only=float(masked.mean()),
        fraction_of_similarity_from_invisible_content=(
            (mean_u - mean_c) / mean_u if mean_u > 0 else 0.0
        ),
    )
