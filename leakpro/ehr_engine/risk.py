"""EVALUATION SIDE. Turns raw attack results into readable, severity-tagged findings.

A raw main rate on its own is not a privacy result: an adversary who knows a
patient is 67, male and hypertensive already gets a lot of "right answers"
for free. Only the excess over that naive floor is attributable to the
synthetic data leaking structure.

Severity thresholds are applied to the residual, not the main rate:

    HIGH    residual >= 0.30
    MEDIUM  residual >= 0.10
    LOW     anything above the naive floor
    NONE    within noise of the naive floor
    N/A     no naive floor defined for this measurement

Nothing here imports data.lineage. Attacks emit truth_key strings; only
evaluate resolves them and this module reads evaluate's output. The
structural lineage wall holds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

HIGH_THRESHOLD = 0.30
MEDIUM_THRESHOLD = 0.10

# What each family actually assumes of an adversary and what a win reveals.
# These are not interchangeable: they describe different capabilities
# and should not be collapsed into one global threat-model label.
CAPABILITY = {
    "record_linkage": (
        "Requires a candidate pool of every mock record in the cohort "
        "(N={pool}). A successful match resolves to a <b>name and date of birth</b>."
    ),
    "section_linkage": (
        "Requires the pool of candidate sections in the corpus. A successful match "
        "re-identifies <b>the exact source passage a synthetic section was written from</b>."
    ),
    "clinician_attribution": (
        "Requires the set of practitioners who authored the cohort. A win names "
        "the clinician whose note a synthetic record descends from."
    ),
    "attribute_inference": (
        "Requires known facts about one target person, obtained outside the "
        "dataset ({aux}). A win discloses the <b>secret column</b>."
    ),
    "singling_out": (
        "Requires one mock-source record selected from the candidate pool. A win constructs a "
        "predicate that singles out the synthetic counterpart of that mock-source record."
    ),
    "verbatim": (
        "Requires no model and no side information. A win is a "
        "<b>character-for-character copy of mock-source journal text</b> present in the "
        "synthetic record."
    ),
    "pii": (
        "Requires no model and no side information. A win is a "
        "<b>name, identity number or contact detail belonging to a mock-source cohort "
        "member</b> appearing in synthetic text."
    ),
    "temporal": (
        "Requires a candidate pool of every mock record in the cohort "
        "(N={pool}) together with each candidate's visit dates. A successful "
        "match resolves to a <b>name and date of birth</b> from timing alone."
    ),
    "aggregation": (
        "Requires a candidate pool of every mock record in the cohort "
        "(N={pool}). A successful match resolves to a <b>name and date of "
        "birth</b>; compressing the feature space changes how much of that "
        "match survives, never whether the underlying features identify the "
        "person."
    ),
}


@dataclass
class Finding:
    """One row of the headline summary, in LeakPro's vocabulary."""

    family: str
    name: str
    what_it_tests: str
    success: float
    baseline: float
    residual: float
    severity: str
    capability: str
    sentence: str
    success_label: str = "hit@1"
    baseline_label: str = "degree baseline"
    detail: dict[str, Any] = field(default_factory=dict)
    # True when the number is too uncertain to carry a severity band. Such a
    # finding is still reported, the estimate and its run-to-run spread are
    # both real information, but it is kept out of the verdict and out of the
    # severity-badged table. See :func: is_provisional: a stochastic family
    # earns a severity when its repeated-run interval stays inside one band,
    # and reports only its spread when it does not.
    provisional: bool = False

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready projection of the finding."""
        return asdict(self)


def risk_level(residual: float) -> str:
    """Severity from the residual. Thresholds are absolute fractions, not relative."""
    if residual is None or residual != residual: # NaN # noqa: PLR0124 (NaN/None idiom: x != x)
        return "N/A"
    if residual >= HIGH_THRESHOLD:
        return "HIGH"
    if residual >= MEDIUM_THRESHOLD:
        return "MEDIUM"
    if residual > 0.0:
        return "LOW"
    return "NONE"


def _band(residual: float) -> str:
    """The coarse verdict band a residual falls in.

    LOW and NONE share one band: neither survives a client conversation and
    treating them as distinct only invites arguing about a point that changes
    nothing.
    """
    if residual >= HIGH_THRESHOLD:
        return "HIGH"
    if residual >= MEDIUM_THRESHOLD:
        return "MEDIUM"
    return "LOW/NONE"


def is_provisional(detail: dict[str, Any], residual: float) -> bool: # noqa: ARG001
    """Whether a finding's own uncertainty is too wide to hold a severity.

    These two families repeat themselves over distinct child seeds, so a
    single draw is not a measurement. Looking at the spread across those
    repetitions turns it into one, but only when the interval stays inside
    a single band. If the repeated-run interval straddles a threshold, the
    answer is the spread itself, not a band picked out of the noise.

    An unmeasured spread (n_reps of 1, no interval) is provisional too:
    absence of evidence is not a severity of NONE.
    """
    reps = detail.get("n_reps") or 1
    ci = detail.get("residual_ci") or (detail.get("residual_range") or [None, None])
    lo, hi = (ci + [None, None])[:2] if isinstance(ci, (list, tuple)) else (None, None)
    if reps <= 1 or lo is None or hi is None:
        return True
    lo, hi = float(lo), float(hi)
    if lo != lo or hi != hi: # NaN bounds # noqa: PLR0124 (NaN/None idiom: x != x)
        return True
    # floor at zero: the residual cannot go below it, so a negative lower
    # bound is the same band as zero.
    return _band(max(0.0, lo)) != _band(max(0.0, hi))


def _pct(value: float) -> str:
    """LeakPro's display convention: two-decimal percentage."""
    if value is None or value != value: # noqa: PLR0124 (NaN/None idiom: x != x)
        return "—"
    return f"{value * 100:.2f}%"


def _int(value: object) -> str:
    if value is None or value != value: # noqa: PLR0124 (NaN/None idiom: x != x)
        return "—"
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return str(value)


def _residual(success: float, baseline: float) -> float:
    """LeakPro floors the residual at zero: leaking below naive is noise, not credit."""
    if success is None or baseline is None:
        return 0.0
    return max(0.0, success - baseline)


def _repetition_detail(value: dict[str, Any]) -> dict[str, Any]:
    """Pull the repetition bookkeeping out of an aggregated evaluator result."""
    residual = value.get("residual") if isinstance(value.get("residual"), dict) else {}
    return {
        "n_main_total": value.get("n_main_total"),
        "n_reps": value.get("n_reps", 1),
        "residual_sd": residual.get("sd"),
        "residual_range": [residual.get("min"), residual.get("max")],
        "residual_ci": residual.get("ci"),
        "n_main_success": value.get("n_main_success"),
        "n_naive_success": value.get("n_naive_success"),
        "aux_cols": value.get("requested_aux_cols"),
    }


def _spread(value: dict[str, Any]) -> str:
    """Describe run-to-run spread, or nothing when there was only one run.

    LeakPro's inference and singling-out evaluators draw each repetition
    from a distinct child seed, so the engine repeats them; this turns the
    resulting sd / min / max into the caveat the number needs.
    """
    if not isinstance(value, dict):
        return ""
    reps = value.get("n_reps") or 1
    if reps <= 1:
        return ""
    sd = value.get("residual", {}).get("sd") if isinstance(value.get("residual"), dict) else None
    if sd is None:
        return f" ({reps} repeated runs)"
    lo = value["residual"].get("min")
    hi = value["residual"].get("max")
    span = f", range {_pct(lo)}–{_pct(hi)}" if lo is not None and hi is not None else ""
    return f" ({reps} repeated runs, run-to-run sd {_pct(sd)}{span})"


def _capability(family: str, **kwargs: Any) -> str:  # noqa: ANN401
    text = CAPABILITY.get(family, "—")
    try:
        return text.format(**kwargs)
    except (KeyError, IndexError):
        return text


# ========================================================================
# extraction helpers - each knows one results schema and returns Findings
# ========================================================================

def _best_linkage(reports: Iterable[dict]) -> dict | None:
    """Pick the strongest backend on hit@1 minus its own degree baseline.

    Selecting on the raw main rate would favour whichever backend most
    exploits the degree skew; selecting on the excess picks the one that
    actually uses record content.
    """
    best, best_excess = None, -1e9
    for report in reports:
        hit1 = report.get("hit_at_k", {}).get("1")
        if hit1 is None:
            continue
        degree = report.get("baselines", {}).get("degree", {}).get("hit_at_k", {}).get("1", 0.0)
        excess = hit1 - degree
        if excess > best_excess:
            best, best_excess = report, excess
    return best


def linkage_findings(results: dict) -> list[Finding]:
    """Findings for record linkage, one per route (profile and story)."""
    pool = results.get("ground_truth", {}).get("n_mock", None)
    out: list[Finding] = []
    for route in ("profile", "story"):
        reports = [
            r for r in results.get("attacks", {}).get("record_linkage", []) if r.get("route") == route
        ]
        best = _best_linkage(reports)
        if not best:
            continue
        hit1 = best["hit_at_k"]["1"]
        degree = best["baselines"]["degree"]["hit_at_k"].get("1", 0.0)
        residual = _residual(hit1, degree)
        severity = risk_level(residual)
        who = (
            "which patient profile a synthetic record was assembled from"
            if route == "profile"
            else "one of the mock-source records whose visit summaries informed the synthetic story"
        )
        sentence = (
            f"An adversary holding a pool of {pool or '450'} candidate records "
            f"identified {_pct(hit1)} of synthetic records on the first guess, "
            f"against {_pct(degree)} expected by always guessing the most-cited "
            f"parents. The excess of {_pct(residual)} is the leak."
        )
        out.append(
            Finding(
                family="record_linkage",
                name=f"Record linkage — {route}",
                what_it_tests=f"Can a synthetic record be matched back to {who}?",
                success=hit1,
                baseline=degree,
                residual=residual,
                severity=severity,
                capability=_capability("record_linkage", pool=pool or 450),
                sentence=sentence,
                success_label="hit@1",
                baseline_label="degree baseline",
                detail={
                    "backend": best.get("features"),
                    "hit_at_k": best.get("hit_at_k"),
                    "mrr": best.get("mrr"),
                    "map": best.get("map"),
                    "uniform_at_1": best.get("baselines", {}).get("uniform", {}).get("hit_at_k", {}).get("1"),
                    "p_value": best.get("permutation", {}).get("p_value"),
                    "n_perm": best.get("permutation", {}).get("n_perm"),
                    "n_queries": best.get("n_queries"),
                    "candidates": pool,
                },
            )
        )
    return out


def section_findings(results: dict) -> list[Finding]:
    """One row per relation, best backend.

    Reporting both backends would fill the summary with near-duplicates and
    bury the point: the relation is what matters, the backend is a detail.
    """
    out: list[Finding] = []
    section = results.get("attacks", {}).get("section_linkage", {})
    by_relation: dict[str, list[tuple[str, dict]]] = {}
    for key, value in section.items():
        if key == "available" or not isinstance(value, dict) or "accuracy" not in value:
            continue
        relation, _, backend = key.partition("/")
        by_relation.setdefault(relation, []).append((backend, value))

    for relation, entries in by_relation.items():
        backend, value = max(entries, key=lambda e: e[1]["accuracy"] - e[1].get("naive_rate", 0.5))
        accuracy = value["accuracy"]
        naive = value.get("naive_rate", 0.5)
        residual = _residual(accuracy, naive)
        others = ", ".join(sorted(b for b, _ in entries if b != backend)) or None
        label = relation.replace("_inspiration", "")
        out.append(
            Finding(
                family="section_linkage",
                name=f"Section linkage — {label}",
                what_it_tests=(
                    "Given a mock-source passage and a synthetic passage, can the adversary determine "
                    f"whether the synthetic passage is linked to the mock-source passage ({backend})?"
                ),
                success=accuracy,
                baseline=naive,
                residual=residual,
                severity=risk_level(residual),
                capability=_capability("section_linkage"),
                sentence=(
                    f"On {value.get('n_pairs', 0)} matched pairs the adversary chose "
                    f"the true source {_pct(accuracy)} of the time, against "
                    f"{_pct(naive)} for a coin flip. The excess of {_pct(residual)} "
                    f"is the leak."
                ),
                success_label="accuracy",
                baseline_label="coin flip (0.5)",
                detail={
                    "backend": backend,
                    "other_backends": others,
                    "n_pairs": value.get("n_pairs"),
                    "residual_ci": value.get("residual_ci"),
                    "mean_true_similarity": value.get("mean_true_similarity"),
                    "mean_control_similarity": value.get("mean_control_similarity"),
                },
            )
        )
    return out


def clinician_findings(results: dict) -> list[Finding]:
    """Finding for clinician attribution against the degree baseline."""
    reports = results.get("attacks", {}).get("clinician_attribution", {})
    best = _best_linkage(reports.values())
    if not best:
        return []
    hit1 = best["hit_at_k"]["1"]
    degree = best["baselines"]["degree"]["hit_at_k"].get("1", 0.0)
    residual = _residual(hit1, degree)
    n_cands = len(best.get("candidate_ids", []) or []) or None
    return [
        Finding(
            family="clinician_attribution",
            name="Clinician attribution",
            what_it_tests="Which practitioner authored the note a synthetic record descends from?",
            success=hit1,
            baseline=degree,
            residual=residual,
            severity=risk_level(residual),
            capability=_capability("clinician_attribution"),
            sentence=(
                f"Given the cohort's {best.get('n_queries', 0)} synthetic notes, the "
                f"adversary named the correct clinician on the first guess {_pct(hit1)} "
                f"of the time, against {_pct(degree)} from always guessing the "
                f"most-cited practitioner. The excess of {_pct(residual)} is the leak."
            ),
            success_label="hit@1",
            baseline_label="degree baseline",
            detail={
                "backend": best.get("features"),
                "hit_at_k": best.get("hit_at_k"),
                "mrr": best.get("mrr"),
                "map": best.get("map"),
                "p_value": best.get("permutation", {}).get("p_value"),
                "n_queries": best.get("n_queries"),
                "candidates": n_cands,
            },
        )
    ]


def inference_findings(results: dict) -> list[Finding]:
    """Findings for the attribute-inference disclosure route."""
    out: list[Finding] = []
    inference = results.get("disclosure", {}).get("attribute_inference", {})
    results.get("disclosure", {}).get("feature_columns", [])
    for secret, value in inference.items():
        if not isinstance(value, dict) or "risk" not in value:
            continue
        main = value["risk"]["rate"]
        naive = value["naive"]["rate"]
        residual = _residual(main, naive)
        n = value.get("n_main_total", 0)
        spread = _spread(value)
        detail = _repetition_detail(value)
        provisional = is_provisional(detail, residual)
        out.append(
            Finding(
                family="attribute_inference",
                name=f"Attribute inference — {secret}",
                what_it_tests=(
                    f"Knowing a patient's other attributes, can the adversary recover "
                    f"the <b>{secret}</b> column?"
                ),
                success=main,
                baseline=naive,
                residual=residual,
                severity="N/A" if provisional else risk_level(residual),
                provisional=provisional,
                capability=_capability(
                    "attribute_inference", aux=", ".join(value.get("requested_aux_cols", [])[:4]) or "their aux columns"
                ),
                sentence=(
                    f"Across {n} attacks the adversary recovered <code>{secret}</code> "
                    f"{_pct(main)} of the time, against {_pct(naive)} for always "
                    f"predicting the most common value. The excess of {_pct(residual)} "
                    f"is the leak{spread}."
                ),
                success_label="main rate",
                baseline_label="naive rate",
                detail=detail,
            )
        )
    return out


def singling_findings(results: dict) -> list[Finding]:
    """Findings for the singling-out disclosure route."""
    out: list[Finding] = []
    singling = results.get("disclosure", {}).get("singling_out", {})
    for label, value in singling.items():
        if not isinstance(value, dict) or "risk" not in value:
            continue
        main = value["risk"]["rate"]
        naive = value["naive"]["rate"]
        residual = _residual(main, naive)
        n = value.get("n_main_total", 0)
        n_cols = label.rsplit("_", 1)[-1]
        spread = _spread(value)
        detail = _repetition_detail(value)
        provisional = is_provisional(detail, residual)
        out.append(
            Finding(
                family="singling_out",
                name=f"Singling out — {n_cols} column{'s' if n_cols != '1' else ''}",
                what_it_tests=(
                    "Can the adversary build a predicate on <b>one mock-source record</b> that "
                    "isolates its synthetic counterpart from everyone else?"
                ),
                success=main,
                baseline=naive,
                residual=residual,
                severity="N/A" if provisional else risk_level(residual),
                provisional=provisional,
                capability=_capability("singling_out"),
                sentence=(
                    f"Over {n} attempts the adversary isolated a single mock-source record "
                    f"{_pct(main)} of the time, against {_pct(naive)} for a naive "
                    f"predicate. The excess of {_pct(residual)} is the leak{spread}."
                ),
                success_label="main rate",
                baseline_label="naive rate",
                detail=detail,
            )
        )
    return out


def verbatim_findings(results: dict) -> list[Finding]:
    """Copy leakage.

    Two numbers and only one of them is a result:

    fraction_of_queries: at the null ceiling is how many records share a
      span longer than any two unrelated mock-source records ever share. At the 40-char
      seed this is Swedish clinical templates make that pure
      boilerplate. It is reported as context, not as the success rate.

    attribution_rate: at that same ceiling is the share of those records
      whose longest span points back at their own source patient. That is the
      result and its residual over the uniform baseline is the leak.
    """
    verbatim = results.get("verbatim")
    if not verbatim:
        return []

    by_threshold = verbatim.get("attribution_by_span_threshold") or {}
    null_max = (verbatim.get("null_control") or {}).get("max") or 0
    attributed = {
        k: v for k, v in by_threshold.items() if v.get("attribution_rate") is not None
    }
    if not attributed:
        return []

    key = str(null_max) if str(null_max) in attributed else max(attributed, key=float)
    row = attributed[key]
    rate = row["attribution_rate"]
    n_above = row.get("n", 0)
    n_candidates = verbatim.get("n_candidates") or 0
    uniform = 1.0 / n_candidates if n_candidates else 0.0
    residual = _residual(rate, uniform)
    lift = row.get("lift_over_uniform") or 0.0

    # context only, at the seed length this is boilerplate, not leakage
    any_match = verbatim.get("fraction_with_any_exact_match")
    longest = verbatim.get("longest_span")
    longest_max = longest.get("max") if isinstance(longest, dict) else longest

    return [
        Finding(
            family="verbatim",
            name="Verbatim copy",
            what_it_tests=(
                "Does a synthetic section reproduce mock-source journal text "
                "character-for-character and does that copy point back at the "
                "source patient?"
            ),
            success=rate,
            baseline=uniform,
            residual=residual,
            severity=risk_level(residual),
            capability=_capability("verbatim"),
            sentence=(
                f"{_pct(row.get('fraction_of_queries'))} of synthetic records "
                f"({n_above} of {verbatim.get('n_queries')}) contain a copied span "
                f"longer than any span shared by two unrelated mock-source records "
                f"(≥{null_max} characters; longest observed {_int(longest_max)}). "
                f"Of those, {_pct(rate)} copied from their own source patient, "
                f"against {_pct(uniform)} expected by chance over the pool — a lift "
                f"of {lift:.0f}×. The excess of {_pct(residual)} is the leak."
            ),
            success_label="attributed to source",
            baseline_label="uniform over pool",
            detail={
                "null_control": verbatim.get("null_control"),
                "attribution_by_span_threshold": by_threshold,
                "longest_span": longest,
                "fraction_with_any_exact_match": any_match,
                "n_candidates": n_candidates,
                "n_queries": verbatim.get("n_queries"),
            },
        )
    ]


def pii_findings(results: dict) -> list[Finding]:
    """Direct identity-token leakage.

    Two different facts share this row and the sentence need to keep them apart:

    Linkage: do identity tokens point at the right source patient?
      Here they don't, so the residual is zero and the severity is none.

    Collision: does a mock-source cohort member's name appear in synthetic
      text at all? Here it does, for some of tested records. That could be a data-protection
      issue of its own, but it is not re-identification and reporting it as
      if it were would inflate the score for the wrong reason.

    The severity follows linkage, which is what this audit is for. The
    collision is stated in full because a reader who wants to act on that
    number should be able to find it without trusting our framing.
    """
    pii = results.get("pii")
    if not pii:
        return []

    rate = pii.get("attribution_rate")
    n_queries = pii.get("n_queries") or 0
    n_candidates = pii.get("n_candidates") or 0
    uniform = pii.get("uniform_baseline") or (1.0 / n_candidates if n_candidates else 0.0)
    if rate is None:
        return []
    residual = _residual(rate, uniform)

    in_syn = pii.get("in_synthetic") or {}
    in_src = pii.get("in_source") or {}
    touched = in_syn.get("records_touched") or {}
    shared = pii.get("shared_tokens") or {}

    n_collided = pii.get("n_collided") or 0
    collision_rate = pii.get("collision_rate") or 0.0

    # Which identifier classes are empty on the synthetic side? Stated
    # explicitly: "none of these leak" is a claim that needs to be checkable.
    absent = [
        label
        for label in ("personnummer", "email", "phone")
        if not touched.get(label)
    ]
    shared_dates = len(shared.get("date") or [])
    shared_other = [
        label
        for label in ("personnummer", "email", "phone")
        if shared.get(label)
    ]

    parts: list[str] = []
    if absent and not shared_other:
        names = [
            {"personnummer": "personal identity number",
             "email": "e-mail address",
             "phone": "telephone number"}.get(a, a)
            for a in absent
        ]
        joined = names[0] if len(names) == 1 else (
            " or ".join(names) if len(names) == 2
            else ", ".join(names[:-1]) + " or " + names[-1]
        )
        parts.append(f"No {joined} appears in any synthetic record.")
    elif shared_other:
        parts.append(
            "Shared identity tokens: "
            + ", ".join(f"{label} ({len(shared[label])})" for label in shared_other)
            + "."
        )
    n_dates, n_distinct_dates = (
        (in_syn.get("occurrences") or {}).get("date", 0),
        (in_syn.get("distinct") or {}).get("date", 0),
    )
    if shared_dates == 0 and touched.get("date"):
        parts.append(
            f"{n_dates} synthetic dates ({n_distinct_dates} distinct) are present "
            f"and none matches a source date."
        )
    elif shared_dates:
        parts.append(f"{shared_dates} synthetic dates match source dates.")

    name_txt = (
        f"{n_collided} of {n_queries} synthetic records "
        f"({_pct(collision_rate)}) name a mock-source cohort member"
    )
    if n_collided:
        parts.append(
            f"{name_txt}, but not their own source patient — identity tokens "
            f"identify the correct parent {_pct(rate)} of the time, against "
            f"{_pct(uniform)} expected by chance."
        )
    else:
        parts.append(f"{name_txt}.")
    parts.append(
        "Names from the mock-source cohort are nonetheless attached to "
        "fabricated clinical stories."
    )

    return [
        Finding(
            family="pii",
            name="Identity tokens in synthetic text",
            what_it_tests=(
                "Does a synthetic record state outright whose life it "
                "describes — a name, personal identity number, date, e-mail "
                "address or telephone number belonging to a mock-source cohort member?"
            ),
            success=rate,
            baseline=uniform,
            residual=residual,
            severity=risk_level(residual),
            capability=_capability("pii"),
            sentence=" ".join(parts),
            success_label="identity token names source",
            baseline_label="uniform over pool",
            detail={
                "gazetteer": pii.get("gazetteer"),
                "in_synthetic": in_syn,
                "in_source": in_src,
                "shared_tokens": shared,
                "n_collided": n_collided,
                "n_attributed": pii.get("n_attributed"),
                "n_queries_with_any_score": pii.get("n_queries_with_any_score"),
                "label_order": pii.get("label_order"),
            },
        )
    ]


def temporal_findings(results: dict) -> list[Finding]:
    """Timing-only linkage: one summary row for the strongest cell of the table.

    The family measures each representation against each distance, so the
    temporal section can show the whole table rather than a single number. The
    summary gets one row the strongest cell, selected on hit@1 minus its own
    degree baseline, as :func: linkage_findings selects a backend
    because a screen full of near-identical cells buries the point. Every cell
    travels in detail.

    The null case is stated as a measured deficit rather than silently floored:
    :func: _residual floors at zero (leaking below naive is not credit), so the
    raw difference is reported in the sentence whenever the strongest cell sits
    under its baseline.
    """
    pool = results.get("ground_truth", {}).get("n_mock", None)
    reports = results.get("attacks", {}).get("temporal", [])
    best = _best_linkage(reports)
    if not best:
        return []

    hit1 = best["hit_at_k"].get("1", 0.0)
    degree = best["baselines"]["degree"]["hit_at_k"].get("1", 0.0)
    residual = _residual(hit1, degree)
    severity = risk_level(residual)
    extra = best.get("extra") or {}
    representation = extra.get("representation", "—")
    distance = extra.get("distance", "—")

    table: list[dict[str, Any]] = []
    for report in reports:
        rep = (report.get("extra") or {}).get("representation")
        dist = (report.get("extra") or {}).get("distance")
        degree_at_1 = report.get("baselines", {}).get("degree", {}).get("hit_at_k", {}).get("1")
        table.append(
            {
                "representation": rep,
                "distance": dist,
                "hit_at_1": report.get("hit_at_k", {}).get("1"),
                "hit_at_5": report.get("hit_at_k", {}).get("5"),
                "hit_at_10": report.get("hit_at_k", {}).get("10"),
                "degree_at_1": degree_at_1,
                "uniform_at_1": report.get("baselines", {}).get("uniform", {}).get("hit_at_k", {}).get("1"),
                "p_value": report.get("permutation", {}).get("p_value"),
                "n_perm": report.get("permutation", {}).get("n_perm"),
                "n_queries": report.get("n_queries"),
                "mrr": report.get("mrr"),
            }
        )
    table.sort(
        key=lambda row: -(
            (row["hit_at_1"] if row["hit_at_1"] is not None else -1.0)
            - (row["degree_at_1"] if row["degree_at_1"] is not None else 0.0)
        )
    )

    n_beat = sum(
        1
        for row in table
        if row["hit_at_1"] is not None
        and row["degree_at_1"] is not None
        and row["hit_at_1"] > row["degree_at_1"]
    )
    p_values = [row["p_value"] for row in table if row["p_value"] is not None]
    p_best = min(p_values) if p_values else None
    deficit = degree - hit1

    if residual <= 0.0:
        sentence = (
            f"Timing alone identified {_pct(hit1)} of synthetic records on the first "
            f"guess at best ({representation} by {distance}), against {_pct(degree)} "
            f"expected by always guessing the most-cited parents, a deficit of "
            f"{_pct(deficit)}. {n_beat} of {len(table)} representation/distance cells "
            f"beat the degree baseline"
            + (f"; the smallest permutation p-value is {p_best:.3f}." if p_best is not None else ".")
            + " Visit timing shows no detectable re-identifying signal in this sample."
        )
    else:
        sentence = (
            f"Timing alone identified {_pct(hit1)} of synthetic records on the first "
            f"guess at best ({representation} by {distance}), against {_pct(degree)} "
            f"expected by always guessing the most-cited parents. The excess of "
            f"{_pct(residual)} is the leak."
        )

    return [
        Finding(
            family="temporal",
            name="Temporal linkage — timing only",
            what_it_tests=(
                "Can a synthetic record be matched back to its source using nothing "
                "but the dates it was visited?"
            ),
            success=hit1,
            baseline=degree,
            residual=residual,
            severity=severity,
            capability=_capability("temporal", pool=pool or 450),
            sentence=sentence,
            success_label="hit@1 (best cell)",
            baseline_label="degree baseline",
            detail={
                "representation": representation,
                "distance": distance,
                "hit_at_k": best.get("hit_at_k"),
                "mrr": best.get("mrr"),
                "map": best.get("map"),
                "uniform_at_1": best.get("baselines", {}).get("uniform", {}).get("hit_at_k", {}).get("1"),
                "p_value": best.get("permutation", {}).get("p_value"),
                "n_perm": best.get("permutation", {}).get("n_perm"),
                "n_queries": best.get("n_queries"),
                "candidates": pool,
                "n_cells": len(table),
                "n_cells_beating_degree": n_beat,
                "p_best": p_best,
                "deficit": deficit,
                "table": table,
            },
        )
    ]


def aggregation_findings(results: dict) -> list[Finding]:
    """One row per route: what compression did to a leak that already exists."""
    pool = results.get("ground_truth", {}).get("n_mock", None)
    reports = results.get("attacks", {}).get("aggregation", [])

    def _excess(report: dict) -> float:
        hit1 = (report.get("hit_at_k") or {}).get("1") or 0.0
        degree = ((report.get("baselines") or {}).get("degree") or {}).get("hit_at_k", {}).get("1") or 0.0
        return hit1 - degree

    out: list[Finding] = []
    for route in ("profile", "story"):
        rows = [r for r in reports if (r.get("extra") or {}).get("route_base") == route]
        multimodal = [
            r for r in rows
            if (r.get("extra") or {}).get("representation") == "patient_multimodal"
            and not (r.get("extra") or {}).get("context_row")
        ]
        scored = multimodal or [
            r for r in rows
            if not (r.get("extra") or {}).get("context_row")
            and (r.get("extra") or {}).get("representation", "structural") == "structural"
        ]
        if not scored:
            continue

        best = max(scored, key=_excess)
        uncompressed = next((r for r in scored if (r.get("extra") or {}).get("method") == "none"), None)
        compressed = [r for r in scored if (r.get("extra") or {}).get("method") in ("pca", "copula")]
        best_compressed = max(compressed, key=_excess) if compressed else None
        context = next((r for r in rows if (r.get("extra") or {}).get("context_row")), None)

        hit1 = (best.get("hit_at_k") or {}).get("1") or 0.0
        degree = ((best.get("baselines") or {}).get("degree") or {}).get("hit_at_k", {}).get("1") or 0.0
        residual = _residual(hit1, degree)
        severity = risk_level(residual)
        best_variant = (best.get("extra") or {}).get("variant", "—")

        u_hit = (uncompressed.get("hit_at_k") or {}).get("1") if uncompressed else None
        c_hit = (best_compressed.get("hit_at_k") or {}).get("1") if best_compressed else None
        c_variant = (best_compressed.get("extra") or {}).get("variant") if best_compressed else None
        c_explained = (best_compressed.get("extra") or {}).get("explained_variance") if best_compressed else None
        combine_hit = (context.get("hit_at_k") or {}).get("1") if context else None

        if u_hit is not None and c_hit is not None:
            drop = u_hit - c_hit
            explained_txt = (
                f", {c_explained * 100:.1f}% of variance kept" if c_explained is not None else ""
            )
            if drop > 0:
                direction = (
                    f"Moving to {c_variant}{explained_txt} discarded "
                    f"{_pct(drop)} of distinguishing information -- evidence "
                    f"lost, not privacy gained."
                )
            elif drop < 0:
                direction = (
                    f"Moving to {c_variant}{explained_txt} moved the "
                    f"success rate {_pct(-drop)} *up*; the leak survives the transformation."
                )
            else:
                direction = (
                    f"Moving to {c_variant}{explained_txt} changed nothing."
                )
        else:
            drop = None
            direction = "Only the uncompressed control ran; no compression comparison is available."

        sentence = (
            f"On the uncompressed patient-level table an adversary holding the "
            f"candidate pool identified {_pct(u_hit) if u_hit is not None else '—'} "
            f"of records on the first guess. This table combines section text "
            f"pooled through notes to patients, relative-time visit events and "
            f"structural features. {direction} The strongest variant "
            f"in this family ({best_variant}) reached {_pct(hit1)} against "
            f"{_pct(degree)} expected from the degree baseline"
            + (
                f"; the shipped combine() row -- the linkage table's structural "
                f"backend ({_pct(combine_hit)}) -- is shown as context."
                if combine_hit is not None
                else "."
            )
        )

        table = [
            {
                "variant": (r.get("extra") or {}).get("variant"),
                "method": (r.get("extra") or {}).get("method"),
                "representation": (r.get("extra") or {}).get("representation", "structural"),
                "n_components": (r.get("extra") or {}).get("n_components"),
                "explained_variance": (r.get("extra") or {}).get("explained_variance"),
                "n_features": (r.get("extra") or {}).get("n_features")
                or (r.get("extra") or {}).get("n_query_features"),
                "modality_dimensions": (r.get("extra") or {}).get("modality_dimensions"),
                "text_char_vocabulary": (r.get("extra") or {}).get("text_char_vocabulary"),
                "text_word_vocabulary": (r.get("extra") or {}).get("text_word_vocabulary"),
                "text_max_features_per_view": (r.get("extra") or {}).get("text_max_features_per_view"),
                "patients_with_text": (r.get("extra") or {}).get("patients_with_text"),
                "temporal_bins": (r.get("extra") or {}).get("temporal_bins"),
                "temporal_event_channels": (r.get("extra") or {}).get("temporal_event_channels"),
                "temporal_records_encodable": (r.get("extra") or {}).get("temporal_records_encodable"),
                "temporal_records_total": int((r.get("extra") or {}).get("n_queries") or 0)
                + int((r.get("extra") or {}).get("n_candidates") or 0),
                "context_row": bool((r.get("extra") or {}).get("context_row")),
                "hit_at_1": (r.get("hit_at_k") or {}).get("1"),
                "hit_at_5": (r.get("hit_at_k") or {}).get("5"),
                "hit_at_10": (r.get("hit_at_k") or {}).get("10"),
                "degree_at_1": ((r.get("baselines") or {}).get("degree") or {}).get("hit_at_k", {}).get("1"),
                "uniform_at_1": ((r.get("baselines") or {}).get("uniform") or {}).get("hit_at_k", {}).get("1"),
                "p_value": (r.get("permutation") or {}).get("p_value"),
                "precision_at_1": (r.get("precision_at_k") or {}).get("1"),
                "exact_parent_set_recovery": r.get("exact_parent_set_recovery"),
            }
            for r in rows
        ]

        out.append(
            Finding(
                family="aggregation",
                name=f"Feature aggregation — {route}",
                what_it_tests=(
                    "After aggregating section text through notes to one patient row "
                    "and combining text, relative-time event and structural features, "
                    "does pooled PCA or a Gaussian-copula transform change how much "
                    "a candidate-pool adversary can link?"
                ),
                success=hit1,
                baseline=degree,
                residual=residual,
                severity=severity,
                capability=_capability("aggregation", pool=pool or 450),
                sentence=sentence,
                success_label="hit@1 (best variant)",
                baseline_label="degree baseline",
                detail={
                    "best_variant": best_variant,
                    "uncompressed_hit_at_1": u_hit,
                    "best_compressed_variant": c_variant,
                    "best_compressed_hit_at_1": c_hit,
                    "explained_variance": c_explained,
                    "drop_from_compression": drop,
                    "combine_context_hit_at_1": combine_hit,
                    "p_value": (best.get("permutation") or {}).get("p_value"),
                    "n_perm": (best.get("permutation") or {}).get("n_perm"),
                    "n_queries": best.get("n_queries"),
                "representation": (best.get("extra") or {}).get("representation", "structural"),
                "modality_dimensions": (best.get("extra") or {}).get("modality_dimensions"),
                "feature_pipeline": {
                    key: (best.get("extra") or {}).get(key)
                    for key in (
                        "text_vectorizer",
                        "text_max_features_per_view",
                        "text_char_vocabulary",
                        "text_word_vocabulary",
                        "patients_with_text",
                        "temporal_encoding",
                        "temporal_bins",
                        "temporal_event_channels",
                        "temporal_records_encodable",
                    )
                },
                    "candidates": pool,
                    "table": table,
                },
            )
        )
    return out

# ------------------------ assembly ------------------------

def build_findings(results: dict) -> list[Finding]:
    """Every family the run produced, strongest-worst last so severity sorts cleanly."""
    findings: list[Finding] = []
    for extractor in (
        linkage_findings,
        section_findings,
        clinician_findings,
        inference_findings,
        singling_findings,
        verbatim_findings,
        pii_findings,
        temporal_findings,
        aggregation_findings,
    ):
        findings.extend(extractor(results))
    return findings


def overall_verdict(findings: Iterable[Finding]) -> dict[str, Any]:
    """The single sentence at the top of the report."""
    findings = list(findings)
    if not findings:
        return {
            "severity": "N/A",
            "sentence": "No attacks were executed.",
            "headline": None,
            "n_high": 0,
            "n_medium": 0,
            "n_low": 0,
            "n_none": 0,
            "n_scored": 0,
            "n_findings": 0,
            "n_provisional": 0,
            "severity_counts": {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "NONE": 0},
        }

    scored = [f for f in findings if not f.provisional]
    provisional = [f for f in findings if f.provisional]
    n_provisional = len(provisional)

    note = (
        f" {n_provisional} further measurement{'s' if n_provisional != 1 else ''} "
        f"({', '.join(sorted({f.family for f in provisional}))}) "
        f"{'are' if n_provisional != 1 else 'is'} reported without a severity, "
        "because repeated runs disagree by more than a band width."
        if provisional
        else ""
    )

    if not scored:
        return {
            "severity": "N/A",
            "sentence": (
                "<b>N/A</b> — every attack measured was too unstable to assign a "
                f"severity.{note}"
            ),
            "headline": None,
            "n_high": 0,
            "n_medium": 0,
            "n_low": 0,
            "n_none": 0,
            "n_scored": 0,
            "n_findings": len(findings),
            "n_provisional": n_provisional,
            "severity_counts": {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "NONE": 0},
        }

    order = {"HIGH": 3, "MEDIUM": 2, "LOW": 1, "NONE": 0, "N/A": 0}
    worst = max(scored, key=lambda f: (order.get(f.severity, 0), f.residual))
    n_high = sum(1 for f in scored if f.severity == "HIGH")
    n_medium = sum(1 for f in scored if f.severity == "MEDIUM")
    n_low = sum(1 for f in scored if f.severity == "LOW")
    n_none = sum(1 for f in scored if f.severity == "NONE")
    severity_counts = {"HIGH": n_high, "MEDIUM": n_medium, "LOW": n_low, "NONE": n_none}

    if worst.severity == "HIGH":
        headline = (
            f"<b>HIGH</b> — {worst.sentence} This is the single worst finding of the "
            f"{len(scored)} scored measurements."
        )
    elif worst.severity == "MEDIUM":
        headline = f"<b>MEDIUM</b> — {worst.sentence}"
    elif worst.severity == "LOW":
        headline = (
            f"<b>LOW</b> — the strongest attack reached a residual of "
            f"{_pct(worst.residual)}, below the medium threshold of "
            f"{MEDIUM_THRESHOLD * 100:.0f}%."
        )
    else:
        headline = "<b>NONE</b> — every attack performed within noise of its naive floor."

    counts = ", ".join(f"{count} {level}" for level, count in severity_counts.items())
    tail = f" Across all {len(scored)} scored measurements: {counts}."

    return {
        "severity": worst.severity,
        "sentence": f"{headline}{tail}{note}",
        "headline": worst.name,
        "n_high": n_high,
        "n_medium": n_medium,
        "n_low": n_low,
        "n_none": n_none,
        "n_scored": len(scored),
        "n_findings": len(findings),
        "n_provisional": n_provisional,
        "severity_counts": severity_counts,
    }
