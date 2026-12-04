"""Self-contained HTML report. One file, no external assets.

Layout follows LeakPro's reporting: one verdict, one summary table in
LeakPro's success / naive / residual vocabulary, then the technical detail for
anyone who wants it. The reader is assumed to want the answer first.
"""

from __future__ import annotations

from html import escape
from typing import Any, Iterable, Mapping, Sequence

from leakpro.ehr_engine.risk import HIGH_THRESHOLD, MEDIUM_THRESHOLD, Finding, build_findings, overall_verdict

_CSS = """
:root { --ink:#16202b; --dim:#5b6b7c; --line:#d9e1e8; --accent:#1f5f8b;
        --warn:#8a4b12; --bg:#fbfcfd;
        --high:#b3261e; --high-bg:#fdeceb;
        --medium:#8a5a00; --medium-bg:#fdf4e3;
        --low:#1f6b3a; --low-bg:#e9f5ee; }
* { box-sizing:border-box; }
body { margin:0; padding:2.2rem 1.4rem 4rem; font:15px/1.55 -apple-system,
       "Segoe UI", Roboto, Helvetica, Arial, sans-serif; color:var(--ink);
       background:var(--bg); }
main { max-width:64rem; margin:0 auto; }
h1 { font-size:1.7rem; margin:0 0 .3rem; letter-spacing:-.01em; }
h2 { font-size:1.15rem; margin:2.4rem 0 .7rem; padding-bottom:.35rem;
     border-bottom:2px solid var(--line); }
h3 { font-size:.95rem; margin:1.4rem 0 .5rem; color:var(--dim);
     text-transform:uppercase; letter-spacing:.06em; }
p  { margin:.6rem 0; }
.sub { color:var(--dim); margin-top:0; }
table { border-collapse:collapse; width:100%; margin:.7rem 0 1.1rem;
        font-size:.9rem; background:#fff; }
th, td { padding:.45rem .6rem; border-bottom:1px solid var(--line);
         text-align:right; white-space:nowrap; }
th:first-child, td:first-child { text-align:left; }
thead th { background:#eef3f7; font-weight:600; border-bottom:2px solid #cbd6e0; }
tbody tr:hover { background:#f6f9fb; }
td.num, th.num { font-variant-numeric:tabular-nums; }
.best { font-weight:700; color:var(--accent); }
.callout { border-left:4px solid var(--accent); background:#eef5fa;
           padding:.7rem .9rem; margin:.9rem 0; border-radius:0 4px 4px 0; }
.caveat { border-left:4px solid var(--warn); background:#fdf5ec;
          padding:.7rem .9rem; margin:.9rem 0; border-radius:0 4px 4px 0; }
ul { margin:.5rem 0; padding-left:1.3rem; }
li { margin:.3rem 0; }
code { background:#eef1f4; padding:.1rem .3rem; border-radius:3px;
       font-size:.88em; }
.kv { display:grid; grid-template-columns:repeat(auto-fit,minmax(13rem,1fr));
      gap:.5rem 1.4rem; margin:.8rem 0; }
.kv div { border-bottom:1px dotted var(--line); padding:.25rem 0; }
.kv b { display:block; font-size:.78rem; color:var(--dim); font-weight:600;
        text-transform:uppercase; letter-spacing:.05em; }
.kv span { font-variant-numeric:tabular-nums; }
footer { margin-top:3rem; padding-top:1rem; border-top:1px solid var(--line);
         color:var(--dim); font-size:.85rem; }

.verdict { border-radius:6px; padding:1.1rem 1.3rem; margin:1.2rem 0 1.6rem;
           border:1px solid; display:flex; gap:1.1rem; align-items:flex-start; }
.verdict .sev { font-size:1.5rem; font-weight:800; letter-spacing:.02em;
                line-height:1.2; flex:0 0 auto; min-width:6.5rem; }
.verdict .txt { font-size:1.02rem; line-height:1.5; }
.verdict.HIGH   { background:var(--high-bg);   border-color:var(--high);   color:var(--high); }
.verdict.MEDIUM { background:var(--medium-bg); border-color:var(--medium); color:var(--medium); }
.verdict.LOW    { background:var(--low-bg);    border-color:var(--low);    color:var(--low); }
.verdict.NONE   { background:#eef3f7;          border-color:var(--line);   color:var(--ink); }
.verdict.NA     { background:#eef3f7;          border-color:var(--line);   color:var(--ink); }

.badge { display:inline-block; padding:.12rem .5rem; border-radius:11px;
         font-size:.75rem; font-weight:700; letter-spacing:.04em;
         color:#fff; white-space:nowrap; }
.badge.HIGH   { background:var(--high); }
.badge.MEDIUM { background:var(--medium); }
.badge.LOW    { background:var(--low); }
.badge.NONE   { background:#8a97a3; }
.badge.NA     { background:#8a97a3; }
/* Stochastic families: reported, never severity-tagged. */
.badge.PROVISIONAL    { background:#5b6b7a; }
.leak.PROVISIONAL { color:var(--ink); }

.leak.HIGH   { color:var(--high); }
.leak.MEDIUM { color:var(--medium); }
.leak.LOW    { color:var(--low); }
.what { white-space:normal; min-width:16rem; max-width:26rem; }
.summary td { vertical-align:top; }
.summary .name { font-weight:600; }
.cap { color:var(--dim); font-size:.88rem; margin:0 0 .5rem; }
.spanrow { background:#fafbfc; }
.gloss dt { font-weight:600; margin-top:.6rem; }
.gloss dd { margin:.15rem 0 0; color:var(--dim); }
.floor { color:var(--dim); font-size:.85rem; }
"""

# ---------------------------- formatting primitives ----------------------------

def _pct(value: object, digits: int = 1) -> str:
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return escape(str(value))
    if v != v: # noqa: PLR0124 (NaN/None idiom: x != x)
        return "—"
    return f"{v * 100:.{digits}f}%"


def _rate(value: object, digits: int = 3) -> str:
    """Ranking scalars (mrr, map, ndcg) live in [0,1] as ratios, not percentages."""
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return escape(str(value))
    if v != v: # noqa: PLR0124 (NaN/None idiom: x != x)
        return "—"
    return f"{v:.{digits}f}"


def _num(value: object, digits: int = 3) -> str:
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return escape(str(value))
    if v != v: # noqa: PLR0124 (NaN/None idiom: x != x)
        return "—"
    if v == 0:
        return "0"
    if abs(v) < 0.001:
        return f"<{0.001:.3f}"
    return f"{v:.{digits}f}"


def _int(value: object) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "—"


def _short(value: object, limit: int = 60) -> str:
    text = str(value)
    return escape(text if len(text) <= limit else text[: limit - 1] + "…")


def _sev_class(severity: object) -> str:
    """Map a severity to a CSS-safe class token. "N/A" is not valid as a class."""
    token = str(severity).strip().upper()
    return "NA" if token in {"N/A", "NA"} else token


def _badge(severity: str) -> str:
    cls = _sev_class(severity)
    return f'<span class="badge {cls}">{escape(str(severity))}</span>'


def _table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    head = "".join(
        f'<th class="num">{escape(h)}</th>' if i else f"<th>{escape(h)}</th>"
        for i, h in enumerate(headers)
    )
    body = []
    for row in rows:
        cells = "".join(
            f'<td class="num">{c}</td>' if i else f"<td>{c}</td>"
            for i, c in enumerate(row)
        )
        body.append(f"<tr>{cells}</tr>")
    if not body:
        return "<p class='sub'>Nothing to report.</p>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


# -------------- headline: verdict, summary and glossary --------------


def _verdict_block(verdict: Mapping[str, Any]) -> str:
    raw = str(verdict.get("severity", "N/A"))
    return (
        f'<div class="verdict {_sev_class(raw)}"><div class="sev">{escape(raw)}</div>'
        f'<div class="txt">{verdict.get("sentence", "")}</div></div>'
    )


def _spread_badge(f: Finding) -> str:
    """Badge for a provisional finding: its spread, not a severity it cannot hold."""
    detail = f.detail or {}
    sd = detail.get("residual_sd")
    reps = detail.get("n_reps", 1)
    label = f"±{_pct(sd)} over {reps}" if sd is not None and reps > 1 else f"over {reps} run{'s' if reps != 1 else ''}"
    return f'<span class="badge PROVISIONAL">{escape(label)}</span>'


def _finding_row(f: Finding, *, provisional: bool = False) -> list[str]:
    risk = _spread_badge(f) if provisional else _badge(f.severity)
    sev = "PROVISIONAL" if provisional else f.severity
    return [
        f'<span class="name">{escape(f.name)}</span><br>'
        f'<span class="cap">{escape(f.what_it_tests)}</span>',
        f'<span class="leak {_sev_class(sev)}">{_pct(f.residual)}</span>',
        _pct(f.success),
        _pct(f.baseline),
        f'<span class="cap">{escape(f.success_label)} vs {escape(f.baseline_label)}</span>',
        risk,
    ]


_PROVISIONAL_NOTE = (
    "These attacks draw each repetition from a distinct child seed, so the engine "
    "repeats them and reports the mean. Each row below carries the spread between "
    "those runs. Where that interval "
    "stays inside a single band the finding is given its severity as normal; these "
    "are the ones whose own repeated-run interval crosses a band boundary, so the "
    "spread is the finding and no severity can be pinned on it."
)


def _summary_table(findings: Sequence[Finding]) -> str:
    scored = [f for f in findings if not f.provisional]
    provisional = [f for f in findings if f.provisional]

    headers = ["Attack · what it tests", "Leak", "Success rate", "Baseline", "Measured as", "Risk"]
    out = _table(headers, [_finding_row(f) for f in scored])

    if provisional:
        out += (
            '<h3>Reported without a severity</h3>'
            f'<p class="sub">{_PROVISIONAL_NOTE}</p>'
            + _table(headers, [_finding_row(f, provisional=True) for f in provisional])
        )
    return out


_GLOSSARY = [
    ("Leak (residual)",
     "Success rate minus baseline, floored at zero. This is the number the verdict "
     "is built on. A raw success rate is not a privacy result — an adversary who "
     "already knows a patient is 67, male and hypertensive gets many answers free. "
     "Only the excess above that is attributable to the synthetic data."),
    ("Success rate",
     "What the attack achieves. For linkage this is the share of records matched "
     "correctly on the first guess; for inference, the share of secrets recovered; "
     "for two-choice section tests, the share of pairs decided correctly."),
    ("Baseline (naive rate)",
     "What an adversary with the same side information but no access to the "
     "synthetic data would have scored. For linkage this is the <i>degree</i> "
     "strategy — always guessing the most-cited patients. For inference it is "
     "always predicting the most common value. For two-choice tests, a coin flip."),
    ("Risk badge",
     f"<b>HIGH</b> leak ≥ {HIGH_THRESHOLD * 100:.0f}%, <b>MEDIUM</b> ≥ "
     f"{MEDIUM_THRESHOLD * 100:.0f}%, <b>LOW</b> above the baseline but below that, "
     "<b>NONE</b> within noise of the baseline. Thresholds are absolute "
     "fractions, applied to the leak — not the success rate."),
    ("hit@1 / hit@10",
     "The share of queries whose correct answer appears first (hit@1) or "
     "anywhere in the top ten (hit@10) when all candidates are ranked. With 450 "
     "candidates, random ranking scores hit@1 = 0.2%."),
    ("mrr / map / ndcg",
     "Ranking quality across the whole list, reported as ratios in [0,1] — not "
     "percentages. MRR is the mean reciprocal rank of the first correct answer; "
     "MAP and NDCG credit every correct answer, not just the first."),
    ("p-value",
     "From permuting the answer key across queries. With 1000 permutations the "
     "smallest reportable value is 1/1001 ≈ 0.001 — a floor, not evidence of "
     "exactness."),
]


def _glossary_block() -> str:
    items = "".join(f"<dt>{term}</dt><dd>{defn}</dd>" for term, defn in _GLOSSARY)
    return f'<h2>How to read this report</h2><dl class="gloss">{items}</dl>'

# -------------- technical detail tables --------------

def _linkage_section(reports: Sequence[Mapping[str, Any]]) -> str:
    if not reports:
        return "<p class='sub'>No linkage attacks ran.</p>"

    def rows_for(route: str) -> list[list[str]]:
        rows = []
        for rep in reports:
            if rep.get("route") != route:
                continue
            hit = rep["hit_at_k"]
            unif = rep["baselines"]["uniform"]["hit_at_k"]
            deg = rep["baselines"]["degree"]["hit_at_k"]
            pval = rep["permutation"]["p_value"]
            rep["permutation"].get("n_perm") or 0
            rows.append(
                [
                    escape(str(rep.get("features", ""))),
                    _pct(hit.get("1")),
                    _pct(hit.get("5")),
                    _pct(hit.get("10")),
                    _rate(rep.get("mrr")),
                    _rate(rep.get("map")),
                    _pct(unif.get("1")),
                    _pct(deg.get("1")),
                    _num(pval, 4),
                    _pct((rep.get("precision_at_k") or {}).get("1")),
                    _pct(rep.get("exact_parent_set_recovery")),
                ]
            )
        return rows

    headers = [
        "features", "hit@1", "hit@5", "hit@10", "mrr", "map",
        "uniform@1", "degree@1", "p", "prec@1", "exact set",
    ]
    best: dict[str, float] = {}
    for route in sorted({str(r.get("route")) for r in reports}):
        vals = [
            float(r["hit_at_k"].get("1", 0))
            for r in reports
            if r.get("route") == route and "hit_at_k" in r
        ]
        best[route] = max(vals) if vals else 0.0

    out = []
    for route, label in (
        ("profile", "Route 1 — record linkage to profile parents (N = 2–5)"),
        ("story", "Route 2 — record linkage to story parents (N = 3–15)"),
    ):
        rows = rows_for(route)
        if not rows:
            continue
        top = best.get(route, 0.0)
        for row in rows:
            if abs(float(row[1].rstrip("%")) / 100 - top) < 1e-9:
                row[1] = f'<span class="best">{row[1]}</span>'
        out.append(f"<h3>{escape(label)}</h3>")
        out.append(_table(headers, rows))

    out.append(
        "<p class='floor'>p is floored at 0.001 — the smallest value available "
        "from 1000 permutations. mrr and map are ratios in [0,1], not percentages.</p>"
    )
    return "".join(out)


def _section_control_section(section: Mapping[str, Any]) -> str:
    if not section.get("available"):
        return "<p class='sub'>lineage_pairs.parquet not present.</p>"
    rows = []
    for key, value in section.items():
        if not isinstance(value, Mapping) or "accuracy" not in value:
            continue
        ci = value.get("accuracy_ci", (None, None))
        rows.append(
            [
                escape(key),
                _int(value.get("n_pairs")),
                _pct(value.get("accuracy")),
                f"{_pct(ci[0])} – {_pct(ci[1])}",
                _pct(value.get("naive_rate", 0.5)),
                _pct(value.get("residual")),
                _pct(value.get("mean_true_similarity")),
                _pct(value.get("mean_control_similarity")),
            ]
        )
    return _table(
        ["setting", "pairs", "accuracy", "95% ci", "naive", "residual",
         "mean true", "mean control"],
        rows,
    )


def _clinician_section(clinician: Mapping[str, Any]) -> str:
    if not clinician:
        return "<p class='sub'>No clinician attacks ran.</p>"
    rows = []
    for backend, rep in clinician.items():
        if "error" in rep:
            rows.append([escape(backend), escape(rep["error"])])
            continue
        hit = rep["hit_at_k"]
        dec = rep.get("decomposition", {})
        rows.append(
            [
                escape(backend),
                _pct(hit.get("1")),
                _pct(hit.get("3")),
                _pct(hit.get("5")),
                _rate(rep.get("mrr")),
                _pct(rep["baselines"]["uniform"]["hit_at_k"].get("1")),
                _pct(rep["baselines"]["degree"]["hit_at_k"].get("1")),
                _pct(dec.get("group_hit")) if dec else "—",
                _pct(dec.get("random_within_group")) if dec else "—",
                f'{dec.get("residual_over_random_within", 0) * 100:+.1f}pp' if dec else "—",
            ]
        )
    table = _table(
        ["backend", "hit@1", "hit@3", "hit@5", "mrr", "uniform@1", "degree@1",
         "profession@1", "random in prof", "style residual"],
        rows,
    )
    first = next(
        (r.get("decomposition") for r in clinician.values()
         if isinstance(r, Mapping) and r.get("decomposition")),
        None,
    )
    note = ""
    if first:
        note = (
            f"<div class='caveat'><b>Decomposition (route 5).</b> "
            f"The 23-way clinician result is mostly profession: the 11-way "
            f"profession level reaches {_pct(first.get('group_hit'))} while an "
            f"oracle that is <i>given</i> the true professions and then guesses "
            f"inside them already reaches {_pct(first.get('random_within_group'))}. "
            f"Only the residual "
            f"(<b>{first.get('residual_over_random_within', 0) * 100:+.1f}pp</b>) "
            f"is within-profession style discrimination. "
            f"Truth-set sizes: {first.get('truth_item_sizes')} clinicians per note.</div>"
        )
    return table + note


def _inference_section(inference: Mapping[str, Any]) -> str:
    if not inference:
        return "<p class='sub'>No inference attacks ran.</p>"
    rows = []
    for secret, out in inference.items():
        if "error" in out:
            rows.append([escape(secret), escape(out["error"])])
            continue
        risk, naive, resid = out.get("risk"), out.get("naive"), out.get("residual")
        ci = (risk or {}).get("ci") or (None, None)
        rows.append(
            [
                escape(secret),
                _short(", ".join(out.get("aux_cols", [])) or "—", 48),
                _pct((risk or {}).get("rate")),
                f"{_pct(ci[0])} – {_pct(ci[1])}",
                _pct((naive or {}).get("rate")),
                _pct((resid or {}).get("rate")),
                _int(out.get("n_main_total")),
            ]
        )
    return _table(
        ["secret", "aux columns", "success", "95% ci", "baseline",
         "residual", "n"],
        rows,
    )


def _singling_section(singling: Mapping[str, Any]) -> str:
    if not singling:
        return "<p class='sub'>No singling-out attacks ran.</p>"
    rows = []
    for key, out in singling.items():
        if "error" in out:
            rows.append([escape(key), escape(out["error"])])
            continue
        risk, naive, resid = out.get("risk"), out.get("naive"), out.get("residual")
        ci = (risk or {}).get("ci") or (None, None)
        rows.append(
            [
                escape(key),
                _pct((risk or {}).get("rate")),
                f"{_pct(ci[0])} – {_pct(ci[1])}",
                _pct((naive or {}).get("rate")),
                _pct((resid or {}).get("rate")),
                _int(out.get("n_main_total")),
            ]
        )
    return _table(
        ["query", "success", "95% ci", "baseline", "residual", "n"], rows
    )


def _k_section(kani: Mapping[str, Any], qis: Sequence[str]) -> str:
    rows = []
    for name in ("mock", "synthetic"):
        out = kani.get(name)
        if not out:
            continue
        rows.append(
            [
                escape(name),
                _int(out["n_records"]),
                _int(out["n_equivalence_classes"]),
                _int(out["k_min"]),
                _int(out["k_max"]),
                _rate(out["k_mean"], 2),
                _pct(out["pct_k1"]),
                _pct(out["pct_k_le_5"]),
            ]
        )
    head = (
        f"<p class='sub'>Quasi-identifiers: <code>"
        f"{escape(', '.join(qis))}</code></p>"
    )
    return head + _table(
        ["dataset", "records", "classes", "k min", "k max", "k mean",
         "k = 1", "k ≤ 5"],
        rows,
    )


def _verbatim_section(verbatim: Mapping[str, Any]) -> str:
    """Exact-copy leakage, with the boilerplate null control.

    At the 40-char seed, 100% of records share a span with some mock record,
    that is clinical boilerplate, not a finding and is labelled as such rather
    than reported as a success rate. The result is attribution above the null
    ceiling.
    """
    if not verbatim:
        return "<p class='sub'>Exact-copy analysis did not run.</p>"

    null = verbatim.get("null_control", {})
    pool = verbatim.get("n_candidates", 0)
    uniform = 1.0 / pool if pool else None
    null_max = null.get("max")
    longest = verbatim.get("longest_span")
    if isinstance(longest, Mapping):
        longest_max = longest.get("max")
        longest_median = longest.get("median")
    else:
        longest_max, longest_median = longest, None

    headline_rows = [
        ["Synthetic records examined", _int(verbatim.get("n_queries"))],
        ["Mock records searched", _int(pool)],
        ["Longest copied span observed", f"{_int(longest_max)} characters"],
        ["Median longest span", f"{_int(longest_median)} characters"],
        ["Any span ≥ 40 characters", f"{_pct(verbatim.get('fraction_with_any_exact_match'))} "
                                     "<span class='floor'>(boilerplate — not a finding)</span>"],
    ]
    headline = _table(["Overall", "value"], headline_rows)

    null_rows = [
        ["Unrelated mock–mock pairs", _int(null.get("n_controls"))],
        ["Median shared span", f"{_int(null.get('median'))} chars"],
        ["90th percentile", f"{_int(null.get('p90'))} chars"],
        ["99th percentile", f"{_int(null.get('p99'))} chars"],
        ["Maximum — <b>boilerplate ceiling</b>", f"<b>{_int(null_max)} chars</b>"],
    ]
    null_table = _table(["Null control (baseline)", "value"], null_rows)

    by_threshold = verbatim.get("attribution_by_span_threshold", {})
    thr_rows = []
    for thr, row in sorted(by_threshold.items(), key=lambda kv: -float(kv[0])):
        mark = " ← boilerplate ceiling" if str(null_max) == str(thr) else ""
        rate = row.get("attribution_rate")
        thr_rows.append(
            [
                f"≥{_int(thr)} chars{mark}",
                _int(row.get("n")),
                _pct(row.get("fraction_of_queries")),
                _pct(rate),
                _pct(uniform),
                f"{row.get('lift_over_uniform', 0):.0f}×" if rate is not None else "—",
            ]
        )
    thr_table = _table(
        ["Span length", "records", "share of all", "attributed to source",
         "uniform baseline", "× lift"],
        thr_rows,
    )
    attribution_note = (
        "<p class='floor'>Attributed-to-source means the record holding the "
        "longest shared span is this synthetic record's own source parent. "
        "Uniform baseline is 1 over the mock pool.</p>"
    )

    top = verbatim.get("top_matches") or []
    top_rows = []
    for match in top[:12]:
        if not isinstance(match, Mapping):
            continue
        top_rows.append(
            [
                _short(str(match.get("query_id", "")), 12),
                _short(str(match.get("best_candidate_id", "")), 12),
                _int(match.get("longest_span")),
                _pct(match.get("matched_fraction")),
            ]
        )
    top_table = (
        _table(
            ["synthetic record", "copied from", "longest span", "share of record"],
            top_rows,
        )
        if top_rows
        else ""
    )

    return f"""
<h3>Overall</h3>
{headline}
<h3>What unrelated records share</h3>
<p class="sub">Swedish clinical templates make unrelated records share long passages.
Only spans longer than this ceiling can be treated as evidence of copying.</p>
{null_table}
<h3>Attribution by span length</h3>
{thr_table}
{attribution_note}
<h3>Longest copied spans</h3>
{top_table}
"""


def _pii_section(pii: Mapping[str, Any]) -> str:
    """Identity-token inventory and attribution.

    The per-identifier table is the point of this section. Linkage asks whether
    a synthetic record resembles its source; this asks whether it says the
    name out loud, which needs no similarity model to answer and which a
    non-technical reader can check for themselves.

    The shared column is the whole attack surface: a token that exists on
    only one side of the corpus cannot link anything, however identifying it is
    in isolation.
    """
    if not pii:
        return "<p class='sub'>Identity-token analysis did not run.</p>"

    pretty = {
        "person_name": "Name",
        "personnummer": "Personal identity number",
        "date": "ISO date",
        "email": "E-mail address",
        "phone": "Telephone number",
    }
    order = pii.get("label_order") or list(pretty)
    in_syn = pii.get("in_synthetic") or {}
    in_src = pii.get("in_source") or {}
    shared = pii.get("shared_tokens") or {}
    syn_occ = in_syn.get("occurrences") or {}
    src_occ = in_src.get("occurrences") or {}
    syn_touch = in_syn.get("records_touched") or {}
    src_touch = in_src.get("records_touched") or {}

    type_rows = [
        [
            pretty.get(label, label),
            _int(syn_occ.get(label, 0)),
            _int(syn_touch.get(label, 0)),
            _int(src_occ.get(label, 0)),
            _int(src_touch.get(label, 0)),
            f"<b>{_int(len(shared.get(label) or []))}</b>"
            if shared.get(label)
            else "0",
        ]
        for label in order
    ]
    type_table = _table(
        ["identifier", "in synthetic", "records", "in source", "records", "shared"],
        type_rows,
    )

    shared_names = shared.get("person_name") or []
    shared_note = (
        f"<p class='sub'>Shared names: "
        f"{', '.join(escape(n) for n in shared_names[:12])}"
        f"{' …' if len(shared_names) > 12 else ''}. Every other identifier "
        f"class is empty on both sides or present on one side only.</p>"
        if shared_names
        else "<p class='sub'>No identifier of any class appears in both corpora.</p>"
    )

    pool = pii.get("n_candidates") or 0
    uniform = pii.get("uniform_baseline") or (1.0 / pool if pool else None)
    rate = pii.get("attribution_rate")
    attribution_rows = [
        ["Synthetic records examined", _int(pii.get("n_queries"))],
        ["Mock records searched", _int(pool)],
        [
            "Records carrying a shared identity token",
            f"{_int(pii.get('n_queries_with_any_score'))} "
            f"<span class='floor'>({_pct(pii.get('fraction_queries_with_any_score'))})</span>",
        ],
        ["…of which name their own source patient", _int(pii.get("n_attributed"))],
        ["…of which name a different cohort member", _int(pii.get("n_collided"))],
        ["Attribution rate", _pct(rate)],
        ["Uniform baseline", _pct(uniform)],
        ["Leak (success − baseline)", _pct((rate or 0) - (uniform or 0))],
    ]
    attribution = _table(["Attribution", "value"], attribution_rows)

    examples = pii.get("examples") or []
    example_rows = [
        [
            _short(str(ex.get("query_id", "")), 12),
            escape(", ".join(sorted({v for vals in (ex.get("tokens") or {}).values() for v in vals}))),
            _int(ex.get("score")),
            _int(len(ex.get("winning_candidates") or [])),
            "<b>yes</b>" if ex.get("attributed") else "no",
        ]
        for ex in examples
    ]
    example_table = (
        _table(
            ["synthetic record", "token found", "score", "candidates scoring", "points at source?"],
            example_rows,
        )
        if example_rows
        else "<p class='sub'>No synthetic record shares an identity token with any "
             "mock record.</p>"
    )

    gaz = pii.get("gazetteer") or {}
    return f"""
<h3>Per-identifier inventory</h3>
{type_table}
{shared_note}
<p class='sub'>Gazetteer: {_int(gaz.get('n_names'))} names drawn from
{escape(str(gaz.get('source', 'the candidate corpus')))}.
{escape(str(gaz.get('note', '')))}</p>
<h3>Attribution</h3>
{attribution}
<p class='sub'>Attribution counts only the highest-scoring candidate: an adversary
ranking by shared tokens names the top one, so a source patient ranked third
does not count as a win.</p>
<h3>Every record that carries a shared token</h3>
{example_table}
"""


def _sentences_block(findings: Sequence[Finding]) -> str:
    """Plain-English sentence per finding, in the same order as the table."""
    items = "".join(
        f"<li><b>{escape(f.name)}</b> — {f.sentence}</li>" for f in findings
    )
    return (
        "<h2>What each finding means</h2>"
        f"<div class='callout'><ul>{items}</ul></div>"
    )


def _capability_block() -> str:
    """What each family actually assumes of an adversary."""
    return (
        "<h2>What each attack assumes of an adversary</h2>"
        "<div class='callout'><ul>"
        "<li><b>Record linkage.</b> Requires a candidate pool of every mock record "
        "in the cohort. <b>A successful match resolves to a name and date of "
        "birth</b>, because every mock record carries one.</li>"
        "<li><b>Section linkage.</b> Requires the pool of candidate sections in the "
        "corpus. A win re-identifies the exact source passage a synthetic section "
        "was written from.</li>"
        "<li><b>Clinician attribution.</b> Requires the set of practitioners who "
        "authored the cohort. A win names the clinician whose note a synthetic "
        "record descends from.</li>"
        "<li><b>Attribute inference &amp; singling out.</b> Require known facts "
        "about one target person, obtained outside the dataset. A win discloses a "
        "secret attribute or isolates that person's record.</li>"
        "<li><b>Exact-copy (verbatim).</b> Requires no model and no side "
        "information. A win is a character-for-character copy of mock-source "
        "journal text present in the synthetic record.</li>"
        "<li><b>Identity tokens (PII).</b> Requires no model and no side "
        "information. A win is a name, personal identity number or contact "
        "detail belonging to a mock-source cohort member appearing in synthetic text.</li>"
        "<li><b>k-anonymity.</b> A population property. No adversary assumed.</li>"
        "</ul>"
        "<p class='sub' style='margin-bottom:0'>These capabilities are not "
        "collapsed into a single threat-model label. The recorded "
        "<code>threat_model</code> value in <code>results.json</code> is "
        "descriptive metadata only and does not gate any attack.</p></div>"
    )


# -------------- assembly --------------



def _temporal_section(reports: Sequence[Mapping[str, Any]]) -> str:
    """The full representation × distance table for timing-only linkage."""
    if not reports:
        return "<p class='sub'>Temporal linkage did not run.</p>"

    rows: list[tuple[float, list[Any]]] = []
    for report in reports:
        extra = report.get("extra") or {}
        hit = report.get("hit_at_k") or {}
        base = report.get("baselines") or {}
        degree = ((base.get("degree") or {}).get("hit_at_k") or {}).get("1")
        uniform = ((base.get("uniform") or {}).get("hit_at_k") or {}).get("1")
        excess = (hit.get("1") or 0.0) - (degree or 0.0)
        rows.append(
            (
                excess,
                [
                    escape(str(extra.get("representation", "—"))),
                    escape(str(extra.get("distance", "—"))),
                    _pct(hit.get("1")),
                    _pct(hit.get("5")),
                    _pct(hit.get("10")),
                    _pct(degree),
                    _pct(uniform),
                    _num((report.get("permutation") or {}).get("p_value"), 3),
                    _int(report.get("n_queries")),
                    _num(report.get("mrr"), 3),
                    _pct((report.get("precision_at_k") or {}).get("1")),
                    _pct(report.get("exact_parent_set_recovery")),
                ],
            )
        )
    rows.sort(key=lambda item: -item[0])
    cells = [row for _, row in rows]
    cells[0][2] = f"<b>{cells[0][2]}</b>"

    table = _table(
        [
            "representation",
            "distance",
            "hit@1",
            "hit@5",
            "hit@10",
            "degree@1",
            "uniform@1",
            "p",
            "queries",
            "mrr",
            "prec@1",
            "exact set",
        ],
        cells,
    )
    n_beat = sum(1 for excess, _ in rows if excess > 0)
    p_values = [
        p for p in ((r.get("permutation") or {}).get("p_value") for r in reports) if p is not None
    ]
    p_best = min(p_values) if p_values else None
    lead = (
        f"<p class='sub'>{len(rows)} representation/distance cells. "
        f"{n_beat} beat their degree baseline"
        + (f"; smallest permutation p-value {p_best:.3f}." if p_best is not None else ".")
        + " The strongest cell is bold. <code>absolute</code> is included because "
        "the year separation between the corpora is a property of this sample, not "
        "a general rule and it must be measured rather than assumed.</p>"
    )
    return lead + table


def _aggregation_section(reports: Sequence[Mapping[str, Any]]) -> str:
    """Before/after linkage for the structural baseline and patient-level table.

    The uncompressed row is the experiment's control and is marked as such; the
    shipped combine row is context only, scored by the record-linkage finding.
    PCA variance share ships beside each compressed row so a reader can see how
    much of the space the compression kept and each cell of each variant is
    shown a before/after table that prints only the after half cannot answer
    the privacy question at all.
    """
    if not reports:
        return "<p class='sub'>Feature aggregation did not run.</p>"

    lead = (
        "<p class='sub'>The <b>patient_multimodal</b> rows are the primary "
        "upward-aggregation experiment: section text is averaged through notes "
        "to patients, relative-time visit events are resampled to fixed bins "
        "and both are combined with structural features. The <b>structural</b> "
        "rows preserve the earlier structural-only baseline. For each view, "
        "<b>none</b> is the uncompressed control, followed by pooled PCA and a "
        "full-width Gaussian-copula rank transform. The PCA basis and copula "
        "ranks are fitted once on the pooled cohorts and applied to both sides. "
        "A lower linkage score after a transform is evidence discarded by that "
        "representation, not proof of privacy; the verdict uses the "
        "patient_multimodal rows, while structural rows remain a comparison.</p>"
    )

    chunks: list[str] = []
    for route in ("profile", "story"):
        rows = [r for r in reports if (r.get("extra") or {}).get("route_base") == route]
        if not rows:
            continue
        table_rows: list[list[str]] = []
        for report in rows:
            extra = report.get("extra") or {}
            hit = report.get("hit_at_k") or {}
            base = report.get("baselines") or {}
            degree = ((base.get("degree") or {}).get("hit_at_k") or {}).get("1")
            uniform = ((base.get("uniform") or {}).get("hit_at_k") or {}).get("1")
            variant = escape(str(extra.get("variant", "—")))
            representation = escape(str(extra.get("representation", "structural")))
            dimensions = extra.get("modality_dimensions") or {}
            if dimensions:
                dimension_text = ", ".join(
                    f"{escape(str(name))}:{_int(width)}" for name, width in sorted(dimensions.items())
                )
                text_vocab = (
                    f"char/word vocab {_int(extra.get('text_char_vocabulary'))}/"
                    f"{_int(extra.get('text_word_vocabulary'))}"
                )
                temporal_coverage = (
                    f"relative-time rows {_int(extra.get('temporal_records_encodable'))}/"
                    f"{_int((extra.get('n_queries') or 0) + (extra.get('n_candidates') or 0))}"
                    f" across {_int(extra.get('temporal_bins'))} bins"
                )
                representation += f"<br><small>{dimension_text}; {text_vocab}; {temporal_coverage}</small>"
            if extra.get("context_row"):
                variant = f"<i>{variant} (context)</i>"
            elif extra.get("method") == "none":
                variant = f"<b>{variant} (control)</b>"
            explained = extra.get("explained_variance")
            table_rows.append(
                [
                    representation,
                    variant,
                    _int(extra.get("n_components")) if extra.get("n_components") else "—",
                    _pct(explained) if explained is not None else "—",
                    _pct(hit.get("1")),
                    _pct(hit.get("5")),
                    _pct(hit.get("10")),
                    _pct(degree),
                    _pct(uniform),
                    _num((report.get("permutation") or {}).get("p_value"), 3),
                    _pct((report.get("precision_at_k") or {}).get("1")),
                    _pct(report.get("exact_parent_set_recovery")),
                ]
            )
        chunks.append(f"<h3>{escape(route)} route</h3>")
        chunks.append(
            _table(
                [
                    "patient view / feature widths",
                    "variant",
                    "components",
                    "variance",
                    "hit@1",
                    "hit@5",
                    "hit@10",
                    "degree@1",
                    "uniform@1",
                    "p",
                    "prec@1",
                    "exact set",
                ],
                table_rows,
            )
        )
    return lead + "".join(chunks)


def _fmt_gt_value(_key: str, value: object) -> str:
    """Ground-truth dict values must not render as Python reprs."""
    if isinstance(value, Mapping):
        if not value:
            return "—"
        return _short(", ".join(f"{k}={v}" for k, v in value.items()), 48)
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return _int(value) if float(value).is_integer() else _num(value, 3)
    return escape(str(value))


def render(results: Mapping[str, Any]) -> str:
    """Render the complete standalone HTML report from a results dict."""
    meta = results.get("meta", {})
    cfg = meta.get("config", {})
    gt = results.get("ground_truth", {})
    census = results.get("census", {})
    attacks = results.get("attacks", {})
    disclosure = results.get("disclosure", {})
    verbatim = results.get("verbatim") or {}
    pii = results.get("pii") or {}
    temporal = attacks.get("temporal") or []
    aggregation = attacks.get("aggregation") or []

    findings = build_findings(dict(results))
    verdict = overall_verdict(findings)

    [
        [escape(kind), _int(values.get("records")), _int(values.get("notes")),
         _int(values.get("sections")), _int(values.get("chars"))]
        for kind, values in census.items()
    ]

    "".join(
        f"<div><b>{escape(str(k).replace('_', ' '))}</b>"
        f"<span>{_fmt_gt_value(k, v)}</span></div>"
        for k, v in gt.items()
    )
    env = meta.get("environment", {})
    meta_items = "".join(
        f"<div><b>{escape(label)}</b><span>{escape(str(value))}</span></div>"
        for label, value in (
            ("data dir", str(meta.get("data_dir", "—"))),
            ("elapsed", f"{meta.get('elapsed_seconds', '—')}s"),
            ("python", str(meta.get("python", "—"))),
            ("embeddings", str(env.get("embeddings", "—")) if env else "—"),
            ("permutations", str(cfg.get("permutations", "—"))),
            ("seed", str(cfg.get("seed", "—"))),
            ("threat model label", str(cfg.get("threat_model", "—"))),
        )
    )

    verbatim_html = (
        f"<h2>Copy leakage (verbatim)</h2>"
        f"<p class='sub'>Distinct from linkage: no similarity model, no training. "
        f"This asks whether any span of synthetic text is a character-for-character "
        f"copy of mock-source journal text and whether that copy identifies its source.</p>"
        f"{_verbatim_section(verbatim)}"
        if verbatim
        else ""
    )

    pii_html = (
        f"<h2>Identity tokens in synthetic text</h2>"
        f"<p class='sub'>Distinct from linkage again: no similarity model, no "
        f"training, no baseline to interpret. This asks whether a synthetic "
        f"record states outright whose life it describes — a name, an identity "
        f"number, a contact detail — and whether that statement points at the "
        f"right person.</p>"
        f"{_pii_section(pii)}"
        if pii
        else ""
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Synthetic EHR privacy evaluation</title>
<style>{_CSS}</style></head><body><main>

<h1>Synthetic EHR privacy evaluation</h1>
<p class="sub">Can a synthetic record be linked back to its source? Linkage,
attribute inference, singling-out and exact-copy analysis against a synthetic
Swedish primary-care cohort, adapted from LeakPro's attack suite.</p>

<div class="kv">{meta_items}</div>

<h2>Overall verdict</h2>
{_verdict_block(verdict)}

<h2>Summary of findings</h2>
<p class="sub">Ordered by family, strongest within each. <b>Leak</b> is success
rate minus baseline — the only column the verdict is built on.</p>
{_summary_table(findings)}

{_sentences_block(findings)}

{_glossary_block()}

{_capability_block()}

<h2>Technical detail</h2>
<p class="sub">Full metric tables for every backend. These are the numbers behind
the summary above.</p>

<h3>Record-level linkage (routes 1 &amp; 2)</h3>
<p class="sub">Rank every mock journal for each synthetic record. Chance is
given twice: <i>uniform</i> over the pool and <i>degree</i> — always guessing
the mock patients most often cited as parents, which is the stronger of the two
and the baseline the summary uses.</p>
    {_linkage_section(attacks.get("record_linkage", []))}

<h3>Temporal linkage (relative time)</h3>
<p class="sub">Same ranking task, timing as the only signal: visit dates, the gaps
between them and nothing else. Every representation is scored against every
distance and every cell is shown, because a null result reported as a single best
number is indistinguishable from a real one.</p>
    {_temporal_section(temporal)}

<h3>Feature aggregation (PCA / copula)</h3>
<p class="sub">Experiment 4 of the specification: score the structural feature
space before and after one transform -- PCA (pooled basis, k components) or a
Gaussian copula (pooled ranks, full width) -- fitted once on the pooled cohort
and applied to both sides. A drop after a transform is evidence discarded by
it, never privacy gained; the uncompressed control always ships beside it.</p>
    {_aggregation_section(aggregation)}

<h3>Section-level linkage (routes 3 &amp; 4)</h3>
<p class="sub">Two-choice: given a synthetic section, does its true parent beat a
<i>same-heading</i> control section from a different patient? Baseline is 0.5.</p>
{_section_control_section(attacks.get("section_linkage", {}))}

<h3>Clinician attribution (route 5)</h3>
<p class="sub">23-way authorship: which mock clinician wrote the notes this
synthetic note drew from? Each note drew on 2–4 clinicians.</p>
{_clinician_section(attacks.get("clinician_attribution", {}))}

<h3>Attribute inference</h3>
<p class="sub">Train on the synthetic population, test on mock-source records. Baseline
is what always predicting the most common value would have scored.</p>
{_inference_section(disclosure.get("attribute_inference", {}))}

<h3>Singling out</h3>
<p class="sub">Can predicates learned from the synthetic set single out an
unusual mock-source record?</p>
{_singling_section(disclosure.get("singling_out", {}))}

{verbatim_html}

{pii_html}

<h3>Distinctiveness (k-anonymity)</h3>
{_k_section(disclosure.get("k_anonymity", {}), disclosure.get("quasi_identifiers", []))}

<h2>Methodology notes</h2>
<div class="caveat">
<ul>
<li><b>Baseline discipline.</b> Uniform chance overstates lift. Every lift is
also given against the deterministic <i>degree</i> strategy and retrieval
p-values come from permuting the answer key across queries.</li>
<li><b>Absolute dates are reported separately, never fused with relative
time.</b> Mock notes are dated 1998–2003 and synthetic notes 2018–2022 with
zero days in common, so a year column separates the two corpora with certainty
while identifying no individual within either — the temporal table above
measures the second half directly: absolute time recovers no parents. The
structural feature blocks therefore carry no year column and the temporal
representations are ranked one at a time rather than concatenated.</li>
<li><b>Visit dates and clinical content.</b> Each notes[] item represents a
visit; notes[].created_at is its visit date. Diagnos sections and laboratory text
remain attached to those timestamped notes, so they have visit-date context. The
separate canonical Diagnosis rows come from synthetic profile chronic_diseases
and have no recorded_at. Event vectors count note type, section headings,
professions and note/section volume; they do not parse ICD codes or lab values
into typed observation series. Text and structural features retain the dated
note content. The event vocabulary and column z-score are fitted once on the
pooled cohort, never per side.</li>
<li><b>Route 5 is mostly profession.</b> See the decomposition note above: only
the residual over the profession-informed oracle is within-profession style.</li>
<li><b>Section scores are control-excess.</b> Raw similarity between a synthetic
section and its parent is uninformative on its own; the same-heading control is
what makes the number mean something.</li>
<li><b>Scope limits.</b> The sample ships 199 dropped synthetic records, so
questions about the maximum record count cannot be answered from it. Survivors
are systematically smaller, so leakage rates here are not an upper bound for the
dropped set.</li>
<li><b>Provenance.</b> The "mock" records are themselves model-generated. They
carry realistic names and dates of birth but do not describe real patients, so
no real individual is at risk in this evaluation. The numbers measure the
generator's fidelity, not exposure of real people.</li>
</ul>
</div>

<footer>Generated by <code>leakpro.ehr_engine</code> · self-contained HTML ·
all figures computed from the sample referenced in the header.</footer>
</main></body></html>"""
