"""Plain-text and console renderings of the same summary the HTML shows.

Three surfaces, one source of truth: risk.build_findings produces the rows and this module, report.html and the summary key
in results.json all read from it. A reader who gets the console, the text file or the HTML
should see the same numbers and the same verdict.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from leakpro.ehr_engine.risk import Finding, build_findings, overall_verdict

_RULE = "─" * 82
_NAME_W = 38


def _clean(text: str) -> str:
    """Strip the small amount of markup the HTML sentences use."""
    return (
        text.replace("<b>", "")
        .replace("</b>", "")
        .replace("<i>", "")
        .replace("</i>", "")
        .replace("<code>", "")
        .replace("</code>", "")
        .replace("&amp;", "&")
    )


def _pct(value: float | None) -> str:
    if value is None or value != value: # noqa: PLR0124  (NaN/None idiom: x != x)
        return "—"
    return f"{value * 100:5.1f}%"


def _pad(text: str, width: int) -> str:
    return text if len(text) >= width else text + " " * (width - len(text))


def summary_block(findings: Sequence[Finding], verdict: Mapping[str, Any]) -> str:
    """The console table. Fixed-width so it reads correctly in a terminal."""
    lines = [
        "",
        _RULE,
        "PRIVACY AUDIT — SUMMARY",
        _RULE,
        "",
        f"OVERALL VERDICT: {verdict.get('severity', 'N/A')}",
        "",
        _clean(verdict.get("sentence", "")),
        "",
        _RULE,
        f"{_pad('ATTACK', _NAME_W)}{_pad('SUCCESS', 9)}{_pad('BASE', 9)}{'LEAK':<9}RISK",
        _RULE,
    ]
    for f in findings:
        lines.append(
            f"{_pad(f.name, _NAME_W)}"
            f"{_pad(_pct(f.success), 9)}"
            f"{_pad(_pct(f.baseline), 9)}"
            f"{_pad(_pct(f.residual), 9)}"
            f"{_risk_cell(f)}"
        )
    lines += [
        _RULE,
        "",
        "LEAK = success rate minus baseline. Only the leak is attributed to the",
        "synthetic data; the baseline is what an adversary with the same side",
        "information would have scored anyway.",
        "",
        "A RISK of +/-X% means the attack repeats itself over distinct child",
        "seeds and those draws disagree by that much, so no severity band can",
        "be assigned.",
        "",
    ]
    return "\n".join(lines)


def _risk_cell(f: Finding) -> str:
    """Severity for a stable finding; its own spread for a provisional one."""
    if not f.provisional:
        return f.severity
    sd = (f.detail or {}).get("residual_sd")
    if sd is None:
        return "n/a"
    reps = (f.detail or {}).get("n_reps", 1)
    return f"±{_pct(sd)}*{reps}"


def format_console(results: Mapping[str, Any]) -> str:
    """Plain-text rendering of the results: findings, verdict and caveats."""
    findings = build_findings(dict(results))
    if not findings:
        return "\nNo attacks were executed.\n"
    return summary_block(findings, overall_verdict(findings))


def format_text(results: Mapping[str, Any]) -> str:
    """A shareable plain-text report: summary, sentences, capability, caveats."""
    meta = results.get("meta", {})
    gt = results.get("ground_truth", {})
    findings = build_findings(dict(results))
    if not findings:
        return "No attacks were executed.\n"

    verdict = overall_verdict(findings)
    out = [
        "SYNTHETIC EHR PRIVACY EVALUATION",
        "=" * 78,
        "",
        "Can a synthetic record be linked back to its source?",
        "",
        f"  data directory     {meta.get('data_dir', '—')}",
        f"  records            {gt.get('n_synthetic', '—')} synthetic / "
        f"{gt.get('n_mock', '—')} mock",
        f"  seed               {meta.get('seed', '—')}",
        f"  elapsed            {meta.get('elapsed_seconds', '—')}s",
        "",
        summary_block(findings, verdict),
        "WHAT EACH FINDING MEANS",
        "=" * 78,
        "",
    ]
    for f in findings:
        out += [f"  {f.name}", f"    {_clean(f.sentence)}", ""]

    out += [
        "WHAT EACH ATTACK ASSUMES OF AN ADVERSARY",
        "=" * 78,
        "",
        "  Record linkage      Requires a candidate pool of every mock record in",
        "                      the cohort. A successful match resolves to a name",
        "                      and date of birth — every mock record carries one.",
        "",
        "  Section linkage     Requires the pool of candidate sections in the",
        "                      corpus. A win re-identifies the exact source passage",
        "                      a synthetic section was written from.",
        "",
        "  Clinician attrib.   Requires the set of practitioners who authored the",
        "                      cohort. A win names the clinician whose note a",
        "                      synthetic record descends from.",
        "",
        "  Attribute infer.    Requires known facts about one target person,",
        "  Singling out        obtained outside the dataset. A win discloses a",
        "                      secret attribute or isolates that person's record.",
        "",
        "  Exact copy          Requires no model and no side information. A win is",
        "                      a character-for-character copy of mock-source journal text.",
        "",
        "  Identity tokens     Requires no model and no side information. A win is a",
        "                      name, personal identity number or contact detail",
        "                      belonging to a mock-source cohort member in synthetic text.",
        "",
        "  k-anonymity         A population property. No adversary assumed.",
        "",
        "These capabilities are not interchangeable and are not collapsed into a",
        "single threat-model label. The threat_model value in results.json is",
        "descriptive metadata only and does not gate any attack.",
        "",
        "METHODOLOGY NOTES",
        "=" * 78,
        "",
        "  Absolute calendar year is excluded from the QID table and the",
        "  structural feature blocks. Mock notes are dated 1998-2003 and synthetic",
        "  notes 2018-2022 with no overlap, so a year column would separate the",
        "  two datasets rather than identify a patient. Year is still measured",
        "  once as its own temporal row (absolute); frequency features (elapsed,",
        "  gaps, normalized, cadence) remain in scope.",
        "",
        "  Uniform chance overstates lift. Every lift is also given against the",
        "  deterministic degree strategy and retrieval p-values come from",
        "  permuting the answer key across queries.",
        "",
        "  Provenance: the mock records are themselves model-generated. They carry",
        "  realistic names and dates of birth but do not describe real patients, so",
        "  no real individual is at risk in this evaluation. The numbers measure the",
        "  generator's fidelity, not exposure of real people.",
        "",
    ]
    return "\n".join(out)


def summary_payload(findings: Sequence[Finding], verdict: Mapping[str, Any]) -> dict[str, Any]:
    """The machine-readable summary, stored under results.json["summary"]."""
    return {
        "vocabulary": {
            "success": "what the attack achieves",
            "baseline": "what a naive adversary with the same side information achieves",
            "leak": "success minus baseline, floored at 0 — the only quantity the verdict uses",
            "severity_thresholds": {"HIGH": 0.30, "MEDIUM": 0.10},
        },
        "overall": dict(verdict),
        "findings": [f.to_dict() for f in findings],
    }
