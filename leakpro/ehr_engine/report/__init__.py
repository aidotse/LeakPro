"""Report package: JSON + self-contained HTML + plain text.

One source of truth for the readable layer: :mod: leakpro.ehr_engine.risk produces the
findings, and the HTML, the console, the text file and the summary key in
results.json all read from it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from leakpro.ehr_engine.risk import build_findings, overall_verdict

from .html import render
from .summary import format_console, format_text, summary_payload

__all__ = [
    "render",
    "write_reports",
    "format_console",
    "format_text",
    "summary_for",
]


def summary_for(results: Mapping[str, Any]) -> dict[str, Any]:
    """Build the summary payload for a results dict."""
    findings = build_findings(dict(results))
    return summary_payload(findings, overall_verdict(findings))


def write_reports(
    results: Mapping[str, Any], output_dir: Path | str
) -> dict[str, Path]:
    """Write results.json, report.html and report.txt; return paths."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    payload = dict(results)
    payload["summary"] = summary_for(results)

    json_path = out / "results.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)

    html_path = out / "report.html"
    html_path.write_text(render(payload), encoding="utf-8")

    text_path = out / "report.txt"
    text_path.write_text(format_text(payload), encoding="utf-8")

    return {"json": json_path, "html": html_path, "text": text_path}
