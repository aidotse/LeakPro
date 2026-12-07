#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Result container for EHR synthetic-data attacks.

The EHR attack engine returns one nested findings dict per attack family. That
structure is deliberately preserved rather than flattened into the MIA/MInvA
schema, the numbers are read by the HTML report as well as by LeakPro's own
reporting, so this class is a thin carrier: it holds the payload, writes it
out and renders a summary into LeakPro's LaTeX report.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from leakpro.reporting.latex import tex_escape
from leakpro.utils.import_helper import Self


def _json_fallback(obj: Any) -> Any: # noqa: ANN401
    """Make engine output JSON-serialisable.

    The engine hands back numpy scalars, sets and LeakPro's own pydantic
    result types (notably SuccessRate from the anonymeter confidence
    module). Pydantic models are dumped structurally rather than stringified,
    so the saved findings stay machine-readable.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


# Keys whose values are plain numbers worth putting in the report table.
_RATE_KEYS = (
    "hit_at_1",
    "rate",
    "attribution_rate",
    "accuracy",
    "fraction",
    "success",
    "baseline",
    "leak",
)


def _collect_rates(payload: Dict[str, Any], prefix: str = "") -> List[Dict[str, Any]]:  # noqa: C901
    """Walk a findings dict and pull out scalar rates, for the summary table.

    Handles plain numbers as well as the engine's SuccessRate objects,
    which are pydantic models carrying a rate field.
    """
    rows: List[Dict[str, Any]] = []
    for key, value in payload.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            rows.extend(_collect_rates(value, prefix=f"{path}."))
        elif isinstance(value, BaseModel):
            rate = getattr(value, "rate", None)
            if isinstance(rate, (int, float)):
                rows.append({"metric": path, "value": float(rate)})
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                if isinstance(item, dict):
                    rows.extend(_collect_rates(item, prefix=f"{path}[{index}]."))
                elif isinstance(item, BaseModel):
                    rate = getattr(item, "rate", None)
                    if isinstance(rate, (int, float)):
                        rows.append({"metric": f"{path}[{index}]", "value": float(rate)})
        elif isinstance(value, bool):
            continue
        elif isinstance(value, (int, float, np.integer, np.floating)) and key in _RATE_KEYS:
            rows.append({"metric": path, "value": float(value)})
    return rows


class EHRResult(BaseModel):
    """Findings from a single EHR synthetic-data attack."""

    result_name: str
    result_type: str = "EHRResult"
    id: str
    config: Dict[str, Any] = Field(default_factory=dict)
    payload: Dict[str, Any] = Field(default_factory=dict)
    context: Dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    @classmethod
    def build(
        cls,
        result_name: str,
        payload: Dict[str, Any],
        config: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Self:
        """Construct a result with a stable, config-derived identifier."""
        digest = hashlib.sha256(
            json.dumps(config, sort_keys=True, default=_json_fallback).encode("utf-8")
        ).hexdigest()[:12]
        return cls(
            result_name=result_name,
            id=f"{result_name}-{digest}",
            payload=payload,
            config=config,
            context=dict(context or {}),
        )

    def save(self: Self, attack_obj: Any, output_dir: str) -> None: # noqa: ARG002, ANN401
        """Persist the findings next to LeakPro's other attack results.

        Args:
        ----
            attack_obj: The attack that produced this result (unused; kept for
                parity with the other result classes' save signature).
            output_dir: Directory receiving ``results/`` and ``data_objects/``.

        """
        for path in (
            f"{output_dir}/results/{self.id}",
            f"{output_dir}/data_objects/",
        ):
            os.makedirs(path, exist_ok=True)

        with open(f"{output_dir}/results/{self.id}/{self.result_name}.json", "w") as handle:
            json.dump(
                {"id": self.id, "result_name": self.result_name, "config": self.config, **self.payload},
                handle,
                default=_json_fallback,
                indent=2,
            )

    @classmethod
    def create_results(cls, results: List[Any], save_dir: str) -> str: # noqa: ARG002, ARG003
        """Render EHR findings as a LaTeX fragment for LeakPro's report.

        Result names and metric paths (keys of the engine's findings) are escaped: they contain
        ``_`` and may contain other LaTeX specials.

        Returns
        -------
            LaTeX source. LeakPro compiles it only when pdflatex is present;
            the fragment is written either way.

        """
        lines: List[str] = [
            r"\begin{tabularx}{\textwidth}{l l r}",
            r"\textbf{Attack} & \textbf{Metric} & \textbf{Value} \\ \hline",
        ]
        for result in results:
            rows = _collect_rates(result.payload)
            if not rows:
                lines.append(f"{tex_escape(result.result_name)} & -- & -- \\\\")
                continue
            for index, row in enumerate(rows):
                name = tex_escape(result.result_name) if index == 0 else ""
                lines.append(f"{name} & {tex_escape(row['metric'])} & {row['value']:.4f} \\\\")
        lines.append(r"\end{tabularx}")
        lines.append(
            r"\vspace{1em}\noindent\textit{Values are attack success rates; "
            r"see the accompanying HTML report for baselines, null controls and "
            r"per-family interpretation.}"
        )
        return "\n".join(lines)


# Families whose engine results live under results["attacks"] rather than at
# the top level of the findings dict.
_ENGINE_NESTED_FAMILIES = frozenset(
    {"record_linkage", "section_linkage", "clinician_attribution", "temporal", "aggregation"}
)


def write_engine_reports(results: List[Any], report_dir: str) -> Optional[Dict[str, Any]]:
    """Emit the engine's HTML/txt report from whatever EHR results exist.

    A whole-audit payload already carries the engine's full results dict;
    per-family payloads are re-nested to match it. Returns the paths written,
    or None when there is nothing EHR to report.

    """
    from leakpro.ehr_engine.report import write_reports  # noqa: PLC0415

    merged: Dict[str, Any] = {}
    context: Dict[str, Any] = {}
    for res in results:
        if not isinstance(res, EHRResult):
            continue
        if res.context and not context:
            context = dict(res.context)
        for key, value in res.payload.items():
            target = merged.setdefault("attacks", {}) if key in _ENGINE_NESTED_FAMILIES else merged
            existing = target.get(key)
            if isinstance(existing, dict) and isinstance(value, dict):
                target[key] = {**existing, **value}
            else:
                target[key] = value
    if not merged:
        return None
    if context:
        merged.setdefault("ground_truth", context)
    return write_reports(merged, report_dir)
