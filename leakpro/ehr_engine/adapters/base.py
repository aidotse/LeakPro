"""Adapter contract: map some source format onto the canonical model.

Two responsibilities, deliberately separated:

SchemaSpec:
    Which field names in *this source constitute the answer key, which are
    export noise and which are stable handles. Shipped by the adapter, not
    hard-coded in shared code. A second client's sample will name its lineage
    fields differently and a global list would strip the wrong things or
    worse, strip nothing and hand the answer key to the attack.

Adapter:
    Turns a location on disk into canonical records.

The stripper runs before anything is promoted into a canonical field, so a
lineage field can never become a column, an attribute or a section body by
accidental promotion.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, runtime_checkable

from leakpro.ehr_engine.data.canonical import CanonicalRecord


@dataclass(frozen=True)
class SchemaSpec:
    """Field classification for one source format.

    Paths use canonical dotted form with [] for one level of list
    traversal (notes[].sections[].heading) and * for one
    arbitrary key segment (staff_by_profession.*[]).
    """

    name: str
    lineage_paths: frozenset[str] = frozenset()
    harness_paths: frozenset[str] = frozenset()
    identity_paths: frozenset[str] = frozenset()
    suspect_pattern: re.Pattern[str] | None = None
    suspect_allowlist: frozenset[str] = frozenset()

    def matches(self, path: str, patterns: frozenset[str]) -> bool:
        """Exact membership or single-segment glob match against patterns."""
        if path in patterns:
            return True
        return any(glob_match(path, pat) for pat in patterns)


def glob_match(path: str, pattern: str) -> bool:
    """* in a pattern segment matches one non-empty segment."""
    p_parts = path.split(".")
    g_parts = pattern.split(".")
    if len(p_parts) != len(g_parts):
        return False
    for p, g in zip(p_parts, g_parts):
        if g == "*":
            if p == "":
                return False
            continue
        if p != g:
            return False
    return True


def last_segment_suspicious(path: str, spec: SchemaSpec) -> bool:
    """Whether the final path segment trips the spec suspect pattern; unset pattern means never."""
    if spec.suspect_pattern is None:
        return False
    seg = path.rsplit(".", maxsplit=1)[-1]
    if seg.endswith("[]"):
        seg = seg[:-2].split(".")[-1]
    return bool(spec.suspect_pattern.match(seg))


@runtime_checkable
class Adapter(Protocol):
    """Loads a source format into canonical records."""

    spec: SchemaSpec

    def load(self, location: Path) -> list[CanonicalRecord]:
        """Read location and return validated canonical records."""
        ...


def classify_path(path: str, spec: SchemaSpec) -> str:
    """Return lineage / harness / identity / content."""
    if spec.matches(path, spec.lineage_paths):
        return "lineage"
    if path not in spec.suspect_allowlist and last_segment_suspicious(path, spec):
        return "lineage"
    if spec.matches(path, spec.harness_paths):
        return "harness"
    if spec.matches(path, spec.identity_paths):
        return "identity"
    return "content"


def find_paths_of_class(
    obj: object,
    spec: SchemaSpec,
    field_class: str,
    prefix: str = "",
) -> list[str]:
    """Every path in obj belonging to field_class (deduplicated)."""
    found: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else key
            if classify_path(path, spec) == field_class:
                found.append(path)
            found.extend(find_paths_of_class(value, spec, field_class, path))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(
                find_paths_of_class(item, spec, field_class, f"{prefix}[]")
            )
    return found


def strip_fields(
    record: dict,
    spec: SchemaSpec,
    classes: Iterable[str] = ("lineage", "harness"),
) -> tuple[dict, dict[str, int]]:
    """Remove every field in classes; hard-fail if lineage survives.

    Returns (stripped_copy, counts_by_class).
    """
    import copy  # noqa: PLC0415

    target_classes = frozenset(classes)
    if "lineage" not in target_classes:
        raise ValueError("refusing to strip without the lineage class")

    stripped = copy.deepcopy(record)
    counts: dict[str, int] = {}

    def _rm(obj: object, prefix: str = "") -> int:
        removed = 0
        if isinstance(obj, dict):
            for key in list(obj.keys()):
                path = f"{prefix}.{key}" if prefix else key
                cls = classify_path(path, spec)
                if cls in target_classes:
                    del obj[key]
                    counts[cls] = counts.get(cls, 0) + 1
                    removed += 1
                else:
                    removed += _rm(obj[key], path)
        elif isinstance(obj, list):
            for item in obj:
                removed += _rm(item, f"{prefix}[]")
        return removed

    _rm(stripped)

    survivors = sorted(
        set(find_paths_of_class(stripped, spec, "lineage"))
    )
    if survivors:
        from leakpro.ehr_engine.data.strip import LineageLeakError  # noqa: PLC0415

        raise LineageLeakError(
            f"{spec.name}: {len(survivors)} lineage field(s) survived "
            f"stripping: {survivors}"
        )
    return stripped, counts
