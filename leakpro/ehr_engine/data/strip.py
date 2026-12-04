"""Hard-fail removal of answer-key fields.

If either fires, :class: LineageLeakError is raised, the attack dosen't run.
"""

from __future__ import annotations

import copy
from typing import Iterable

from .schema import FieldClass, classify


class LineageLeakError(RuntimeError):
    """Answer-key material reached (or survived in) an attack-visible record."""


def find_lineage_paths(obj: object, prefix: str = "") -> list[str]:
    """Every lineage-classified path present anywhere in ``obj``."""
    found: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else key
            if classify(path) is FieldClass.LINEAGE:
                found.append(path)
            found.extend(find_lineage_paths(value, path))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(find_lineage_paths(item, f"{prefix}[]"))
    return found


def find_paths_of_class(obj: object, field_class: FieldClass, prefix: str = "") -> list[str]:
    """Every path in ``obj`` belonging to ``field_class`` (deduplicated)."""
    seen: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else key
            if classify(path) is field_class:
                seen.append(path)
            seen.extend(find_paths_of_class(value, field_class, path))
    elif isinstance(obj, list):
        for item in obj:
            seen.extend(find_paths_of_class(item, field_class, f"{prefix}[]"))
    return seen


def _delete(obj: object, target: str, prefix: str = "") -> int:
    """Delete every occurrence of target. Returns number removed."""
    removed = 0
    if isinstance(obj, dict):
        for key in list(obj.keys()):
            path = f"{prefix}.{key}" if prefix else key
            if path == target or classify(path) is FieldClass.LINEAGE:
                del obj[key]
                removed += 1
            else:
                removed += _delete(obj[key], target, path)
    elif isinstance(obj, list):
        for item in obj:
            removed += _delete(item, target, f"{prefix}[]")
    return removed


def assert_no_lineage(obj: object, *, context: str = "record") -> None:
    """Raise :class: LineageLeakError if any lineage path is present."""
    found = sorted(set(find_lineage_paths(obj)))
    if found:
        raise LineageLeakError(
            f"{context}: {len(found)} lineage field(s) present: {found}"
        )


def strip_lineage(record: dict, *, context: str = "record") -> tuple[dict, int]:
    """Return (stripped_copy, n_removed); raises if anything lineage-shaped survives."""
    stripped = copy.deepcopy(record)
    removed = _delete(stripped, "")
    survivors = sorted(set(find_lineage_paths(stripped)))
    if survivors:
        raise LineageLeakError(
            f"{context}: lineage fields survived stripping: {survivors}"
        )
    return stripped, removed


def strip_class(record: dict, field_class: FieldClass, *, context: str = "record") -> tuple[dict, int]:
    """Return a copy with every field_class field removed."""
    stripped = copy.deepcopy(record)
    sorted(set(find_paths_of_class(stripped, field_class)))

    def _rm(obj: object, prefix: str = "") -> int:
        n = 0
        if isinstance(obj, dict):
            for key in list(obj.keys()):
                path = f"{prefix}.{key}" if prefix else key
                if classify(path) is field_class:
                    del obj[key]
                    n += 1
                else:
                    n += _rm(obj[key], path)
        elif isinstance(obj, list):
            for item in obj:
                n += _rm(item, f"{prefix}[]")
        return n

    n = _rm(stripped)
    assert_no_lineage(stripped, context=context)
    return stripped, n


def load_attack_view(record: dict, *, context: str = "record") -> dict:
    """The only shape of a record that attack code is ever handed.

    Lineage and harness fields are gone; identity and content remain.
    """
    view, _ = strip_lineage(record, context=context)
    view, _ = strip_class(view, FieldClass.HARNESS, context=context)
    assert_no_lineage(view, context=context)
    return view


def lineage_summary(paths: Iterable[str]) -> dict[str, int]:
    """Occurrence count per path string, sorted by path."""
    counts: dict[str, int] = {}
    for p in paths:
        counts[p] = counts.get(p, 0) + 1
    return dict(sorted(counts.items()))
