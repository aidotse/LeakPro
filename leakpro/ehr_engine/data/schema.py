"""Classification of every field in a record.

Four classes:

LINEAGE:
    States the answer. Stripped at load time; attack code can never read them.

HARNESS:
    Export/generation artefacts carrying no clinical information (run
    timestamps, processing timers, always-``null`` slots, placeholder
    demographics). Stripped: they add noise and no signal.

IDENTITY:
    Stable handles needed to join attack output to the evaluation side
    (record_id, profile_id, note_id, parent_id). Kept, but
    not used as a comparison feature.

CONTENT:
    Everything else, the attack surface a real adversary could read.

The path lists live with the adapter, not here. Which field names
constitute the answer key is a property of one source format; hard-coding a
single sample's names in shared code would mean a second client's lineage
fields are never stripped. :mod: leakpro.ehr_engine.adapters.sample owns this sample's
:class: leakpro.ehr_engine.adapters.base.SchemaSpec; this module delegates to it so
there is one definition.

Paths are canonical dotted paths with [] for one level of list traversal,
e.g. notes[].sections[].heading.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from leakpro.ehr_engine.adapters.base import SchemaSpec


class FieldClass(str, Enum):
    """Semantic classes a source column may be declared as."""

    LINEAGE = "lineage"
    HARNESS = "harness"
    IDENTITY = "identity"
    CONTENT = "content"


def _spec() -> "SchemaSpec":
    # Imported lazily: the adapter module reads JSON through .loader, and a
    # module-level import here would close that loop.
    from leakpro.ehr_engine.adapters.sample import SPEC  # noqa: PLC0415

    return SPEC


def classify(path: str) -> FieldClass:
    """Classify one canonical field path against this sample's schema spec."""
    # Deferred for the same reason as _spec(): adapters.base imports
    # data.canonical at module scope, so a module-level import of it here closes
    # the loop whenever this package happens to be imported first.
    from leakpro.ehr_engine.adapters.base import classify_path  # noqa: PLC0415

    return FieldClass(classify_path(path, _spec()))


def is_lineage(path: str) -> bool:
    """Whether path names an answer-key (lineage) column."""
    return classify(path) is FieldClass.LINEAGE


def lineage_paths() -> frozenset[str]:
    """The source's answer-key paths. Provided by the adapter."""
    return _spec().lineage_paths


def harness_paths() -> frozenset[str]:
    """Paths reserved for the evaluation harness, stripped before attacks. Provided by the adapter."""
    return _spec().harness_paths


def identity_paths() -> frozenset[str]:
    """Paths classed as direct identity, visible to the adversary. Provided by the adapter."""
    return _spec().identity_paths
