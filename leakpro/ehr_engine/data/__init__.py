"""Data access layer.

canonical is the model everything downstream reads.

loader and strip / schema are attack-visible.

lineage is the evaluation side and needs to never be imported from an attack
module -- enforced by tests/test_no_lineage_leak.py.
"""

from .canonical import (
    CanonicalRecord,
    Diagnosis,
    Note,
    Patient,
    Practitioner,
    SchemaViolationError,
    Section,
    validate_dataset,
)
from .loader import Record, counts, iter_sections, load_records, load_sample, read_json
from .schema import FieldClass, classify, is_lineage
from .strip import (
    LineageLeakError,
    assert_no_lineage,
    find_lineage_paths,
    load_attack_view,
    strip_class,
    strip_lineage,
)

__all__ = [
    "CanonicalRecord",
    "Diagnosis",
    "FieldClass",
    "LineageLeakError",
    "Note",
    "Patient",
    "Practitioner",
    "Record",
    "SchemaViolationError",
    "Section",
    "assert_no_lineage",
    "classify",
    "counts",
    "find_lineage_paths",
    "is_lineage",
    "iter_sections",
    "load_attack_view",
    "load_sample",
    "load_records",
    "read_json",
    "strip_class",
    "strip_lineage",
    "validate_dataset",
]
