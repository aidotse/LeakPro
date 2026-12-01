"""Source-format adapters onto the canonical model.

Each adapter ships its own :class: leakpro.ehr_engine.adapters.base.SchemaSpec, so the
answer-key field names travel with the format rather than living in shared code.
"""

from .base import Adapter, SchemaSpec, classify_path, strip_fields
from .sample import SampleAdapter, load_sample

__all__ = [
    "Adapter",
    "SchemaSpec",
    "SampleAdapter",
    "classify_path",
    "load_sample",
    "strip_fields",
]
