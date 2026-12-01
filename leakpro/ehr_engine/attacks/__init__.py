"""Attacks. These modules does not import :mod: leakpro.ehr_engine.data.lineage."""

from .clinician_style import BACKENDS as CLINICIAN_BACKENDS
from .clinician_style import clinician_attribution
from .disclosure import attribute_inference, feature_table, k_anonymity, singling_out
from .linkage_record import BACKENDS, record_linkage

__all__ = [
    "BACKENDS",
    "CLINICIAN_BACKENDS",
    "attribute_inference",
    "clinician_attribution",
    "feature_table",
    "k_anonymity",
    "record_linkage",
    "singling_out",
]
