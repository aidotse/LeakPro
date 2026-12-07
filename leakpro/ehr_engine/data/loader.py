r"""Record loading.

Everything the attack side sees goes through :func: load_records, which
delegates to the sample adapter and returns canonical records. json.load
always runs on a file opened with encoding="utf-8" so the ASCII-escaped
\\u00e4 bytes in source_records/ decode to real Swedish characters.

Record counts are detected, never hard-coded.

The adapter import is deliberately local: leakpro.ehr_engine.adapters.sample reads
JSON through this module and a module-level import would close the loop.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

from .canonical import CanonicalRecord, Note, Section, validate_dataset

# Backward-compatible name. Callers written against the pre-canonical API keep
# working; the object they get back is the typed record, not a raw dict.
Record = CanonicalRecord

SUBDIRS = {
    "synthetic": "synthetic_records",
    "mock": "source_records",
    "censored": "source_records_censored",
}


def read_json(path: Path) -> Any: # noqa: ANN401
    """UTF-8 decode then parse, the only sanctioned JSON entry point."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _list_json(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"not a directory: {directory}")
    return sorted(p for p in directory.iterdir() if p.suffix == ".json")


def load_raw(directory: Path) -> list[dict]:
    """Unstripped records. Evaluation side only."""
    return [read_json(p) for p in _list_json(directory)]


def load_records(directory: Path, kind: str | None = None) -> list[CanonicalRecord]:
    """Load directory into canonical records, lineage stripped."""
    from leakpro.ehr_engine.adapters.sample import SampleAdapter  # noqa: PLC0415

    records = SampleAdapter().load(Path(directory))
    if kind is None:
        return records
    return [r.with_kind(kind) for r in records]


def load_sample(data_dir: Path) -> dict[str, list[CanonicalRecord]]:
    """Load whichever of the known subdirectories exist."""
    from leakpro.ehr_engine.adapters.sample import load_sample as _load  # noqa: PLC0415

    return _load(Path(data_dir))


def counts(sample: dict[str, list[CanonicalRecord]]) -> dict[str, dict[str, int]]:
    """Record / note / section census per subset."""
    out: dict[str, dict[str, int]] = {}
    for kind, records in sample.items():
        out[kind] = {
            "records": len(records),
            "notes": sum(r.n_notes for r in records),
            "sections": sum(r.n_sections for r in records),
            "chars": sum(len(r.text) for r in records),
        }
    return out


def iter_sections(
    records: Iterable[CanonicalRecord],
) -> Iterator[tuple[CanonicalRecord, Note, Section]]:
    """Yield (record, note, section) for every section of every record."""
    for record in records:
        for note, section in record.iter_sections():
            yield record, note, section


def validate(sample: dict[str, list[CanonicalRecord]]) -> None:
    """Dataset-level integrity for every subset in sample."""
    for kind, records in sample.items():
        validate_dataset(records, context=kind)
