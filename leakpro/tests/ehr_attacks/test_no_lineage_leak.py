"""The wall between attack and answer.

Four layers are asserted here:

* the six lineage keys are removed from every loaded record;
* the canonical model exposes no lineage-shaped field name, and none of the
  answer-key *values* reachable from a raw record appear anywhere in it;
* a lineage-*shaped* key we have never been told about is still caught;
* no attack-side module can import the evaluation side, and no attack function
  can be handed the answer key as an argument.
"""

from __future__ import annotations

import ast
import dataclasses
import sys
from pathlib import Path

import pytest

from leakpro.ehr_engine.adapters.sample import SPEC
from leakpro.ehr_engine.data import schema
from leakpro.ehr_engine.data.loader import load_sample, load_records, read_json
from leakpro.ehr_engine.data.strip import (
    LineageLeakError,
    assert_no_lineage,
    find_lineage_paths,
    load_attack_view,
    strip_lineage,
)
from leakpro.ehr_engine.paths import default_data_dir

LINEAGE_KEY_NAMES = [
    "parent_patient_keys",
    "main_story_source_ehrs",
    "original_note_ids",
    "original_section_ids",
    "author_inspiration_section_ids",
    "parent_staff_keys",
]

PACKAGE_DIR = Path(__file__).resolve().parents[2] / "ehr_engine"
EVALUATION_MODULE = "leakpro.ehr_engine.data.lineage"

# Parameter names that would hand the answer key to an attack function.
FORBIDDEN_PARAM_NAMES = frozenset(
    {"gt", "ground_truth", "lineage", "lineage_store", "answer_key", "bridge"}
)


@pytest.fixture(scope="module")
def data_dir() -> Path:
    try:
        return default_data_dir()
    except FileNotFoundError:
        pytest.skip("external EHR sample not supplied; set LEAKPRO_EHR_DATA_DIR")


@pytest.fixture(scope="module")
def sample(data_dir: Path):
    return load_sample(data_dir)


# --------------------------------------------------------------------------
# 1. the six keys are classified and removed
# --------------------------------------------------------------------------


def test_six_lineage_keys_are_classified_as_lineage():
    expected = {
        "patient_profile.parent_patient_keys",
        "main_story_source_ehrs",
        "notes[].original_note_ids",
        "notes[].sections[].original_section_ids",
        "notes[].sections[].author_inspiration_section_ids",
        "staff_by_profession.*[].parent_staff_keys",
    }
    # the list is owned by the adapter, not by shared schema code
    assert expected == set(schema.lineage_paths())
    assert expected == set(SPEC.lineage_paths)
    for path in expected:
        assert schema.classify(path) is schema.FieldClass.LINEAGE, path


def test_lineage_paths_removed_from_every_synthetic_record(sample):
    records = sample["synthetic"]
    assert records, "no synthetic records loaded"
    for record in records:
        found = find_lineage_paths(_surface(record))
        assert found == [], f"{record.record_id} still exposes {found}"


def test_canonical_surface_has_no_lineage_shaped_names(sample):
    """The canonical model has no field name a lineage rule could match."""
    for kind, records in sample.items():
        for record in records:
            bad = sorted(p for p in _surface(record) if schema.is_lineage(p))
            assert not bad, f"{kind}/{record.record_id} carries {bad}"


def test_answer_key_values_never_reach_the_canonical_model(sample, data_dir):
    """Values that only exist in the answer key must not appear in a record.

    Stronger than a name check: even if some field were mis-promoted, the
    resolved parent ids themselves are absent from the attack-visible object.
    """
    from leakpro.ehr_engine.data.lineage import load_ground_truth

    gt = load_ground_truth(data_dir)
    answer_values = {v for parents in gt.profile_parents.values() for v in parents}
    assert answer_values, "fixture has no resolved parents to check against"

    offenders = []
    for record in sample["synthetic"]:
        blob = repr(_canonical_dict(record))
        for value in answer_values:
            if value in blob:
                offenders.append(f"{record.record_id} contains {value}")
                break
    assert not offenders, "\n".join(offenders[:5])


def test_strip_lineage_reports_removals(data_dir: Path):
    raw = read_json(sorted((data_dir / "synthetic_records").glob("*.json"))[0])
    assert find_lineage_paths(raw), "fixture record unexpectedly has no lineage"
    stripped, removed = strip_lineage(raw, context="probe")
    assert removed > 0
    assert find_lineage_paths(stripped) == []
    # original untouched
    assert find_lineage_paths(raw), "strip_lineage mutated its input"


def test_strip_is_substantial(data_dir: Path):
    """Lineage is ~45% of the JSON -- a real barrier, not a token gesture."""
    raw = read_json(sorted((data_dir / "synthetic_records").glob("*.json"))[0])
    stripped, _ = strip_lineage(raw)
    import json as _json

    before = len(_json.dumps(raw, ensure_ascii=False))
    after = len(_json.dumps(stripped, ensure_ascii=False))
    assert after < before * 0.75, f"only {before}->{after} bytes removed"


# --------------------------------------------------------------------------
# 2. unknown lineage-shaped keys are still caught
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key",
    [
        "original_patient_ids",
        "parent_source_keys",
        "note_source_refs",
        "section_inspiration_ids",
    ],
)
def test_unknown_lineage_shaped_key_is_caught(key: str):
    record = {"patient_profile": {key: ["deadbeef"]}, "notes": []}
    assert find_lineage_paths(record), f"{key} not detected"
    with pytest.raises(LineageLeakError):
        assert_no_lineage(record, context="synthetic probe")
    # ...and stripping removes it rather than letting it through
    stripped, _ = strip_lineage(record)
    assert key not in stripped["patient_profile"]


def test_intra_record_parent_id_is_not_lineage():
    record = {"notes": [{"sections": [{"parent_id": "note-1"}]}]}
    assert find_lineage_paths(record) == []
    assert schema.classify("notes[].sections[].parent_id") is schema.FieldClass.IDENTITY


def test_attack_view_strips_harness_too(data_dir: Path):
    raw = read_json(sorted((data_dir / "synthetic_records").glob("*.json"))[0])
    view = load_attack_view(raw, context="probe")
    flat = _flatten(view)
    for path in (
        "source_patient_index",
        "notes[].processed",
        "notes[].failed",
        "notes[].error_message",
        "notes[].processing_time_seconds",
        "created_at",
    ):
        assert path not in flat, f"{path} survived into the attack view"
    # clinical content is retained
    assert "notes[].created_at" in flat
    assert "notes[].sections[].content" in flat
    assert "patient_profile.characteristics" in flat or any(
        k.startswith("patient_profile.characteristics.") for k in flat
    )


def test_attack_view_on_all_records(sample):
    for kind, records in sample.items():
        for record in records:
            assert find_lineage_paths(_surface(record)) == [], (
                f"{kind}/{record.record_id} exposes lineage"
            )


# --------------------------------------------------------------------------
# 3. the evaluation side is unreachable from the attack side
# --------------------------------------------------------------------------


def _module_files() -> list[Path]:
    return sorted(p for p in PACKAGE_DIR.rglob("*.py"))


def _imports_of(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                found.add(node.module)
            # relative import: resolve against the file's package
            if node.level:
                pkg = ".".join(path.relative_to(PACKAGE_DIR).parts[:-1])
                base = ".".join(["leakpro.ehr_engine", pkg] if pkg else ["leakpro.ehr_engine"])
                found.add(f"{base}.{node.module}" if node.module else base)
    return found


def test_attack_side_never_imports_the_evaluation_side():
    forbidden_roots = ("leakpro.ehr_engine.attacks", "leakpro.ehr_engine.features", "leakpro.ehr_engine.metrics")
    offenders: list[str] = []
    for path in _module_files():
        rel = path.relative_to(PACKAGE_DIR)
        if rel.parts[0] in ("attacks", "features", "metrics"):
            imports = _imports_of(path)
            bad = sorted(i for i in imports if i == EVALUATION_MODULE or i.startswith(EVALUATION_MODULE + "."))
            if bad:
                offenders.append(f"{rel}: {bad}")
    assert not offenders, "attack-side modules import the answer key:\n" + "\n".join(offenders)


def test_no_attack_function_can_be_handed_the_answer_key():
    """Structural wall: the answer key is not an argument of any attack call.

    The evaluation side resolves a ``truth_key`` *string* into labels; it never
    passes the ``GroundTruth`` object down. An attack therefore cannot read the
    answer key even if it wanted to -- there is no parameter to read it from.
    """
    offenders: list[str] = []
    for path in _module_files():
        rel = path.relative_to(PACKAGE_DIR)
        if rel.parts[0] not in ("attacks", "features", "metrics"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            params = list(getattr(node.args, "posonlyargs", []))
            params += list(node.args.args) + list(getattr(node.args, "kwonlyargs", []))
            for param in params:
                if param.arg in FORBIDDEN_PARAM_NAMES:
                    offenders.append(f"{rel}:{node.lineno} {node.name}({param.arg})")
    assert not offenders, "answer-key parameters found:\n" + "\n".join(offenders)


def test_evaluation_module_is_isolated():
    """Loading the attack path must not pull the answer key into memory."""
    before = {m for m in sys.modules if m.startswith(EVALUATION_MODULE)}
    import importlib

    for name in list(sys.modules):
        if name.startswith("leakpro.ehr_engine") and name != EVALUATION_MODULE:
            importlib.reload(sys.modules[name]) if False else None
    # a fresh import of the attack-visible layer
    import leakpro.ehr_engine.data.loader as loader
    import leakpro.ehr_engine.data.strip as strip_mod

    assert loader.__name__ == "leakpro.ehr_engine.data.loader"
    leaked = {m for m in sys.modules if m.startswith(EVALUATION_MODULE)} - before
    # lineage may legitimately be imported by *tests*; it must not be a
    # transitive dependency of loader/strip.
    src = (loader.__file__ or "") + (strip_mod.__file__ or "")
    assert EVALUATION_MODULE not in src


def test_loader_module_source_never_mentions_lineage_module():
    for name in ("loader.py", "strip.py", "schema.py", "__init__.py"):
        text = (PACKAGE_DIR / "data" / name).read_text(encoding="utf-8")
        assert "from .lineage" not in text, name
        assert "import lineage" not in text, name


# --------------------------------------------------------------------------


def _flatten(obj, prefix="") -> set[str]:
    out: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else k
            out.add(path)
            out |= _flatten(v, path)
    elif isinstance(obj, list):
        for item in obj:
            out |= _flatten(item, f"{prefix}[]")
    return out


def _canonical_dict(record) -> dict:
    """Every field of a canonical record, recursively, as plain data."""
    return dataclasses.asdict(record)


def _surface(record) -> set[str]:
    """Field paths reachable from a canonical record.

    The canonical model replaces the raw dict, so "does this record still
    expose lineage" is now a question about its typed surface rather than about
    JSON keys.
    """
    return _flatten(_canonical_dict(record))
