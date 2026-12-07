"""LeakPro integration: EHR is a first-class attack type, not a side import.

Covers the path Phase A opened, schema -> modality registry -> scheduler
dispatch -> factory -> attack -> saved result and guards the two schema
behaviours that the integration changed: target is optional for synthetic
audits and still required for the model-based ones.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

# conftest.py puts both working_dir/ and LeakPro/ on sys.path.
from leakpro.attacks.ehr_attacks.ehr_result import EHRResult
from leakpro.input_handler.ehr_handler import EHRHandler
from leakpro.leakpro import LeakPro, modality_extensions
from leakpro.reporting.report_handler import ReportHandler
from leakpro.schemas import LeakProConfig

def environment_ready() -> bool:
    """True when data sample and a PostgreSQL server are reachable."""
    from leakpro.ehr_engine.paths import default_data_dir

    try:
        default_data_dir()
    except FileNotFoundError:
        return False
    try:
        from sqlalchemy import create_engine, text

        from leakpro.ehr_engine.data.db import get_url

        with create_engine(get_url()).connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception:
        return False
    return True

# Only the three end-to-end DB tests below need a reachable PostgreSQL server;
# the rest of the module runs everywhere.
DATABASE_READY = environment_ready()
needs_database = pytest.mark.skipif(
    not DATABASE_READY,
    reason="needs data sample (LEAKPRO_EHR_DATA_DIR) and running PostgreSQL",
)

# A run of the full audit takes minutes; for dispatch correctness we only need
# the engine to execute and return its findings dict.
FAST_ENGINE_OVERRIDES = {
    "linkage_backends": [],
    "section_relations": [],
    "clinician_backends": [],
    "inference_secrets": [],
    "singling_out_cols": [],
    "verbatim_enabled": False,
    "permutations": 10,
}


def _synthetic_config(output_dir: Path, **audit_extra: object) -> dict:
    return {
        "audit": {
            "random_seed": 42,
            "attack_type": "synthetic",
            "data_modality": "ehr",
            "output_dir": str(output_dir),
            "attack_list": [{"attack": "ehr_audit", **FAST_ENGINE_OVERRIDES}],
            **audit_extra,
        }
    }


def _write_config(tmp_path: Path, payload: dict) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "audit.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


# ---------------------- schema ----------------------


def test_synthetic_audit_needs_no_target(tmp_path: Path) -> None:
    config = LeakProConfig(**_synthetic_config(tmp_path))
    assert config.target is None
    assert config.audit.attack_type == "synthetic"


def test_model_attacks_still_require_target() -> None:
    payload = {
        "audit": {
            "attack_type": "mia",
            "data_modality": "tabular",
            "output_dir": "./out",
            "attack_list": [{"attack": "population"}],
        }
    }
    with pytest.raises(ValueError, match="target"):
        LeakProConfig(**payload)


def test_ehr_is_a_registered_modality() -> None:
    config = LeakProConfig(
        **{
            "audit": {
                "attack_type": "synthetic",
                "data_modality": "ehr",
                "output_dir": "./out",
                "attack_list": [{"attack": "ehr_audit"}],
            }
        }
    )
    assert config.audit.data_modality == "ehr"
    # setup_handler looks the modality up unconditionally; a missing key would
    # be an unguarded KeyError on every EHR run.
    assert "ehr" in modality_extensions


# ---------------------- hosted engine ----------------------


def test_ehr_engine_is_reachable_from_leakpro() -> None:
    # The engine is hosted inside LeakPro (leakpro.ehr_engine); the sys.path
    # bridge to a sibling checkout was removed with the merge.
    from leakpro.ehr_engine.data.loader import load_sample
    from leakpro.ehr_engine.data.lineage import load_ground_truth
    from leakpro.ehr_engine.runner import DEFAULT_CONFIG, resolve_data_dir, run

    assert callable(run) and callable(resolve_data_dir)
    assert "permutations" in DEFAULT_CONFIG
    assert callable(load_sample) and callable(load_ground_truth)


# ---------------------- end to end ----------------------


@needs_database
def test_leakpro_dispatches_a_synthetic_audit(tmp_path: Path) -> None:
    """The whole point: LeakPro's scheduler reaches our engine and back."""
    output_dir = tmp_path / "out"
    config_path = _write_config(tmp_path, _synthetic_config(output_dir))

    # LeakPro's API takes handler classes, each example passes one and
    # instantiates inside setup_handler().
    results = LeakPro(EHRHandler, str(config_path)).run_audit(create_pdf=False)

    assert len(results) == 1
    result = results[0]
    assert result.result_type == "EHRResult"
    assert result.result_name == "ehr_audit"
    # The engine's own structure, proving this is a real run and not a stub.
    assert "meta" in result.payload
    assert "attacks" in result.payload
    assert "disclosure" in result.payload
    assert result.payload["meta"]["config"]["threat_model"] == "tm2"

    # Result persisted where LeakPro puts every other attack's output.
    saved = list((output_dir / "results").glob(f"{result.id}/*.json"))
    assert saved, "scheduler did not persist the result"
    on_disk = json.loads(saved[0].read_text(encoding="utf-8"))
    assert on_disk["result_name"] == "ehr_audit"
    assert "attacks" in on_disk


@needs_database
def test_handler_shares_one_sample_across_the_run(tmp_path: Path) -> None:
    handler = EHRHandler()
    assert handler._sample is None
    first = handler.sample
    assert handler._sample is first # loaded once, then reused
    assert "synthetic" in first and "mock" in first
    assert handler.dataset is not None
    assert len(handler.dataset) > 0
    # Ground truth loads through the same resolved data dir.
    assert handler.ground_truth is not None


# ---------------------- reporting ----------------------


def _sample_result() -> EHRResult:
    return EHRResult.build(
        result_name="ehr_audit",
        payload={"attacks": {"record_linkage": {"hit_at_1": 0.4219, "baseline": 0.0152}}},
        config={"name": "ehr_audit"},
    )


def test_ehr_result_is_accepted_by_leakpro_report(tmp_path: Path) -> None:
    result = _sample_result()
    handler = ReportHandler(results=[result], report_dir=str(tmp_path))

    # Registered and grouped under the class name create_results() keys on.
    assert "EHRResult" in handler.leakpro_types
    assert handler.pdf_results["EHRResult"] == []

    handler.create_report()

    tex = (tmp_path / "LeakPro_output.tex").read_text(encoding="utf-8")
    assert "EHRResult" in tex
    # The engine's numbers make it into the document, not just the headings (names LaTeX-escaped).
    assert "ehr\\_audit" in tex
    assert "0.4219" in tex


def test_ehr_result_rejects_unregistered_types(tmp_path: Path) -> None:
    class NotAResult:
        pass

    with pytest.raises(AssertionError, match="not a registered result type"):
        ReportHandler(results=[NotAResult()], report_dir=str(tmp_path))


def test_ehr_result_save_writes_findings_json(tmp_path: Path) -> None:
    result = _sample_result()
    result.save(attack_obj=None, output_dir=str(tmp_path))

    saved = list((tmp_path / "results").glob(f"{result.id}/*.json"))
    assert len(saved) == 1
    on_disk = json.loads(saved[0].read_text(encoding="utf-8"))
    assert on_disk["result_name"] == "ehr_audit"
    assert on_disk["attacks"]["record_linkage"]["hit_at_1"] == pytest.approx(0.4219)


def test_ehr_result_id_is_stable_for_a_given_config() -> None:
    first = _sample_result()
    second = _sample_result()
    assert first.id == second.id
    assert first.id != EHRResult.build(
        result_name="ehr_audit", payload={}, config={"name": "different"}
    ).id


# ---------------------- per-family scheduling ----------------------
# The claim that makes the integration worth anything: scheduling a single
# family through LeakPro is the same computation as running it inside the whole
# audit. These assertions are what stop the two drifting apart.

# Cheap but non-empty: one backend per family, small inference/singling budgets.
EQUIVALENCE_OVERRIDES = {
    "linkage_backends": ["char"],
    "section_backends": ["char"],
    "clinician_backends": ["word"],
    "inference_secrets": ["sex"],
    "inference_attacks": 25,
    "singling_out_cols": [1],
    "singling_out_attacks": 10,
    "verbatim_null_controls": 3,
    "permutations": 100,
}

FAMILY_OVERRIDES = {
    "record_linkage": {"linkage_backends": ["char"], "permutations": 100},
    "section_linkage": {"section_backends": ["char"], "permutations": 100},
    "clinician_attribution": {"clinician_backends": ["word"], "permutations": 100},
    "disclosure": {
        "inference_secrets": ["sex"],
        "inference_attacks": 25,
        "singling_out_cols": [1],
        "singling_out_attacks": 10,
    },
    "verbatim": {"verbatim_null_controls": 3},
    "pii": {},
    "temporal": {"permutations": 100},
    "aggregation": {"permutations": 100},
    "ehr_audit": EQUIVALENCE_OVERRIDES,
}

FAMILIES = (
    "record_linkage",
    "section_linkage",
    "clinician_attribution",
    "disclosure",
    "verbatim",
    "pii",
    "temporal",
    "aggregation",
)


def _run_through_leakpro(tmp_path: Path, name: str, tag: str) -> dict:
    output_dir = tmp_path / tag
    payload = {
        "audit": {
            "random_seed": 42,
            "attack_type": "synthetic",
            "data_modality": "ehr",
            "output_dir": str(output_dir),
                "attack_list": [{"attack": name, **FAMILY_OVERRIDES[name]}],
        }
    }
    results = LeakPro(EHRHandler, str(_write_config(tmp_path / tag, payload))).run_audit(
        create_pdf=False
    )
    assert len(results) == 1
    return results[0].payload


def test_per_family_attack_is_registered() -> None:
    from leakpro.attacks.ehr_attacks.attack_factory_ehr import AttackFactoryEHR

    for name in FAMILIES:
        assert name in AttackFactoryEHR.attack_classes, f"{name} not schedulable from YAML"


@needs_database
def test_each_deterministic_family_matches_the_whole_audit(tmp_path: Path) -> None:
    """Each family should be bit-identical whether scheduled alone or whole.

    disclosure used to be excluded because its evaluators sampled without a
    seed; both wrappers now take an engine-derived seed, so the whole-audit
    path (results["disclosure"]) and the single-family path consume
    identical child streams and must agree.
    """
    whole = _run_through_leakpro(tmp_path, "ehr_audit", "whole")

    # The whole-audit payload is the engine's own results dict, so the families
    # sit at the same paths they occupy there.
    for family, path in (
        ("record_linkage", ("attacks", "record_linkage")),
        ("section_linkage", ("attacks", "section_linkage")),
        ("clinician_attribution", ("attacks", "clinician_attribution")),
        ("verbatim", ("verbatim",)),
        ("pii", ("pii",)),
        ("temporal", ("attacks", "temporal")),
        ("aggregation", ("attacks", "aggregation")),
        ("disclosure", ("disclosure",)),
    ):
        solo = _run_through_leakpro(tmp_path, family, family)
        expected = whole
        for step in path:
            expected = expected[step]
        assert solo[family] == expected, f"{family} differs when scheduled alone"


def test_section_linkage_needs_no_ground_truth() -> None:
    # lineage_pairs.parquet already carries the section relationships, so
    # loading the ground-truth object for this family would be wasted work.
    from leakpro.attacks.ehr_attacks.attack_clinician_attribution import AttackClinicianAttribution
    from leakpro.attacks.ehr_attacks.attack_section_linkage import AttackSectionLinkage

    assert AttackSectionLinkage.needs_ground_truth is False
    assert AttackClinicianAttribution.needs_ground_truth is True
