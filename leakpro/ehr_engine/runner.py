"""EVALUATION SIDE. Orchestrates every attack and returns one results dict.

Nothing here is imported by the attack modules, runner sits above
evaluate, which sits above data.lineage.

The per-family functions below are the unit LeakPro schedules: each returns
the sub-dict that :func: run used to assemble inline, so a family run
through LeakPro produces the same numbers as the same family run here.
"""

from __future__ import annotations

import platform
import time
import zlib
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .attacks.clinician_style import clinician_attribution
from .attacks.disclosure import (
    attribute_inference,
    feature_table,
    k_anonymity,
    singling_out,
)
from .attacks.linkage_record import record_linkage
from .data.lineage import GroundTruth, load_ground_truth
from .data.loader import counts
from .environment import environment_report
from .evaluate import score_attack
from .metrics.controls import load_section_pairs, section_pair_control
from .metrics.groups import grouped_attribution
from .paths import default_data_dir

PROJECT_ROOT = Path(__file__).resolve().parent.parent

Progress = Callable[[str], None]


def _silent(_message: str) -> None:
    """Default progress sink: discard."""


DEFAULT_CONFIG: dict[str, Any] = {
    "data_dir": None,
    "source": "postgres",
    "output_dir": "output",
    "threat_model": "tm2",
    "linkage_backends": ["char", "word", "structural", "ensemble", "embed"],
    "linkage_routes": ["profile", "story"],
    "linkage_k": [1, 5, 10],
    "section_relations": ["content_inspiration", "style_inspiration"],
    "section_backends": ["char", "word"],
    "section_max_pairs": 5000,
    "clinician_backends": ["word", "char", "ensemble"],
    "pii_enabled": True,
    "pii_top_per_query": 3,
    "inference_secrets": ["top_heading", "top_note_type", "sex", "top_profession"],
    "inference_aux": [
        "sex",
        "age",
        "n_notes",
        "n_sections",
        "n_headings",
        "top_profession",
    ],
    "inference_attacks": 200,
    "inference_reps": 10,
    "singling_out_cols": [1, 2],
    "singling_out_attacks": 50,
    "singling_out_reps": 10,
    "singling_out_max_attempts": 1_000_000,
    "quasi_identifiers": ["sex", "age", "top_profession", "top_note_type"],
    "verbatim_enabled": True,
    "verbatim_seed": 40,
    "verbatim_null_controls": 20,
    "temporal_enabled": True,
    "temporal_representations": ["absolute", "elapsed", "gaps", "normalized", "summary", "events"],
    "temporal_distances": ["dtw", "msm"],
    "temporal_k": [1, 5, 10],
    "aggregation_enabled": True,
    "aggregation_routes": ["profile", "story"],
    "aggregation_pca_components": [5, 10, 25, 50],
    "aggregation_include_copula": True,
    "aggregation_patient_text_features": 1024,
    "aggregation_temporal_bins": 16,
    "permutations": 1000,
    "seed": 0,
}


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """YAML config merged over :data:`DEFAULT_CONFIG`."""
    config = dict(DEFAULT_CONFIG)
    if path is None:
        return config
    import yaml  # noqa: PLC0415

    with open(path, encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    unknown = set(loaded) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    config.update(loaded)
    if config.get("source") != "postgres":
        raise ValueError("EHR audits require PostgreSQL as the attack-side record source.")
    return config


def resolve_data_dir(config: dict[str, Any]) -> Path:
    """Resolve data_dir from the config, falling back to default_data_dir()."""
    if config.get("data_dir"):
        return Path(config["data_dir"]).expanduser().resolve()
    return default_data_dir()


# ---------------------- attack families ---------------------------

def family_record_linkage(
    sample: dict[str, Any],
    gt: GroundTruth,
    cfg: dict[str, Any],
    *,
    progress: Progress = _silent,
) -> list[dict[str, Any]]:
    """Record-level linkage, over each configured route and backend."""
    reports: list[dict] = []
    for route in cfg["linkage_routes"]:
        for backend in cfg["linkage_backends"]:
            progress(f"linkage route={route} backend={backend}")
            try:
                result = record_linkage(
                    sample["synthetic"],
                    sample["mock"],
                    route=route,
                    backend=backend,
                    k_values=tuple(cfg["linkage_k"]),
                )
            except Exception as exc:
                progress(f"  skipped: {type(exc).__name__}: {exc}")
                continue
            reports.append(
                score_attack(result, gt, n_perm=int(cfg["permutations"]))
            )
    return reports


def family_section_linkage(
    data_dir: Path,
    cfg: dict[str, Any],
    *,
    progress: Progress = _silent,
) -> dict[str, Any]:
    """Section-level two-choice linkage, with same-heading controls."""
    section_path = data_dir / "lineage_pairs.parquet"
    section_out: dict[str, Any] = {"available": section_path.exists()}
    if not section_path.exists():
        return section_out

    pairs = load_section_pairs(section_path)
    from .features.lexical import TextSpace  # noqa: PLC0415

    for relation in cfg["section_relations"]:
        for backend in cfg["section_backends"]:
            progress(f"section control {relation}/{backend}")
            space = TextSpace.char_ngrams() if backend == "char" else TextSpace.word_ngrams()
            control = section_pair_control(
                pairs,
                space,
                name=f"{relation}/{backend}",
                relations=(relation,),
                max_pairs=cfg["section_max_pairs"],
            )
            section_out[f"{relation}/{backend}"] = control.to_dict()
    return section_out


def family_clinician_attribution(
    sample: dict[str, Any],
    gt: GroundTruth,
    cfg: dict[str, Any],
    *,
    progress: Progress = _silent,
) -> dict[str, Any]:
    """Whether a synthetic note ties back to the clinician who wrote its source."""
    clinician_out: dict[str, Any] = {}
    for backend in cfg["clinician_backends"]:
        progress(f"clinician attribution backend={backend}")
        try:
            result = clinician_attribution(
                sample["synthetic"], sample["mock"], backend=backend
            )
        except Exception as exc:
            progress(f"  skipped: {type(exc).__name__}: {exc}")
            continue
        report = score_attack(result, gt, n_perm=int(cfg["permutations"]))
        truths = [
            gt.clinician_note_truth.get(q, set()) for q in result.query_ids
        ]
        report["decomposition"] = grouped_attribution(
            result.scores, result.candidate_ids, truths
        )
        clinician_out[backend] = report
    return clinician_out


def _disclosure_seed(base: int, label: str) -> int:
    """Stable per-attack seed mixing the engine seed with a fixed label.

    crc32 (not Python hash()) keeps the value process-independent;
    SeedSequence decorrelates the two mixed integers.
    """
    return int(
        np.random.SeedSequence([int(base), zlib.crc32(label.encode("utf-8"))]).generate_state(1, dtype=np.uint32)[0]
    )


def family_disclosure(
    sample: dict[str, Any],
    cfg: dict[str, Any],
    *,
    progress: Progress = _silent,
) -> dict[str, Any]:
    """Distinctiveness plus attribute inference and singling out."""
    disclosure: dict[str, Any] = {
        "k_anonymity": {
            "mock": k_anonymity(sample["mock"], cfg["quasi_identifiers"]),
            "synthetic": k_anonymity(sample["synthetic"], cfg["quasi_identifiers"]),
        },
        "quasi_identifiers": list(cfg["quasi_identifiers"]),
    }

    ori = feature_table(sample["mock"])
    syn = feature_table(sample["synthetic"])
    disclosure["feature_columns"] = list(ori.columns)

    inference: dict[str, Any] = {}
    base_seed = int(cfg["seed"])
    for secret in cfg["inference_secrets"]:
        progress(f"attribute inference secret={secret}")
        try:
            inference[secret] = attribute_inference(
                ori,
                syn,
                cfg["inference_aux"],
                secret,
                n_attacks=int(cfg["inference_attacks"]),
                n_jobs=1,
                n_reps=int(cfg["inference_reps"]),
                seed=_disclosure_seed(base_seed, f"inference:{secret}"),
            )
        except Exception as exc:
            inference[secret] = {"error": f"{type(exc).__name__}: {exc}"}
    disclosure["attribute_inference"] = inference

    singling: dict[str, Any] = {}
    for n_cols in cfg["singling_out_cols"]:
        progress(f"singling out n_cols={n_cols}")
        try:
            singling[f"n_cols_{n_cols}"] = singling_out(
                ori,
                syn,
                n_cols=int(n_cols),
                n_attacks=int(cfg["singling_out_attacks"]),
                n_jobs=1,
                max_attempts=cfg["singling_out_max_attempts"],
                n_reps=int(cfg["singling_out_reps"]),
                seed=_disclosure_seed(base_seed, f"singling:n_cols={n_cols}"),
            )
        except Exception as exc:
            singling[f"n_cols_{n_cols}"] = {"error": f"{type(exc).__name__}: {exc}"}
    disclosure["singling_out"] = singling

    return disclosure


def family_verbatim(
    sample: dict[str, Any],
    gt: GroundTruth,
    cfg: dict[str, Any],
    *,
    progress: Progress = _silent,
) -> dict[str, Any]:
    """Exact-copy leakage, with the boilerplate baseline that makes it mean something.

    A cosine can be satisfied by paraphrase; this asks whether any span of
    synthetic text is an exact character-for-character copy of mock text,
    and whether such a span identifies its source. The null control is what
    makes the number interpretable: Swedish clinical templates make unrelated
    records share long passages, so a raw "longest match" means nothing on
    its own.
    """
    from .attacks.verbatim import null_span_distribution, span_thresholds, verbatim_report  # noqa: PLC0415

    seed = int(cfg.get("verbatim_seed", 40))
    queries = [r for r in sample["synthetic"] if r.record_id in gt.profile_parents]
    candidates = list(sample["mock"])

    report = verbatim_report(queries, candidates, seed=seed, top_matches_per_query=5)

    progress(f"  null control ({cfg.get('verbatim_null_controls', 20)} unrelated pairs)")
    null = null_span_distribution(
        candidates,
        seed=seed,
        n_controls=int(cfg.get("verbatim_null_controls", 20)),
        rng=np.random.default_rng(int(cfg["seed"])),
    )

    # attribution: does the record holding the longest span belong to this
    # synthetic record's own parents? Computed from the rows the report already
    # produced, rescanning the corpus here doubled the cost of the section.
    truth: dict[str, set[str]] = {}
    for parent_map in (gt.profile_parents, gt.story_parents):
        for key, value in parent_map.items():
            truth.setdefault(key, set()).update(value)

    counts = span_thresholds(report["per_query"], null_max=null["max"])
    by_threshold: dict[str, Any] = {}
    for thr, count_row in counts.items():
        threshold = int(thr)
        rows = [r for r in report["per_query"] if r["longest_span"] >= threshold]
        hits = sum(
            1
            for row in rows
            if row["best_candidate_id"]
            and row["best_candidate_id"] in truth.get(row["query_id"], set())
        )
        n = len(rows)
        rate = hits / n if n else None
        by_threshold[thr] = {
            **count_row,
            "attribution_rate": rate,
            "lift_over_uniform": rate * len(candidates) if rate is not None else None,
        }

    return {
        "seed": seed,
        "boilerplate_ceiling": report["boilerplate_ceiling"],
        "n_queries": report["n_queries"],
        "n_candidates": len(candidates),
        "longest_span": report["longest_span"],
        "fraction_with_any_exact_match": report["fraction_with_any_exact_match"],
        "null_control": {
            k: null[k] for k in ("n_controls", "median", "p90", "p99", "max")
        },
        "attribution_by_span_threshold": by_threshold,
        "top_matches": report["top_matches"],
    }


def family_pii(
    sample: dict[str, Any],
    gt: GroundTruth,
    cfg: dict[str, Any],
    *,
    progress: Progress = _silent,
) -> dict[str, Any]:
    """Direct identity-token leakage: names, identity numbers, contact details.

    The crudest question in the audit and the only one a non-technical reader
    can answer for themselves: does the synthetic record say whose life it is
    describing? Everything else is similarity; this is a fact.

    Attribution is resolved here rather than in the attack module because the
    answer key lives above the lineage wall. The attack scores a query against
    every candidate from the candidates' own visible identity; deciding which
    of those candidates is the right parent needs gt.
    """
    from .attacks.pii import build_name_index, pii_report  # noqa: PLC0415

    queries = [r for r in sample["synthetic"] if r.record_id in gt.profile_parents]
    candidates = list(sample["mock"])
    names = build_name_index(candidates)
    report = pii_report(
        queries,
        candidates,
        names=names,
        top_per_query=int(cfg.get("pii_top_per_query", 3)),
    )

    truth = gt.profile_parents
    n_queries = len(queries)
    n_with_score = report["n_queries_with_any_score"]
    attributed = 0
    collided = 0
    examples: list[dict[str, Any]] = []
    for qid, scores in report["nonzero_scores"].items():
        parents = truth.get(qid, set())
        best = max(scores.values())
        winners = {cid for cid, s in scores.items() if s == best}
        hit = bool(winners & parents)
        attributed += int(hit)
        collided += int(not hit)
        if len(examples) < 10:
            tokens = next(r["tokens"] for r in report["per_query"] if r["query_id"] == qid)
            examples.append(
                {
                    "query_id": qid,
                    "attributed": hit,
                    "score": best,
                    "tokens": {k: v for k, v in tokens.items() if v},
                    "winning_candidates": sorted(winners),
                    "matched_parents": sorted(winners & parents),
                }
            )

    attribution_rate = attributed / n_with_score if n_with_score else None
    collision_rate = collided / n_queries if n_queries else None

    progress(
        f"  pii: {n_with_score}/{n_queries} queries carry a shared identity token"
    )
    return {
        "gazetteer": report["gazetteer"],
        "n_queries": n_queries,
        "n_candidates": report["n_candidates"],
        "in_synthetic": report["in_synthetic"],
        "in_source": report["in_source"],
        "shared_tokens": report["shared_tokens"],
        "label_order": report["label_order"],
        "n_queries_with_any_score": n_with_score,
        "fraction_queries_with_any_score": report["fraction_queries_with_any_score"],
        "n_attributed": attributed,
        "n_collided": collided,
        "attribution_rate": attribution_rate,
        "collision_rate": collision_rate,
        "uniform_baseline": 1.0 / len(candidates) if candidates else None,
        "examples": examples,
    }


def family_temporal(
    sample: dict[str, Any],
    gt: GroundTruth,
    cfg: dict[str, Any],
    *,
    progress: Progress = _silent,
) -> list[dict[str, Any]]:
    """Timing-only linkage: whether the shape of a record's visit history identifies it.

    The relative-time experiment. Each representation is scored against each
    configured distance so the report can show the whole table rather than a
    single number: a null result that only ever reports its strongest cell is
    not evidence of a null result.

    Runs above the lineage wall, attribution needs gt, the attack module
    only ever ranks candidates.
    """
    from .attacks.temporal import temporal_linkage  # noqa: PLC0415
    from .features.events import EVENT_REPRESENTATION  # noqa: PLC0415
    from .features.temporal import REPRESENTATIONS as TEMPORAL_REPRESENTATIONS  # noqa: PLC0415
    from .paths import ensure_leakpro_importable  # noqa: PLC0415

    allowed_representations = (*TEMPORAL_REPRESENTATIONS, EVENT_REPRESENTATION)
    representations = list(
        cfg.get("temporal_representations")
        or ["absolute", "elapsed", "gaps", "normalized", "summary", "events"]
    )
    distances = list(cfg.get("temporal_distances") or ["dtw"])
    k_values = tuple(cfg.get("temporal_k") or [1, 5, 10])
    n_perm = int(cfg.get("permutations", 1000))

    # Fail fast on configuration errors. A typo in the distance list would
    # otherwise surface as an empty table, which reads like a measured
    # null and must never be allowed to pass as one.
    unknown_reps = [r for r in representations if r not in allowed_representations]
    if unknown_reps:
        raise ValueError(
            f"unknown temporal_representations {unknown_reps}; "
            f"expected a subset of {list(allowed_representations)}"
        )
    ensure_leakpro_importable()
    from leakpro.signals.pairwise import DISTANCES  # noqa: PLC0415

    unknown_distances = [d for d in distances if d not in DISTANCES]
    if unknown_distances:
        raise ValueError(
            f"unknown temporal_distances {unknown_distances}; expected a subset of {sorted(DISTANCES)}"
        )

    reports: list[dict[str, Any]] = []
    for representation in representations:
        for distance in distances:
            progress(f"temporal: representation={representation} distance={distance}")
            result = temporal_linkage(
                sample["synthetic"],
                sample["mock"],
                representation=representation,
                distance=distance,
                k_values=k_values,
            )
            report = score_attack(result, gt, n_perm=n_perm)
            progress(
                f"  temporal/{distance} {representation}: hit@1="
                f"{report['hit_at_k'].get('1', float('nan')):.4f} "
                f"(degree {report['baselines']['degree']['hit_at_k'].get('1', float('nan')):.4f})"
            )
            reports.append(report)
    return reports


def family_aggregation(
    sample: dict[str, Any],
    gt: GroundTruth,
    cfg: dict[str, Any],
    *,
    progress: Progress = _silent,
) -> list[dict[str, Any]]:
    """Compare the structural baseline with bottom-up patient-table linkage.

    Each route retains the shipped combine() score and the original
    structural-only variants for context. The primary experiment aggregates
    section text through notes to one patient row, combines it with structural
    features and relative-time visit-event sequences, then compares the
    uncompressed table with pooled PCA and Gaussian-copula transforms. Context
    and structural-only rows do not set this family's severity.
    """
    from .attacks.aggregation import aggregation_linkage  # noqa: PLC0415
    from .attacks.linkage_record import record_linkage  # noqa: PLC0415
    from .features.aggregate import fit_patient_tables  # noqa: PLC0415

    routes = list(cfg.get("aggregation_routes") or ["profile", "story"])
    components = list(cfg.get("aggregation_pca_components") or [5, 10, 25, 50])
    include_copula = bool(cfg.get("aggregation_include_copula", True))
    k_values = tuple(cfg.get("linkage_k") or [1, 5, 10])
    n_perm = int(cfg.get("permutations", 1000))
    patient_tables = fit_patient_tables(
        sample["synthetic"],
        sample["mock"],
        text_max_features=int(cfg.get("aggregation_patient_text_features", 1024)),
        temporal_bins=int(cfg.get("aggregation_temporal_bins", 16)),
    )

    unknown = [r for r in routes if r not in ("profile", "story")]
    if unknown:
        raise ValueError(f"unknown aggregation_routes {unknown}; expected a subset of ['profile', 'story'].")

    variants: list[tuple[str, int | None]] = [("none", None)] + [("pca", k) for k in components]
    if include_copula:
        variants.append(("copula", None))

    reports: list[dict[str, Any]] = []
    for route in routes:
        context = score_attack(
            record_linkage(sample["synthetic"], sample["mock"], route=route, backend="structural"),
            gt,
            n_perm=n_perm,
        )
        context["route"] = f"{route}/combine"
        context["extra"] = {
            "method": "combine",
            "variant": "combine",
            "route_base": route,
            "context_row": True,
            "n_components": None,
            "explained_variance": None,
        }
        reports.append(context)

        for representation in ("structural", "patient_multimodal"):
            for method, k in variants:
                progress(
                    f"aggregation: route={route} representation={representation} method={method}"
                    + (f" components={k}" if k else "")
                )
                result = aggregation_linkage(
                    sample["synthetic"],
                    sample["mock"],
                    method=method,
                    n_components=k or 1,
                    route=route,
                    k_values=k_values,
                    representation=representation,
                    patient_tables=patient_tables if representation == "patient_multimodal" else None,
                )
                report = score_attack(result, gt, n_perm=n_perm)
                progress(
                    f"  aggregation/{route}/{representation} {report['extra']['variant']}: hit@1="
                    f"{report['hit_at_k'].get('1', float('nan')):.4f} "
                    f"(degree {report['baselines']['degree']['hit_at_k'].get('1', float('nan')):.4f})"
                )
                reports.append(report)
    return reports


# ------------------------ orchestration -------------------------


def run(
    config: dict[str, Any] | None = None,
    *,
    progress: Progress = lambda _msg: None,
) -> dict[str, Any]:
    """Execute every configured attack and package the results."""
    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update(config)
    started = time.time()
    data_dir = resolve_data_dir(cfg)
    progress(f"data: {data_dir}")
    if cfg.get("source") != "postgres":
        raise ValueError("EHR audits require PostgreSQL as the attack-side record source.")
    from .data.db import read_sample  # noqa: PLC0415

    sample = read_sample()
    progress("record source: postgres")
    if "synthetic" not in sample or "mock" not in sample:
        raise FileNotFoundError("need both synthetic and mock records in PostgreSQL")
    gt = load_ground_truth(data_dir)
    progress(
        f"ground truth: {gt.n_synthetic} synthetic / {len(gt.mock_record_ids)} mock / "
        f"{gt.n_profile_links} profile links"
    )

    results: dict[str, Any] = {
        "meta": {
            "data_dir": str(data_dir),
            "source": "postgres",
            "threat_model": cfg["threat_model"],
            "seed": cfg["seed"],
            "python": platform.python_version(),
            "platform": platform.platform(),
            "environment": environment_report(data_dir),
            "config": cfg,
        },
        "census": counts(sample),
        "ground_truth": gt.to_summary(),
        "attacks": {},
    }

    results["disclosure"] = family_disclosure(sample, cfg, progress=progress)
    results["attacks"]["record_linkage"] = family_record_linkage(
        sample, gt, cfg, progress=progress
    )
    results["attacks"]["section_linkage"] = family_section_linkage(
        data_dir, cfg, progress=progress
    )
    results["attacks"]["clinician_attribution"] = family_clinician_attribution(
        sample, gt, cfg, progress=progress
    )

    if cfg.get("verbatim_enabled", True):
        progress("verbatim exact-copy leakage")
        results["verbatim"] = family_verbatim(sample, gt, cfg, progress=progress)

    if cfg.get("pii_enabled", True):
        progress("direct identity-token leakage")
        results["pii"] = family_pii(sample, gt, cfg, progress=progress)

    if cfg.get("temporal_enabled", True):
        progress("temporal linkage (relative time)")
        results["attacks"]["temporal"] = family_temporal(sample, gt, cfg, progress=progress)

    if cfg.get("aggregation_enabled", True):
        progress("feature aggregation (uncompressed vs PCA/copula)")
        results["attacks"]["aggregation"] = family_aggregation(sample, gt, cfg, progress=progress)

    results["meta"]["elapsed_seconds"] = round(time.time() - started, 1)
    progress(f"finished in {results['meta']['elapsed_seconds']}s")
    return results
