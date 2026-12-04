"""Runtime environment report.

An audit's conclusions depend on which interpreter ran it. /usr/local/bin/python3
and the framework interpreter are different Pythons with different packages and
the embedding tier degrades silently when its library is absent, which is
how an invalid "embeddings fail at chance" result got published once already.

Everything here is recorded into results.json and printed by
leakpro-ehr env, so a skipped tier is visible rather than assumed.
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any

REQUIRED_PACKAGES = (
    "numpy",
    "scipy",
    "pandas",
    "sklearn",
    "pyarrow",
)

OPTIONAL_PACKAGES = (
    "sentence_transformers",
    "torch",
)


def _version_of(name: str) -> str | None:
    try:
        module = __import__(name)
        return getattr(module, "__version__", "unknown")
    except Exception:
        return None


def interpreter_report() -> dict[str, Any]:
    """Details of the running Python interpreter."""
    executable = sys.executable or ""
    return {
        "executable": executable,
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "prefix": sys.prefix,
        # a second install shadowing the first is the usual way packages go missing
        "is_framework_build": "Python.framework" in executable.replace("\\", "/"),
    }


def package_report() -> dict[str, Any]:
    """Installed versions of required and optional packages."""
    required = {name: _version_of(name) for name in REQUIRED_PACKAGES}
    optional = {name: _version_of(name) for name in OPTIONAL_PACKAGES}
    missing = sorted(k for k, v in required.items() if v is None)
    return {
        "required": required,
        "optional": optional,
        "missing_required": missing,
        "complete": not missing,
    }


def embedding_report() -> dict[str, Any]:
    """Availability of an embedding model, with provenance or a failure reason."""
    from .features.embeddings import first_available, provenance  # noqa: PLC0415

    model, why = first_available()
    if model is None:
        return {"available": False, "reason": why, "model": None}
    info = provenance(model)
    info["available"] = True
    return info


def leakpro_report(data_dir: Path | str | None = None) -> dict[str, Any]:
    """Whether LeakPro's evaluators can be reached at all."""
    try:
        from .paths import ensure_leakpro_importable  # noqa: PLC0415

        ensure_leakpro_importable()
        import leakpro  # noqa: F401, PLC0415

        found = True
        error = None
    except Exception as exc:
        found = False
        error = str(exc)
    out: dict[str, Any] = {"importable": found, "error": error}
    if data_dir is not None:
        root = Path(data_dir)
        out["mia_weights_present"] = any(root.rglob("model_metadata.pkl"))
    return out


def environment_report(data_dir: Path | str | None = None) -> dict[str, Any]:
    """Consolidated environment report: interpreter, packages, and availability checks."""
    interpreter = interpreter_report()
    packages = package_report()
    embeddings = embedding_report()
    leakpro = leakpro_report(data_dir)
    return {
        "interpreter": interpreter,
        "packages": packages,
        "embeddings": embeddings,
        "leakpro": leakpro,
        "ok": bool(packages["complete"]),
        "warnings": _warnings(interpreter, packages, embeddings, leakpro),
    }


def _warnings(
    interpreter: dict[str, Any], # noqa: ARG001
    packages: dict[str, Any],
    embeddings: dict[str, Any],
    leakpro: dict[str, Any],
) -> list[str]:
    out: list[str] = []
    if packages["missing_required"]:
        out.append(
            f"missing required packages: {', '.join(packages['missing_required'])}"
        )
    if not embeddings.get("available"):
        out.append(
            f"embedding tier unavailable: {embeddings.get('reason', 'unknown')}"
        )
    elif (embeddings.get("truncation_rate") or 0) > 0:
        out.append("embedding model clips some inputs; see n_truncated")
    if not leakpro.get("importable"):
        out.append(f"LeakPro not importable: {leakpro.get('error')}")
    if sys.version_info[:2] < (3, 10):
        out.append(f"Python {platform.python_version()} is older than 3.10")
    return out


def format_report(report: dict[str, Any]) -> str:
    """Human-readable block for the CLI."""
    lines: list[str] = []
    interp = report["interpreter"]
    lines.append(f"interpreter : {interp['executable']}")
    lines.append(f"python      : {interp['python']} ({interp['implementation']})")
    lines.append("")
    lines.append("required packages")
    for name, version in report["packages"]["required"].items():
        lines.append(f"  {name:<22} {version or 'MISSING'}")
    lines.append("")
    lines.append("optional packages")
    for name, version in report["packages"]["optional"].items():
        lines.append(f"  {name:<22} {version or 'not installed'}")
    lines.append("")
    emb = report["embeddings"]
    if emb.get("available"):
        lines.append(
            f"embedding   : {emb.get('model')} "
            f"(dim={emb.get('embedding_dim')}, max_seq={emb.get('max_seq_length')})"
        )
    else:
        lines.append(f"embedding   : UNAVAILABLE ({emb.get('reason')})")
    lines.append(
        f"leakpro     : {'ok' if report['leakpro'].get('importable') else 'NOT IMPORTABLE'}"
    )
    lines.append("")
    if report["warnings"]:
        lines.append("warnings")
        for warning in report["warnings"]:
            lines.append(f"  ! {warning}")
    else:
        lines.append("no warnings")
    return "\n".join(lines)
