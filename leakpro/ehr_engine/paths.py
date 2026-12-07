"""Locate the simulation data and keep LeakPro's own package importable.

Inside the LeakPro host this module is transitional: leakpro is importable
by construction, so the bridge functions are no-ops kept only for call-site
compatibility until the engine dissolve. The simulation data stays where the
project put it, outside both packages.
"""

from __future__ import annotations

import os
from pathlib import Path

# leakpro/ehr_engine/paths.py -> parents[3] == ehr_project (holds simulation_*)
_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def leakpro_root() -> Path:
    """Root of the LeakPro checkout that hosts this engine."""
    return Path(__file__).resolve().parents[2]


def ensure_leakpro_importable() -> bool:
    """No-op under the LeakPro host (always importable). Returns True."""
    return True


def default_data_dir() -> Path:
    """Resolve the external simulation sample, preferring an explicit environment path."""
    configured = os.environ.get("LEAKPRO_EHR_DATA_DIR")
    if configured:
        candidate = Path(configured).expanduser().resolve()
        if not candidate.is_dir():
            raise FileNotFoundError(
                f"LEAKPRO_EHR_DATA_DIR is not a directory: {candidate}"
            )
        return candidate
    matches = sorted(_PROJECT_ROOT.glob("simulation_*"))
    for candidate in matches:
        if (candidate / "synthetic_records").is_dir():
            return candidate
    raise FileNotFoundError(
        f"No simulation_* directory with synthetic_records/ under {_PROJECT_ROOT}"
    )
