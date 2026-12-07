#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Loading the recorded v1 reference fixtures."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from torch import nn

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "v1"


@lru_cache(maxsize=1)
def manifest() -> dict[str, Any]:
    """The recording manifest: provenance plus one entry per case."""
    return json.loads((FIXTURE_DIR / "manifest.json").read_text())


def cases(kind: str) -> list[str]:
    """Names of all recorded cases of one kind (signal, labels, loss_points, trajectory)."""
    return sorted(c for c, meta in manifest()["cases"].items() if meta["kind"] == kind)


#: The stock torch.nn classes the recorded cases pickle their models with. Admitting exactly these keeps
#: the load ``weights_only=True``: they are rebuilt from tensors and plain attributes, and anything else
#: in a fixture file is rejected.
FIXTURE_MODULE_CLASSES = (
    nn.AdaptiveAvgPool2d, nn.BatchNorm2d, nn.Conv2d, nn.Flatten, nn.Linear, nn.ReLU, nn.Sequential,
)


def load(case: str) -> dict[str, Any]:
    """Load one case with ``weights_only=True``, admitting only :data:`FIXTURE_MODULE_CLASSES`."""
    with torch.serialization.safe_globals(list(FIXTURE_MODULE_CLASSES)):
        return torch.load(FIXTURE_DIR / manifest()["cases"][case]["file"], weights_only=True)
