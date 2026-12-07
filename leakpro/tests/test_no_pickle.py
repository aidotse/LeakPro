#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Guard: no LeakPro code (library, webapp, tests, examples) reads or writes pickle files.

Unpickling runs arbitrary code, and LeakPro routinely loads files that came from somewhere else. Every
format goes through :mod:`leakpro.utils.safe_io` instead (``.npz`` populations, JSON metadata,
``torch.load(weights_only=True)`` state dicts). This test parses every ``.py`` file and every notebook
code cell under ``leakpro/`` and ``examples/`` and fails on:

- ``import pickle`` / ``cPickle`` / ``_pickle`` / ``dill`` / ``cloudpickle`` (and ``from ... import``);
- ``joblib.load`` / ``joblib.dump`` and ``from joblib import load | dump`` (``Parallel``/``delayed`` are fine);
- a call to ``torch.load`` (any alias of torch, or ``load`` imported from torch) without ``weights_only=True``;
- ``weights_only=False`` anywhere;
- ``allow_pickle=True`` anywhere.

It also fails if git tracks any ``.pkl`` / ``.pickle`` / ``.joblib`` file.
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCANNED_DIRS = ("leakpro", "examples")
PICKLE_MODULES = {"pickle", "cPickle", "_pickle", "dill", "cloudpickle"}
PICKLE_SUFFIXES = (".pkl", ".pickle", ".joblib")


def _is_const(node: ast.AST, value: object) -> bool:
    return isinstance(node, ast.Constant) and node.value is value


class _PickleVisitor(ast.NodeVisitor):
    """Collect violations in one module."""

    def __init__(self) -> None:
        self.violations: list[tuple[int, str]] = []
        self.torch_names = {"torch", "th"}  # names bound to the torch module
        self.joblib_names = {"joblib"}
        self.torch_load_names: set[str] = set()  # names bound to torch.load itself

    def _flag(self, node: ast.AST, message: str) -> None:
        self.violations.append((getattr(node, "lineno", 0), message))

    def visit_Import(self, node: ast.Import) -> None:  # noqa: N802
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root in PICKLE_MODULES:
                self._flag(node, f"import {alias.name}")
            if alias.name == "torch":
                self.torch_names.add(alias.asname or "torch")
            if alias.name == "joblib":
                self.joblib_names.add(alias.asname or "joblib")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # noqa: N802
        module = node.module or ""
        if module.split(".")[0] in PICKLE_MODULES:
            self._flag(node, f"from {module} import ...")
        for alias in node.names:
            if module == "joblib" and alias.name in {"load", "dump"}:
                self._flag(node, f"from joblib import {alias.name}")
            if module == "torch" and alias.name == "load":
                self.torch_load_names.add(alias.asname or "load")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        func = node.func
        is_torch_load = False
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            if func.value.id in self.joblib_names and func.attr in {"load", "dump"}:
                self._flag(node, f"joblib.{func.attr}")
            if func.value.id in self.torch_names and func.attr == "load":
                is_torch_load = True
        elif isinstance(func, ast.Name) and func.id in self.torch_load_names:
            is_torch_load = True
        if is_torch_load and not any(kw.arg == "weights_only" and _is_const(kw.value, True) for kw in node.keywords):
            self._flag(node, "torch.load without weights_only=True")
        for kw in node.keywords:
            if kw.arg == "weights_only" and _is_const(kw.value, False):
                self._flag(node, "weights_only=False")
            if kw.arg == "allow_pickle" and _is_const(kw.value, True):
                self._flag(node, "allow_pickle=True")
        self.generic_visit(node)


_MAGIC_LINE = re.compile(r"^\s*[%!?]")


def _notebook_sources(path: Path) -> list[tuple[str, str]]:
    """(label, source) for every code cell; IPython magics/shell lines are blanked."""
    text = path.read_text(encoding="utf-8")
    if not text.strip():  # an empty placeholder notebook has no cells
        return []
    nb = json.loads(text)
    out = []
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        source = "".join(source) if isinstance(source, list) else source
        lines = ["" if _MAGIC_LINE.match(line) else line for line in source.splitlines()]
        out.append((f"cell {i}", "\n".join(lines)))
    return out


def _check_source(source: str) -> list[tuple[int, str]]:
    visitor = _PickleVisitor()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        # Not parseable (e.g. leftover notebook syntax): fall back to a textual check.
        bad = re.findall(r"import\s+(?:c?pickle|dill|cloudpickle)\b|joblib\.(?:load|dump)\b"
                         r"|weights_only\s*=\s*False|allow_pickle\s*=\s*True", source)
        return [(0, f"(unparsed) {b}") for b in bad]
    visitor.visit(tree)
    return visitor.violations


def _scanned_files() -> list[Path]:
    files: list[Path] = []
    for directory in SCANNED_DIRS:
        root = REPO_ROOT / directory
        files += [p for p in root.rglob("*.py") if "node_modules" not in p.parts]
        files += [p for p in root.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts]
    return sorted(files)


def test_scanner_catches_every_pattern() -> None:
    """The visitor itself must flag each forbidden pattern (guards against a silently broken guard)."""
    src = "\n".join([
        "import pickle",
        "import dill as d",
        "from cloudpickle import dumps",
        "import joblib as jl",
        "jl.load('x')",
        "from joblib import dump",
        "import torch as T",
        "T.load('x')",
        "T.load('x', weights_only=False)",
        "from torch import load as tl",
        "tl('x')",
        "import numpy as np",
        "np.load('x', allow_pickle=True)",
    ])
    messages = [m for _, m in _check_source(src)]
    for expected in ["import pickle", "import dill", "from cloudpickle import ...", "joblib.load",
                     "from joblib import dump", "torch.load without weights_only=True", "weights_only=False",
                     "allow_pickle=True"]:
        assert expected in messages, (expected, messages)
    assert messages.count("torch.load without weights_only=True") == 3
    ok = "import torch\nfrom joblib import Parallel, delayed\ntorch.load('x', map_location='cpu', weights_only=True)\n"
    assert _check_source(ok) == []


def test_no_pickle_in_code() -> None:
    """No .py file or notebook code cell under leakpro/ or examples/ uses pickle-based loading."""
    violations = []
    for path in _scanned_files():
        rel = path.relative_to(REPO_ROOT)
        if path.suffix == ".ipynb":
            for label, source in _notebook_sources(path):
                violations += [f"{rel} {label}:{line}: {msg}" for line, msg in _check_source(source)]
        else:
            source = path.read_text(encoding="utf-8")
            violations += [f"{rel}:{line}: {msg}" for line, msg in _check_source(source)]
    assert not violations, "Pickle-based I/O found (use leakpro.utils.safe_io):\n" + "\n".join(violations)


@pytest.mark.skipif(shutil.which("git") is None or not (REPO_ROOT / ".git").exists(), reason="needs a git checkout")
def test_no_tracked_pickle_files() -> None:
    """Git tracks no pickle files."""
    tracked = subprocess.run(  # noqa: S603
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True,  # noqa: S607
    ).stdout.splitlines()
    pickles = [f for f in tracked if f.lower().endswith(PICKLE_SUFFIXES)]
    assert not pickles, f"Tracked pickle files: {pickles}"
