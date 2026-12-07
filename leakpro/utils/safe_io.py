#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""The on-disk formats LeakPro reads and writes. None of them can execute code when loaded.

LeakPro never reads or writes pickle (``pickle``, joblib's ``load``/``dump``, ``torch.load`` without
``weights_only=True``): unpickling runs arbitrary code, and audits are routinely run on files that
came from somewhere else (a model zoo, a vendor, a shared directory). Every artefact goes through
this module instead:

=====================  ===============================  ===========================================
What                   Format                           Functions
=====================  ===============================  ===========================================
Population / dataset   ``.npz`` + embedded JSON header  :func:`save_population`,
                                                        :func:`save_population_from_dataset`,
                                                        :func:`load_population`,
                                                        :func:`read_population_rows` (one sample)
Model weights          ``torch.save`` state dict        :func:`save_state_dict`, :func:`load_state_dict`
                       (``.pt``), read with
                       ``weights_only=True``
Metadata and configs   JSON (pydantic where a schema    :func:`save_json`, :func:`load_json`
                       exists)
Array caches           ``.npz``                         :func:`save_arrays`, :func:`load_arrays`
=====================  ===============================  ===========================================

Population ``.npz`` layout
--------------------------
``__leakpro_population__`` is a 0-d unicode array holding a JSON header::

    {"format_version": 1,
     "arrays": {"data":       {"kind": "torch", "ragged": false, "dtype": "float32"},
                "targets":    {"kind": "numpy", "ragged": false, "dtype": "int64"},
                "param:mean": {"kind": "torch", "ragged": false, "dtype": "float32"}},
     "params": {"pad_token_id": 50256}}

``data`` and ``targets`` hold the arrays. Array-valued dataset parameters are stored as
``param:<name>`` entries; scalars, strings, lists and dicts go into ``params``. An array or tensor
inside a list or dict param is stored as ``param_item:<n>`` and referenced from ``params`` as
``{"__leakpro_array__": "param_item:<n>"}``, so it loads back as an array, not a nested list. Ragged data (an
object array or list of 1-D arrays/tensors/strings, e.g. variable-length token ids) is stored flat as
``<name>`` plus ``<name>__offsets`` (int64, length N+1) and comes back as an object-dtype NumPy array,
so ``population.data[indices]`` still works.

A plain ``.npz`` without the header is accepted too: the data array is read from the first of
``data``/``x``/``X``/``features``/``samples`` and the targets from ``targets``/``y``/``Y``/``labels``/
``label``.

Files written with older LeakPro versions (``.pkl``) are refused with a pointer to
``MIGRATING_FROM_PICKLE.md``.
"""

from __future__ import annotations

import importlib
import json
import operator
import os
import re
import struct
import types
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np
import torch
from pydantic import BaseModel

PathLike = Union[str, os.PathLike]

#: Where the instructions for converting old pickle artefacts live.
MIGRATION_DOC = "https://github.com/aidotse/LeakPro/blob/main/MIGRATING_FROM_PICKLE.md"

#: Suffixes of files LeakPro used to read with pickle and now refuses.
LEGACY_SUFFIXES = (".pkl", ".pickle", ".joblib")

POPULATION_HEADER_KEY = "__leakpro_population__"
POPULATION_FORMAT_VERSION = 1

#: Keys searched, in order, for the data / target array in a plain ``.npz`` without a LeakPro header.
DATA_KEYS = ("data", "x", "X", "features", "samples")
TARGET_KEYS = ("targets", "y", "Y", "labels", "label")

_PARAM_PREFIX = "param:"
# Arrays nested inside a list/dict param are stored as "param_item:<n>" and referenced from the JSON
# params as {"__leakpro_array__": "param_item:<n>"}.
_NESTED_PREFIX = "param_item:"
_ARRAY_REF = "__leakpro_array__"
_OFFSETS_SUFFIX = "__offsets"
# dtype kinds np.save writes without pickle: bool, ints, floats, complex, unicode, bytes, datetimes.
_PLAIN_DTYPE_KINDS = set("biufcUSMm")
# dtype kinds whose .tolist() gives JSON values: bool, ints, floats, unicode.
_JSON_DTYPE_KINDS = set("biufU")


class LegacyPickleFormatError(ValueError):
    """Raised when LeakPro is pointed at a pickle file written by an older version."""


class UnsupportedPopulationError(TypeError):
    """Raised when a population holds something the safe ``.npz`` format cannot represent."""


# ---------------------------------------------------------------------------------------------------
# Legacy pickle files
# ---------------------------------------------------------------------------------------------------
def is_legacy_pickle_path(path: PathLike) -> bool:
    """Return True if ``path`` has a pickle suffix LeakPro no longer reads."""
    return str(path).lower().endswith(LEGACY_SUFFIXES)


def legacy_pickle_error(path: PathLike, expected: Optional[str] = None) -> LegacyPickleFormatError:
    """Build the error raised when an old ``.pkl`` artefact is found."""
    what = f" Expected {expected} instead." if expected else ""
    return LegacyPickleFormatError(
        f"'{path}' is a pickle file. LeakPro no longer loads pickle files, because unpickling runs "
        f"arbitrary code.{what} See {MIGRATION_DOC} for how to convert files you created yourself."
    )


def reject_legacy_pickle(path: PathLike, expected: Optional[str] = None) -> None:
    """Raise :class:`LegacyPickleFormatError` if ``path`` names a pickle file."""
    if is_legacy_pickle_path(path):
        raise legacy_pickle_error(path, expected)


def check_legacy_sibling(expected_path: PathLike, legacy_name: str) -> None:
    """Raise a migration error if ``expected_path`` is missing but its old pickle sibling exists.

    Used by loaders that look for a fixed filename (``target_model.pt``, ``model_metadata.json``) so a
    folder written by an older LeakPro gets a clear message instead of a bare ``FileNotFoundError``.
    """
    expected_path = Path(expected_path)
    legacy_path = expected_path.parent / legacy_name
    if not expected_path.exists() and legacy_path.exists():
        raise legacy_pickle_error(legacy_path, expected=f"'{expected_path.name}'")


# ---------------------------------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------------------------------
def to_jsonable(value: Any, where: str = "value") -> Any:  # noqa: ANN401
    """Convert ``value`` to plain JSON types, or raise ``ValueError`` naming the offending entry.

    NumPy scalars become Python scalars, NumPy arrays and tensors become (nested) lists, tuples
    become lists. Dict keys must be strings. Anything else (functions, modules, arbitrary objects)
    is rejected rather than silently stringified.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (np.generic, np.ndarray)):
        if value.dtype.kind not in _JSON_DTYPE_KINDS:
            raise ValueError(f"{where}: NumPy value of dtype {value.dtype} is not JSON-representable")
        return value.tolist()  # a NumPy scalar's .tolist() is its Python scalar
    if isinstance(value, torch.Tensor):
        if value.is_complex():
            raise ValueError(f"{where}: tensor of dtype {value.dtype} is not JSON-representable")
        return value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v, f"{where}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, Mapping):
        out = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"{where}: dict key {k!r} is not a string, so it cannot be stored as JSON")
            out[k] = to_jsonable(v, f"{where}[{k!r}]")
        return out
    raise ValueError(
        f"{where}: {type(value).__module__}.{type(value).__qualname__} is not JSON-representable. "
        "Store plain numbers, strings, lists or dicts (convert arrays and tensors first)."
    )


# ---------------------------------------------------------------------------------------------------
# Free-form parameters in metadata (init_params, optimizer/loss/dataloader params, EvalOutput.extra)
# ---------------------------------------------------------------------------------------------------
#: Key marking a tagged value in JSON metadata, e.g. {"__leakpro_type__": "tensor", ...}.
PARAM_TYPE_TAG = "__leakpro_type__"
# Classes and functions stored by reference must live in torch.nn (nn.ReLU, nn.functional.relu, ...), or
# be one of the allow-listed elementwise torch functions below. Nothing else is ever imported when
# metadata is loaded.
_TORCH_OBJECT_MODULE = re.compile(r"^torch\.nn(\.[A-Za-z_][A-Za-z0-9_]*)*$")
_QUALNAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z][A-Za-z0-9_]*)*$")
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
# torch.nn.functional re-exports C builtins (F.gelu, F.softplus, ...) whose __module__ is torch._C._nn.
# They are stored under their public torch.nn.functional name.
_FUNCTIONAL_MODULE = "torch.nn.functional"
#: Top-level torch functions accepted as metadata params (activations and elementwise math only).
TORCH_FUNCTION_ALLOWLIST = frozenset({
    "abs", "celu", "cos", "erf", "exp", "expm1", "log", "log1p", "log_softmax", "neg", "relu", "selu",
    "sigmoid", "sign", "sin", "softmax", "sqrt", "square", "tanh",
})

PARAM_TYPES_HELP = (
    "Metadata params may hold numbers, strings, booleans, None, lists, dicts with string keys, NumPy "
    "scalars/arrays (stored as lists), tensors, torch.dtype, torch.device, classes and functions from "
    "torch.nn (e.g. nn.ReLU, nn.GELU, F.relu, F.gelu) and elementwise torch functions such as torch.tanh "
    "and torch.sigmoid. For anything else store a plain value (e.g. the name 'relu') and build the object "
    "in your model's __init__."
)


def _resolve_torch_object(path: str, where: str) -> Any:  # noqa: ANN401
    """Return the torch class or function named by ``'module:qualname'``, importing only torch.nn modules.

    Accepted: a class or function defined in a ``torch.nn`` module under that name; a C builtin that
    ``torch.nn.functional`` exports under that name (``torch.nn.functional:gelu``); a top-level torch
    function in :data:`TORCH_FUNCTION_ALLOWLIST` (``torch:tanh``). Anything else is refused, including
    Python functions re-exported from elsewhere (``torch.nn.functional:torch.load``).
    """
    module_name, _, qualname = path.partition(":")
    top_level = module_name == "torch"
    if top_level:
        if qualname not in TORCH_FUNCTION_ALLOWLIST:
            raise ValueError(f"{where}: '{path}' is not a torch.nn class or function or an allow-listed torch function")
    elif not _TORCH_OBJECT_MODULE.match(module_name) or not _QUALNAME.match(qualname):
        raise ValueError(f"{where}: '{path}' is not a torch.nn class or function")
    try:
        obj = importlib.import_module(module_name)
        for part in qualname.split("."):
            obj = getattr(obj, part)
    except (ImportError, AttributeError) as e:
        raise ValueError(f"{where}: cannot find '{path}' in this torch version") from e
    defined_here = getattr(obj, "__module__", None) == module_name and getattr(obj, "__qualname__", None) == qualname
    exported_builtin = (isinstance(obj, types.BuiltinFunctionType) and _NAME.match(qualname) is not None
                        and module_name in (_FUNCTIONAL_MODULE, "torch"))
    if top_level:
        if not callable(obj) or isinstance(obj, type):
            raise ValueError(f"{where}: '{path}' is not a torch function")
    elif not (defined_here or exported_builtin):
        # Other re-exported names (e.g. a module attribute pointing outside torch.nn) are refused.
        raise ValueError(f"{where}: '{path}' is not a torch.nn class or function")
    return obj


def _torch_object_path(value: Any) -> Optional[str]:  # noqa: ANN401
    """Return a ``'module:qualname'`` reference that :func:`_resolve_torch_object` maps back to ``value``, else None."""
    if not (isinstance(value, type) or callable(value)) or isinstance(value, torch.nn.Module):
        return None
    module_name = getattr(value, "__module__", None)
    qualname = getattr(value, "__qualname__", None)
    name = getattr(value, "__name__", None)
    candidates = []
    if isinstance(module_name, str) and isinstance(qualname, str):
        candidates.append(f"{module_name}:{qualname}")
    if isinstance(name, str):  # builtins re-exported by torch.nn.functional, allow-listed torch functions
        candidates += [f"{_FUNCTIONAL_MODULE}:{name}", f"torch:{name}"]
    if isinstance(value, types.BuiltinFunctionType):
        # A builtin exported under another name (F.logsigmoid is torch._C._nn.log_sigmoid): use the public
        # torch.nn.functional attribute that is this object.
        functional = importlib.import_module(_FUNCTIONAL_MODULE)
        candidates += [f"{_FUNCTIONAL_MODULE}:{attr}" for attr, obj in vars(functional).items()
                       if obj is value and not attr.startswith("_")]
    for path in candidates:
        try:
            if _resolve_torch_object(path, "") is value:
                return path
        except ValueError:
            continue
    return None


def _decode_tagged_param(value: Mapping[str, Any], where: str) -> Any:  # noqa: ANN401
    kind = value.get(PARAM_TYPE_TAG)
    try:
        if kind == "tensor":
            dtype = getattr(torch, str(value["dtype"]), None)
            if not isinstance(dtype, torch.dtype):
                raise ValueError(f"unknown dtype {value['dtype']!r}")
            return torch.tensor(value["data"], dtype=dtype).reshape([int(d) for d in value["shape"]])
        if kind == "dtype":
            dtype = getattr(torch, str(value["name"]), None)
            if not isinstance(dtype, torch.dtype):
                raise ValueError(f"unknown dtype {value['name']!r}")
            return dtype
        if kind == "device":
            return torch.device(str(value["name"]))
        if kind == "torch_object":
            return _resolve_torch_object(str(value["path"]), where)
    except (KeyError, TypeError, RuntimeError) as e:
        raise ValueError(f"{where}: malformed {kind!r} entry ({e})") from e
    raise ValueError(f"{where}: unknown {PARAM_TYPE_TAG} {kind!r}")


def normalize_param(value: Any, where: str = "params") -> Any:  # noqa: ANN401, C901, PLR0911 -- one type dispatch
    """Validate a metadata parameter value, keeping the objects :func:`encode_param` can store.

    NumPy values become plain Python values and tuples become lists (as before). Tensors (moved to
    CPU), ``torch.dtype``, ``torch.device`` and ``torch.nn`` classes/functions are kept as objects so
    that ``loss_cls(**params)`` and ``model_cls(**init_params)`` get the same arguments after a JSON
    round trip. Tagged dicts read from JSON are decoded back into those objects. Anything else raises
    ``ValueError`` naming the entry (see :data:`PARAM_TYPES_HELP`).
    """
    if value is None or isinstance(value, (bool, int, float, str, torch.dtype, torch.device)):
        return value
    if isinstance(value, torch.Tensor):
        if value.is_complex():
            raise ValueError(f"{where}: tensor of dtype {value.dtype} cannot be stored in metadata")
        return value.detach().cpu()
    if isinstance(value, (np.generic, np.ndarray)):
        return to_jsonable(value, where)
    if isinstance(value, (list, tuple)):
        return [normalize_param(v, f"{where}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, Mapping):
        if PARAM_TYPE_TAG in value:
            return _decode_tagged_param(value, where)
        out = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"{where}: dict key {k!r} is not a string, so it cannot be stored as JSON")
            out[k] = normalize_param(v, f"{where}[{k!r}]")
        return out
    if _torch_object_path(value) is not None:
        return value
    raise ValueError(
        f"{where}: {type(value).__module__}.{type(value).__qualname__} is not JSON-representable. "
        f"{PARAM_TYPES_HELP}"
    )


def encode_param(value: Any) -> Any:  # noqa: ANN401, PLR0911 -- one type dispatch
    """Turn a value accepted by :func:`normalize_param` into JSON, tagging tensors, dtypes, devices and torch.nn objects."""
    if isinstance(value, torch.Tensor):
        return {PARAM_TYPE_TAG: "tensor", "dtype": str(value.dtype).removeprefix("torch."),
                "shape": list(value.shape), "data": value.tolist()}
    if isinstance(value, torch.dtype):
        return {PARAM_TYPE_TAG: "dtype", "name": str(value).removeprefix("torch.")}
    if isinstance(value, torch.device):
        return {PARAM_TYPE_TAG: "device", "name": str(value)}
    if isinstance(value, (list, tuple)):
        return [encode_param(v) for v in value]
    if isinstance(value, Mapping):
        return {k: encode_param(v) for k, v in value.items()}
    path = _torch_object_path(value)
    if path is not None:
        return {PARAM_TYPE_TAG: "torch_object", "path": path}
    return value


def _raw_fields(value: Any) -> Any:  # noqa: ANN401
    """Return a pydantic model's stored field values as plain dicts, without running its serializers.

    Used to re-validate a model before it is written. Reading ``__dict__`` directly (rather than
    ``model_dump``) also works for objects unpickled from an older LeakPro, whose ``__dict__`` may
    hold runtime objects or lack fields added since; missing fields then take their defaults.
    """
    if isinstance(value, BaseModel):
        fields = dict(value.__dict__)
        fields.update(getattr(value, "__pydantic_extra__", None) or {})
        return {k: _raw_fields(v) for k, v in fields.items()}
    if isinstance(value, dict):
        return {k: _raw_fields(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_raw_fields(v) for v in value]
    return value


def save_json(obj: Union[BaseModel, Mapping[str, Any]], path: PathLike) -> None:
    """Write a pydantic model or a dict as JSON.

    Pydantic models are validated again (so an object mutated after construction, or one unpickled
    from an older LeakPro, is checked and cleaned the same way as a new one), written with
    ``model_dump_json`` and read back with :func:`load_json` (``schema.model_validate_json``). Dicts
    must be JSON-representable (see :func:`to_jsonable`). NaN and infinity are written as the
    ``NaN``/``Infinity`` constants that Python's and pydantic's JSON readers accept.
    """
    reject_legacy_pickle(path, expected="a .json path")
    if isinstance(obj, BaseModel):
        text = type(obj).model_validate(_raw_fields(obj)).model_dump_json(indent=2)
    else:
        text = json.dumps(to_jsonable(obj, "json"), indent=2)
    Path(path).write_text(text, encoding="utf-8")


def load_json(path: PathLike, schema: Optional[type[BaseModel]] = None) -> Any:  # noqa: ANN401
    """Read a JSON file, validating it with ``schema.model_validate_json`` when a schema is given."""
    reject_legacy_pickle(path, expected="a .json file")
    text = Path(path).read_text(encoding="utf-8")
    if schema is not None:
        return schema.model_validate_json(text)
    return json.loads(text)


# ---------------------------------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------------------------------
def save_state_dict(state_dict: Mapping[str, Any], path: PathLike) -> None:
    """Save a state dict (or any tensors-and-containers object) with ``torch.save``, tensors on CPU."""
    reject_legacy_pickle(path, expected="a .pt path")

    def _cpu(value: Any) -> Any:  # noqa: ANN401
        if isinstance(value, torch.Tensor):
            return value.detach().cpu()
        if isinstance(value, dict):  # dict and OrderedDict keep their type
            out = type(value)((k, _cpu(v)) for k, v in value.items())
            metadata = getattr(value, "_metadata", None)  # module versions of a state_dict()
            if metadata is not None:
                out._metadata = metadata
            return out
        if isinstance(value, Mapping):
            return {k: _cpu(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            items = [_cpu(v) for v in value]
            return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)  # namedtuples
        return value

    torch.save(_cpu(state_dict), path)


def load_state_dict(path: PathLike, map_location: Any = "cpu") -> Any:  # noqa: ANN401
    """Load a ``torch.save`` file with ``weights_only=True``. There is no unsafe fallback.

    ``weights_only=True`` admits tensors, primitive types and builtin containers (plus optimizer
    state, OrderedDict, etc.). A file holding a pickled ``nn.Module`` or any other class is rejected
    without running its code: re-save it as ``module.state_dict()``.
    """
    reject_legacy_pickle(path, expected="a .pt file holding a state dict")
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except OSError:
        raise  # missing, unreadable, a directory, ...: not a format problem
    except Exception as e:
        # A file that pickles a class weights_only does not allow (a whole nn.Module, a __reduce__ payload)
        # names it: "Unsupported global: GLOBAL torch.nn.modules.linear.Linear ...". Files that are not
        # torch archives at all (garbage, a renamed safetensors file) also fail as "Weights only load failed",
        # but without a global, and must not be told to re-save model.state_dict().
        if "Unsupported global" in str(e) or "GLOBAL " in str(e):
            raise ValueError(
                f"Could not load '{path}' with torch.load(weights_only=True). LeakPro only loads tensors and "
                f"state dicts; if the file holds a whole model, re-save model.state_dict(). See {MIGRATION_DOC}. "
                f"Original error: {e}"
            ) from e
        raise ValueError(
            f"Could not read '{path}' as a torch.save file (is it truncated or in another format?): {e}") from e


# ---------------------------------------------------------------------------------------------------
# Array caches
# ---------------------------------------------------------------------------------------------------
def _as_plain_array(value: Any, where: str) -> np.ndarray:  # noqa: ANN401
    arr = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    if arr.dtype.kind not in _PLAIN_DTYPE_KINDS:
        raise UnsupportedPopulationError(
            f"{where}: arrays of dtype {arr.dtype} cannot be stored without pickle")
    return arr


def save_arrays(path: PathLike, **arrays: Any) -> None:  # noqa: ANN401
    """Save named arrays (NumPy or tensors) to ``path`` as an uncompressed ``.npz``. Object arrays are refused."""
    reject_legacy_pickle(path, expected="a .npz path")
    plain = {name: _as_plain_array(value, f"array '{name}'") for name, value in arrays.items()}
    with open(path, "wb") as f:  # a file handle stops np.savez from appending ".npz" to the name
        np.savez(f, **plain)


def load_arrays(path: PathLike) -> dict[str, np.ndarray]:
    """Load every array from an ``.npz`` with ``allow_pickle=False``."""
    reject_legacy_pickle(path, expected="a .npz file")
    with np.load(path, allow_pickle=False) as npz:
        return {name: npz[name] for name in npz.files}


# ---------------------------------------------------------------------------------------------------
# Populations
# ---------------------------------------------------------------------------------------------------
@dataclass
class PopulationData:
    """A population as stored on disk: two arrays plus the dataset's constructor parameters.

    Rebuild the dataset with your handler's class: ``UserDataset(pop.data, pop.targets, **pop.params)``.
    """

    data: Any
    targets: Any
    params: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.targets)


class PopulationDataset(torch.utils.data.Dataset):
    """A ready-to-use dataset over a loaded population, for code paths without a user ``UserDataset``.

    ``data`` and ``targets`` are kept as loaded (``.data``/``.targets``); each stored param becomes an
    attribute. Items are returned as tensors.
    """

    def __init__(self, data: Any, targets: Any, **params: Any) -> None:  # noqa: ANN401
        self.data = data
        self.targets = targets
        for key, value in params.items():
            setattr(self, key, value)

    @classmethod
    def from_population(cls, population: PopulationData) -> "PopulationDataset":
        """Wrap a :class:`PopulationData`."""
        return cls(population.data, population.targets, **population.params)

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple:
        """Return ``(data[idx], targets[idx])`` as tensors."""
        return torch.as_tensor(self.data[idx]), torch.as_tensor(self.targets[idx])


def _ragged_items(value: Any) -> Optional[list]:  # noqa: ANN401
    """Return the items of ``value`` if it is ragged (object array or list of arrays/strings), else None."""
    if isinstance(value, np.ndarray) and value.dtype == object:
        return list(value.reshape(-1)) if value.ndim == 1 else None
    if isinstance(value, (list, tuple)) and value and all(
            isinstance(v, (np.ndarray, torch.Tensor, str)) for v in value):
        lengths = {np.shape(v) for v in value if not isinstance(v, str)}
        has_str = any(isinstance(v, str) for v in value)
        # Equal-shape arrays are not ragged: stack them like np.asarray would.
        if not has_str and len(lengths) == 1:
            return None
        return list(value)
    return None


def _encode_ragged(name: str, items: list, out: dict[str, np.ndarray]) -> dict:
    if all(isinstance(v, str) for v in items):
        encoded = [v.encode("utf-8") for v in items]
        out[name] = np.frombuffer(b"".join(encoded), dtype=np.uint8).copy()
        lengths = [len(b) for b in encoded]
        elements = "str"
        dtype = "str"
    elif all(isinstance(v, torch.Tensor) for v in items) or all(isinstance(v, np.ndarray) for v in items):
        elements = "torch" if isinstance(items[0], torch.Tensor) else "numpy"
        # Checked before conversion: .numpy() itself fails on bfloat16 with a less helpful error.
        if elements == "torch" and any(v.dtype == torch.bfloat16 for v in items):
            raise UnsupportedPopulationError(f"'{name}': bfloat16 tensors cannot be stored in .npz; cast to float32")
        arrays = [_as_plain_array(v, f"'{name}' element {i}") for i, v in enumerate(items)]
        if any(a.ndim != 1 for a in arrays):
            raise UnsupportedPopulationError(
                f"'{name}': ragged entries must be 1-D arrays or tensors; got shapes "
                f"{sorted({a.shape for a in arrays})[:3]}. Pad them to one shape or flatten them.")
        dtypes = {a.dtype for a in arrays}
        if len(dtypes) != 1:
            raise UnsupportedPopulationError(f"'{name}': ragged entries have mixed dtypes {sorted(map(str, dtypes))}")
        out[name] = np.concatenate(arrays) if arrays else np.empty(0)
        lengths = [len(a) for a in arrays]
        dtype = str(out[name].dtype)
    else:
        kinds = sorted({type(v).__name__ for v in items})
        raise UnsupportedPopulationError(
            f"'{name}': an object array may only hold 1-D arrays, tensors or strings (all of one kind); "
            f"found {kinds}. Convert the entries to arrays first.")
    out[name + _OFFSETS_SUFFIX] = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    return {"kind": "numpy", "ragged": True, "elements": elements, "dtype": dtype}


def _encode_array(name: str, value: Any, out: dict[str, np.ndarray]) -> dict:  # noqa: ANN401
    """Store ``value`` under ``name`` in ``out`` and return its header entry."""
    items = _ragged_items(value)
    if items is not None:
        return _encode_ragged(name, items, out)
    if isinstance(value, (list, tuple)) and value and all(isinstance(v, torch.Tensor) for v in value):
        value = torch.stack(list(value))  # equal-shape tensors: keep them a tensor
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bfloat16:
            raise UnsupportedPopulationError(f"'{name}': bfloat16 tensors cannot be stored in .npz; cast to float32")
        out[name] = _as_plain_array(value, f"'{name}'")
        return {"kind": "torch", "ragged": False, "dtype": str(out[name].dtype)}
    if isinstance(value, np.ndarray) or (isinstance(value, (list, tuple)) and not isinstance(value, str)):
        try:
            arr = np.asarray(value)
        except ValueError as e:  # inhomogeneous nested lists
            raise UnsupportedPopulationError(f"'{name}': cannot convert to an array ({e})") from e
        if arr.dtype == object:
            raise UnsupportedPopulationError(
                f"'{name}': object arrays are only supported as a 1-D array of 1-D arrays, tensors or strings")
        out[name] = _as_plain_array(arr, f"'{name}'")
        return {"kind": "numpy", "ragged": False, "dtype": str(arr.dtype)}
    raise UnsupportedPopulationError(
        f"'{name}': {type(value).__module__}.{type(value).__qualname__} cannot be stored in a population. "
        "Store a NumPy array or a tensor (for a pandas DataFrame use .to_numpy(); for a TensorDataset "
        "store its tensors).")


def _decode_array(name: str, meta: dict, npz: Any) -> Any:  # noqa: ANN401
    arr = npz[name]
    if meta.get("ragged"):
        if name + _OFFSETS_SUFFIX not in npz.files:
            raise ValueError(f"'{name}': ragged array is missing its '{name}{_OFFSETS_SUFFIX}' offsets")
        offsets = npz[name + _OFFSETS_SUFFIX]
        out = np.empty(len(offsets) - 1, dtype=object)
        elements = meta.get("elements", "numpy")
        for i in range(len(out)):
            piece = arr[offsets[i]:offsets[i + 1]]
            if elements == "str":
                out[i] = piece.tobytes().decode("utf-8")
            elif elements == "torch":
                out[i] = torch.from_numpy(piece.copy())
            else:
                out[i] = piece.copy()
        return out
    if meta.get("kind") == "torch":
        return torch.from_numpy(arr)
    return arr


def _extract_nested_arrays(value: Any, where: str, nested: dict[str, Any]) -> Any:  # noqa: ANN401
    """Return ``value`` as JSON, moving arrays/tensors inside lists and dicts into ``nested`` as references."""
    if isinstance(value, (np.ndarray, torch.Tensor)):
        name = f"{_NESTED_PREFIX}{len(nested)}"
        nested[name] = value
        return {_ARRAY_REF: name}
    if isinstance(value, (list, tuple)):
        return [_extract_nested_arrays(v, f"{where}[{i}]", nested) for i, v in enumerate(value)]
    if isinstance(value, Mapping):
        out = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"{where}: dict key {k!r} is not a string, so it cannot be stored as JSON")
            out[k] = _extract_nested_arrays(v, f"{where}[{k!r}]", nested)
        return out
    return to_jsonable(value, where)


def _restore_nested_arrays(value: Any, arrays: Mapping[str, Any], path: PathLike) -> Any:  # noqa: ANN401
    """Inverse of :func:`_extract_nested_arrays`: replace array references with the decoded arrays."""
    if isinstance(value, list):
        return [_restore_nested_arrays(v, arrays, path) for v in value]
    if isinstance(value, dict):
        if set(value) == {_ARRAY_REF}:
            name = value[_ARRAY_REF]
            if name not in arrays:
                raise ValueError(f"'{path}': params reference a missing array {name!r}")
            return arrays[name]
        return {k: _restore_nested_arrays(v, arrays, path) for k, v in value.items()}
    return value


def _split_params(params: Mapping[str, Any]) -> tuple[dict, dict, dict]:
    """Split dataset params into JSON values, top-level arrays and arrays nested in lists/dicts.

    Arrays and tensors inside a list or dict (``stats=[mean, std]``) are stored as arrays too and put
    back in place on load, so they do not come back as nested Python lists.
    """
    json_params, array_params, nested_arrays = {}, {}, {}
    for key, value in params.items():
        if not isinstance(key, str):
            raise UnsupportedPopulationError(f"param {key!r}: names must be strings")
        if isinstance(value, (np.ndarray, torch.Tensor)):
            array_params[key] = value
            continue
        try:
            json_params[key] = _extract_nested_arrays(value, f"param '{key}'", nested_arrays)
        except ValueError as e:
            raise UnsupportedPopulationError(
                f"{e}. Population params must be arrays, tensors, numbers, strings, lists or dicts. For "
                "objects such as a fitted scaler, store their arrays (e.g. scaler_mean=scaler.mean_) and "
                "rebuild the object in your dataset class."
            ) from e
    return json_params, array_params, nested_arrays


def save_population(path: PathLike, data: Any, targets: Any, **params: Any) -> None:  # noqa: ANN401
    """Save a population as a LeakPro ``.npz`` (see the module docstring for the layout).

    Args:
    ----
        path: Destination file; must not be a ``.pkl``/``.pickle``/``.joblib`` path.
        data: Samples. A NumPy array, a tensor, or a ragged object array / list of 1-D arrays, tensors
            or strings.
        targets: Labels, same options as ``data``.
        **params: Extra constructor arguments of your ``UserDataset`` (what ``return_params()`` returns).
            Arrays and tensors are stored as arrays; numbers, strings, lists and dicts as JSON.

    Raises:
    ------
        UnsupportedPopulationError: if anything cannot be stored without pickle. Nothing is ever
            pickled as a fallback.

    """
    reject_legacy_pickle(path, expected="a .npz path")
    if len(data) != len(targets):
        raise UnsupportedPopulationError(f"data has {len(data)} samples but targets has {len(targets)}")
    json_params, array_params, nested_arrays = _split_params(params)
    arrays: dict[str, np.ndarray] = {}
    header_arrays = {
        "data": _encode_array("data", data, arrays),
        "targets": _encode_array("targets", targets, arrays),
    }
    for key, value in array_params.items():
        name = _PARAM_PREFIX + key
        header_arrays[name] = _encode_array(name, value, arrays)
    for name, value in nested_arrays.items():
        header_arrays[name] = _encode_array(name, value, arrays)
    header = {"format_version": POPULATION_FORMAT_VERSION, "arrays": header_arrays, "params": json_params}
    arrays[POPULATION_HEADER_KEY] = np.array(json.dumps(header))
    with open(path, "wb") as f:  # a file handle stops np.savez from appending ".npz" to the name
        np.savez(f, **arrays)


def save_population_from_dataset(path: PathLike, dataset: Any) -> None:  # noqa: ANN401
    """Save a dataset object's ``data``, ``targets`` and ``return_params()`` (if it has one)."""
    for attr in ("data", "targets"):
        if not hasattr(dataset, attr):
            raise UnsupportedPopulationError(
                f"{type(dataset).__name__} has no '.{attr}' attribute; call save_population(path, data=..., "
                "targets=..., **params) with explicit arrays instead")
    params = dataset.return_params() if hasattr(dataset, "return_params") else {}
    save_population(path, dataset.data, dataset.targets, **params)


def _pick_plain(npz: Any, keys: tuple[str, ...]) -> Optional[str]:  # noqa: ANN401
    return next((k for k in keys if k in npz.files), None)


def _read_population_header(path: PathLike, npz: Any) -> dict:  # noqa: ANN401
    """Parse and shape-check the JSON header, raising ``ValueError`` naming the file if it is malformed."""
    try:
        header = json.loads(str(npz[POPULATION_HEADER_KEY][()]))
    except json.JSONDecodeError as e:
        raise ValueError(f"'{path}': the population header is not valid JSON ({e})") from e
    if not isinstance(header, dict):
        raise ValueError(f"'{path}': the population header must be a JSON object, got {type(header).__name__}")
    version = header.get("format_version")
    if version != POPULATION_FORMAT_VERSION:
        raise ValueError(f"'{path}': unsupported population format_version {version!r}")
    arrays = header.get("arrays")
    if not isinstance(arrays, dict) or not all(isinstance(arrays.get(k), dict) for k in ("data", "targets")):
        raise ValueError(f"'{path}': the population header must describe the 'data' and 'targets' arrays")
    if not all(isinstance(meta, dict) and name in npz.files for name, meta in arrays.items()):
        raise ValueError(f"'{path}': the population header lists arrays the file does not contain")
    if not isinstance(header.get("params", {}), dict):
        raise ValueError(f"'{path}': the population header's 'params' must be a JSON object")
    return header


def _decode_params(path: PathLike, npz: Any, header: dict) -> dict:  # noqa: ANN401
    """Decode a population's params: JSON values, ``param:`` arrays and arrays nested in lists/dicts."""
    arrays = header["arrays"]
    nested = {name: _decode_array(name, meta, npz) for name, meta in arrays.items() if name.startswith(_NESTED_PREFIX)}
    params = _restore_nested_arrays(dict(header.get("params", {})), nested, path)
    for name, meta in arrays.items():
        if name.startswith(_PARAM_PREFIX):
            params[name[len(_PARAM_PREFIX):]] = _decode_array(name, meta, npz)
    return params


def _decode_population(path: PathLike, npz: Any) -> PopulationData:  # noqa: ANN401
    """Decode an ``.npz`` that carries a LeakPro population header."""
    header = _read_population_header(path, npz)
    arrays = header["arrays"]
    data = _decode_array("data", arrays["data"], npz)
    targets = _decode_array("targets", arrays["targets"], npz)
    if data.ndim == 0 or targets.ndim == 0:
        raise ValueError(f"'{path}': data and targets must be arrays, not scalars")
    if len(data) != len(targets):
        raise ValueError(f"'{path}': data has {len(data)} rows but targets has {len(targets)}")
    return PopulationData(data=data, targets=targets, params=_decode_params(path, npz, header))


def load_population(path: PathLike) -> PopulationData:
    """Load a population written by :func:`save_population`, or a plain data/targets ``.npz``.

    Always uses ``np.load(..., allow_pickle=False)``. Old ``.pkl`` populations are refused with a
    :class:`LegacyPickleFormatError` pointing at the migration instructions.
    """
    reject_legacy_pickle(path, expected="a LeakPro population .npz")
    try:
        npz_file = np.load(path, allow_pickle=False)
    except FileNotFoundError:
        raise
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as e:
        raise ValueError(f"Could not read population '{path}' as an .npz without pickle: {e}") from e
    if not isinstance(npz_file, np.lib.npyio.NpzFile):
        raise ValueError(f"'{path}' is a single .npy array, not an .npz population with data and targets")
    with npz_file as npz:
        try:
            if POPULATION_HEADER_KEY in npz.files:
                return _decode_population(path, npz)

            data_key = _pick_plain(npz, DATA_KEYS)
            target_key = _pick_plain(npz, TARGET_KEYS)
            if data_key is None or target_key is None:
                raise ValueError(
                    f"'{path}' has no LeakPro header and no data/target arrays (looked for {DATA_KEYS} and "
                    f"{TARGET_KEYS}; file has {list(npz.files)})")
            data, targets = npz[data_key], npz[target_key]
        except ValueError as e:
            if "allow_pickle" in str(e) or "Object arrays" in str(e):
                raise ValueError(f"'{path}' contains pickled object arrays, which LeakPro does not load") from e
            raise
    if data.ndim == 0 or targets.ndim == 0:
        raise ValueError(f"'{path}': data and targets must be arrays, not scalars")
    if len(data) != len(targets):
        raise ValueError(f"'{path}': data has {len(data)} rows but targets has {len(targets)}")
    return PopulationData(data=data, targets=targets, params={})


# ---------------------------------------------------------------------------------------------------
# Single rows without loading the population
# ---------------------------------------------------------------------------------------------------
_ZIP_LOCAL_HEADER = struct.Struct("<4s22xHH")  # signature, 22 bytes we skip, name length, extra length
_ZIP_LOCAL_SIGNATURE = b"PK\x03\x04"


def _member_memmap(path: PathLike, npz: Any, name: str) -> Optional[np.ndarray]:  # noqa: ANN401
    """Memory-map the array ``name`` of an ``.npz`` without reading it; None if it is compressed.

    ``np.savez`` (and so :func:`save_population`) stores members uncompressed, so a member's ``.npy``
    bytes sit contiguously in the file: after the zip local header and the ``.npy`` header. Object
    arrays are refused exactly as ``np.load(..., allow_pickle=False)`` refuses them.
    """
    # The member's zip name, looked up the way NpzFile does: the name as it is, then with ".npy"
    # (np.savez adds the suffix; an archive written another way may not have it).
    member = name if name in npz.zip.namelist() else name + ".npy"
    info = npz.zip.getinfo(member)
    if info.compress_type != zipfile.ZIP_STORED:
        return None
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        local = f.read(_ZIP_LOCAL_HEADER.size)
        if len(local) != _ZIP_LOCAL_HEADER.size or local[:4] != _ZIP_LOCAL_SIGNATURE:
            raise ValueError(f"'{path}': corrupt zip entry for array {name!r}")
        _, name_len, extra_len = _ZIP_LOCAL_HEADER.unpack(local)
        start = info.header_offset + _ZIP_LOCAL_HEADER.size + name_len + extra_len
        f.seek(start)
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            return None  # other .npy versions: let the full loader handle them
        offset = f.tell()
    if dtype.hasobject:
        raise ValueError(f"'{path}' contains pickled object arrays, which LeakPro does not load")
    nbytes = dtype.itemsize * int(np.prod(shape, dtype=np.int64))
    if offset - start + nbytes > info.file_size:
        raise ValueError(f"'{path}': array {name!r} is truncated")
    if nbytes == 0:
        return np.empty(shape, dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape,
                     order="F" if fortran_order else "C")


def _row_of(path: PathLike, array: np.ndarray, index: int, what: str) -> Any:  # noqa: ANN401
    """Copy row ``index`` out of a (memory-mapped) array, checking the bounds."""
    if array.ndim == 0:
        raise ValueError(f"'{path}': {what} must be an array, not a scalar")
    _check_row_index(index, len(array))
    row = array[index]
    return np.array(row) if isinstance(row, np.ndarray) else row


def _check_row_index(index: int, n: int) -> None:
    if not 0 <= index < n:
        raise IndexError(f"index {index} is out of range for a population of {n} samples")


def _header_member_row(path: PathLike, npz: Any, name: str, meta: dict, index: int) -> Optional[tuple]:  # noqa: ANN401
    """``(row, length)`` of the population array ``name`` (as described by ``meta``), or None to fall back."""
    if meta.get("ragged"):
        if name + _OFFSETS_SUFFIX not in npz.files:
            raise ValueError(f"'{name}': ragged array is missing its '{name}{_OFFSETS_SUFFIX}' offsets")
        offsets = _member_memmap(path, npz, name + _OFFSETS_SUFFIX)
        flat = _member_memmap(path, npz, name)
        if offsets is None or flat is None:
            return None
        n = len(offsets) - 1
        _check_row_index(index, n)
        piece = np.array(flat[int(offsets[index]):int(offsets[index + 1])])
        elements = meta.get("elements", "numpy")
        if elements == "str":
            return piece.tobytes().decode("utf-8"), n
        return (torch.from_numpy(piece) if elements == "torch" else piece), n
    array = _member_memmap(path, npz, name)
    if array is None:
        return None
    row = _row_of(path, array, index, name)
    if meta.get("kind") == "torch":
        row = torch.from_numpy(np.asarray(row))
    return row, len(array)


def read_population_rows(path: PathLike, index: int) -> tuple[Any, Any, dict[str, Any]]:  # noqa: C901
    """Read sample ``index`` of a population: ``(data_row, target_row, params)``, without loading it all.

    Gives the same values as ``load_population(path)`` followed by ``.data[index]`` /
    ``.targets[index]``, but memory-maps the arrays (which :func:`save_population` and ``np.savez``
    store uncompressed) and copies out only the requested row, so viewing one sample of a large
    dataset reads a few kilobytes. A compressed member falls back to :func:`load_population`.
    Never unpickles: object arrays are refused like :func:`load_population` refuses them.

    Raises ``IndexError`` unless ``0 <= index < len(population)`` (negative indices are not accepted),
    and ``ValueError`` for a malformed, truncated or pickled file.
    """
    reject_legacy_pickle(path, expected="a LeakPro population .npz")
    index = operator.index(index)
    try:
        npz_file = np.load(path, allow_pickle=False)  # reads the zip directory only
    except FileNotFoundError:
        raise
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as e:
        raise ValueError(f"Could not read population '{path}' as an .npz without pickle: {e}") from e
    if not isinstance(npz_file, np.lib.npyio.NpzFile):
        raise ValueError(f"'{path}' is a single .npy array, not an .npz population with data and targets")
    with npz_file as npz:
        if POPULATION_HEADER_KEY in npz.files:
            header = _read_population_header(path, npz)
            arrays = header["arrays"]
            data = _header_member_row(path, npz, "data", arrays["data"], index)
            targets = _header_member_row(path, npz, "targets", arrays["targets"], index)
            params = _decode_params(path, npz, header) if data is not None and targets is not None else {}
        else:
            data_key, target_key = _pick_plain(npz, DATA_KEYS), _pick_plain(npz, TARGET_KEYS)
            if data_key is None or target_key is None:
                raise ValueError(
                    f"'{path}' has no LeakPro header and no data/target arrays (looked for {DATA_KEYS} and "
                    f"{TARGET_KEYS}; file has {list(npz.files)})")
            data_mm, target_mm = _member_memmap(path, npz, data_key), _member_memmap(path, npz, target_key)
            data = (_row_of(path, data_mm, index, "data"), len(data_mm)) if data_mm is not None else None
            targets = ((_row_of(path, target_mm, index, "targets"), len(target_mm))
                       if target_mm is not None else None)
            params = {}
    if data is None or targets is None:
        # A compressed member (never written by save_population): read it the normal way.
        population = load_population(path)
        _check_row_index(index, len(population.data))
        return population.data[index], population.targets[index], population.params
    if data[1] != targets[1]:
        raise ValueError(f"'{path}': data has {data[1]} rows but targets has {targets[1]}")
    return data[0], targets[0], params
