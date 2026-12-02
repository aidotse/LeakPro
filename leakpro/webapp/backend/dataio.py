"""Safe dataset formats for the webapp.

Every dataset the webapp accepts is in a format that structurally cannot execute code when loaded:

- ``.npz`` (image / time-series / arrays): a LeakPro population (see :mod:`leakpro.utils.safe_io`) or a
  plain ``data`` + ``targets`` archive, loaded with ``allow_pickle=False``.
- ``.parquet`` / ``.csv`` / ``.json`` / ``.jsonl`` (tabular): column names become ``feature_names``;
  the label column is auto-detected.
- ``.npy``: a bare data array (labels default to zeros), ``allow_pickle=False``.

Pickled datasets (``.pkl``) are refused: see ``MIGRATING_FROM_PICKLE.md``.

Uploads are converted once, at the trust boundary, into ``data_converted.npz``, a LeakPro population
written with :func:`leakpro.utils.safe_io.save_population`. Everything downstream (the training path,
the compatibility check, the audit worker, LeakPro core's ``_load_population``) reads that file with
:func:`leakpro.utils.safe_io.load_population`, so no step ever unpickles anything.
"""

from __future__ import annotations

import os
import secrets
import zipfile
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from fastapi import HTTPException

from leakpro.utils.safe_io import (
    DATA_KEYS,
    MIGRATION_DOC,
    TARGET_KEYS,
    LegacyPickleFormatError,
    is_legacy_pickle_path,
    load_json,
    load_population,
    read_population_rows,
    save_json,
    save_population,
)

from .errors import client_error
from .inspector import _guess_type
from .models import DataMeta

#: Formats that load without any code-execution risk.
SAFE_DATA_SUFFIXES = {".npz", ".npy", ".parquet", ".csv", ".json", ".jsonl"}

_LABEL_COLUMNS = ("label", "target", "y", "class")

#: Filename of the server-generated population inside a job directory.
CONVERTED_NAME = "data_converted.npz"
#: Webapp-only facts about the converted upload (column names), kept next to it. They are not
#: population params, so a user's ``UserDataset`` is rebuilt with exactly the params it saved.
CONVERTED_META_SUFFIX = ".meta.json"


def _meta_path(population_path: Path) -> Path:
    return population_path.with_name(population_path.stem + CONVERTED_META_SUFFIX)


class ArrayDataset(torch.utils.data.Dataset):
    """Array-backed dataset with the interface the rest of LeakPro expects.

    ``.data`` and ``.targets`` hold the *raw* arrays (so ``sample_data`` /
    ``sample_image`` and core's ``population.data[indices]`` see the original
    values, matching the semantics of the example ``UserDataset`` classes);
    ``__getitem__`` applies the same normalisation the training path applies:
    float32, ÷255 for raw pixel data, channel-last → channel-first.
    """

    def __init__(self, data: np.ndarray, targets: np.ndarray,
                 feature_names: Optional[list] = None, data_type: Optional[str] = None,
                 **_kwargs: Any) -> None:  # noqa: ANN401
        self.data = data
        self.targets = targets
        self.feature_names = feature_names
        # One modality decision per dataset, shared with the upload metadata.
        self.data_type = data_type or infer_data_type(data, feature_names)
        # Decided once per dataset, never per row: integer pixel data is scaled
        # to [0, 1]; float images are taken as already normalised (ImageNet-style
        # values outside [0, 1] must not be rescaled); nothing else is touched.
        self.scale_to_unit = self.data_type == "image" and np.asarray(data).dtype.kind in "iu"
        # Channel-last images (N, H, W, C) are presented channel-first.
        self.channels_last = (np.ndim(data) == 4 and data.shape[-1] in (1, 3, 4)
                              and data.shape[1] > 4)

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple:
        """Return one (input, label) pair as normalised tensors."""
        x = torch.as_tensor(np.asarray(self.data[idx]), dtype=torch.float32)
        if self.scale_to_unit:
            x = x / 255.0
        if self.channels_last:
            x = x.permute(2, 0, 1).contiguous()
        y = torch.as_tensor(self.targets[idx], dtype=torch.long)
        return x, y


def infer_data_type(data: np.ndarray, feature_names: Optional[list] = None) -> str:
    """Modality of a dataset: named columns are tabular, otherwise by item shape.

    The single place this decision is made for converted uploads; the upload
    metadata and :class:`ArrayDataset` both take it from here.
    """
    if feature_names:
        return "tabular"
    data = np.asarray(data)
    item_shape = list(data.shape[1:]) if data.ndim > 1 else [1]
    return _guess_type(item_shape)


def load_dataset(path: Path) -> ArrayDataset:
    """Load a job's dataset file (a LeakPro population ``.npz``) as an :class:`ArrayDataset`.

    Uses the same loader as LeakPro core (:func:`leakpro.utils.safe_io.load_population`), so the
    training path gets normalised tensors from one place and nothing is ever unpickled.
    """
    population = load_population(path)
    params = dict(population.params)
    meta_path = _meta_path(Path(path))
    if meta_path.exists():
        params["feature_names"] = load_json(meta_path).get("feature_names")
    return ArrayDataset(data=population.data, targets=population.targets, **params)


def read_sample(path: Path, index: int) -> tuple[Any, Any, Optional[list]]:
    """One raw sample ``(data_row, label, feature_names)`` of a job's dataset, without loading it all.

    The row is memory-mapped out of the population (:func:`leakpro.utils.safe_io.read_population_rows`),
    so the sample endpoints stay cheap however large the dataset is. Raises ``IndexError`` unless
    ``0 <= index < n_samples``. ``feature_names`` comes from the same places as in :func:`load_dataset`.
    """
    data, target, params = read_population_rows(path, index)
    feature_names = params.get("feature_names")
    meta_path = _meta_path(Path(path))
    if meta_path.exists():
        feature_names = load_json(meta_path).get("feature_names")
    return data, target, feature_names


def _from_npz(path: Path) -> tuple[Any, Any, dict]:
    """Read an uploaded ``.npz`` (LeakPro population or plain data/targets) without pickle."""
    try:
        population = load_population(path)
    except (ValueError, zipfile.BadZipFile, OSError, EOFError) as e:
        # ValueError: pickled/object arrays, missing or mismatched arrays, scalars.
        # BadZipFile/OSError/EOFError: a truncated or otherwise corrupt upload, not necessarily
        # malicious; either way this boundary must reject with 400, never raise raw.
        raise HTTPException(
            status_code=400,
            detail=(f"Could not read the .npz file: it must hold a data array ({', '.join(DATA_KEYS)}) and a "
                    f"target array ({', '.join(TARGET_KEYS)}) of the same length, without pickled objects."),
        ) from e
    if any(not isinstance(a, (np.ndarray, torch.Tensor)) or a.dtype == object
           for a in (population.data, population.targets)):
        raise HTTPException(status_code=400, detail="Ragged (variable-length) datasets are not supported by the webapp.")
    return population.data, population.targets, population.params


def _from_npy(path: Path) -> tuple[np.ndarray, np.ndarray, None]:
    try:
        data = np.load(path, allow_pickle=False)
    except (ValueError, OSError, EOFError) as e:
        raise HTTPException(
            status_code=400,
            detail="Could not read the .npy file (corrupt, empty, or contains pickled "
                   "objects); or use .npz with data + targets entries.",
        ) from e
    if data.ndim == 0:
        # np.load succeeds on a scalar array, but len() below would TypeError.
        raise HTTPException(status_code=400,
                            detail="Expected an array, got a scalar .npy file.")
    return data, np.zeros(len(data), dtype=np.int64), None


def _from_table(path: Path) -> tuple[np.ndarray, np.ndarray, list]:
    import pandas as pd
    suffix = path.suffix.lower()
    try:
        if suffix == ".parquet":
            df = pd.read_parquet(path)
        elif suffix == ".csv":
            df = pd.read_csv(path)
        else:
            df = pd.read_json(path, lines=(suffix == ".jsonl"))
    except Exception as e:  # noqa: BLE001 - pandas/pyarrow raise many types here
        raise HTTPException(status_code=400,
                            detail=client_error(e, f"Could not parse {suffix} file", path.parent)) from e

    if df.shape[1] == 0:
        raise HTTPException(status_code=400, detail="File has no columns.")
    label_col = next((c for c in _LABEL_COLUMNS if c in df.columns), None)
    if label_col is None:
        label_col = df.columns[-1]
    features = df.drop(columns=[label_col])
    try:
        data = features.to_numpy(dtype=np.float32)
        targets = df[label_col].to_numpy()
    except (TypeError, ValueError) as e:
        raise HTTPException(
            status_code=400,
            detail=client_error(e, "Non-numeric feature columns; encode them first", path.parent),
        ) from e
    return data, targets, list(features.columns)


def convert_upload(src: Path, out_dir: Path) -> Optional[tuple[Path, DataMeta]]:
    """Convert a safe-format dataset into the job's server-generated population ``.npz``.

    Returns ``(path, meta)`` for a recognised safe format and ``None`` for anything else. Pickle files
    and malformed safe-format files raise ``HTTPException(400)``.
    """
    if is_legacy_pickle_path(src):
        raise HTTPException(
            status_code=400,
            detail=("Pickled datasets (.pkl) are not accepted: loading them runs code. Upload .npz, .npy, CSV, "
                    f"JSON, JSONL or Parquet instead; see {MIGRATION_DOC} to convert a file you created."),
        )
    suffix = src.suffix.lower()
    if suffix not in SAFE_DATA_SUFFIXES:
        return None

    # params: the uploaded population's own UserDataset params (a LeakPro .npz), passed through unchanged.
    params: dict = {}
    if suffix == ".npz":
        data, targets, params = _from_npz(src)
        feature_names = params.get("feature_names")
    elif suffix == ".npy":
        data, targets, feature_names = _from_npy(src)
    else:
        data, targets, feature_names = _from_table(src)

    dataset = ArrayDataset(data=data, targets=targets, feature_names=feature_names)
    dest = out_dir / CONVERTED_NAME
    # Written under temporary names and renamed into place, so a reader (the sample endpoints, a
    # training starting) sees the old file or the new one, never one being rewritten.
    token = secrets.token_hex(4)
    tmp_population = out_dir / f".{dest.stem}.{token}.tmp.npz"
    tmp_meta = out_dir / f".{dest.stem}.{token}.tmp.meta.json"
    try:
        save_population(tmp_population, data, targets, **params)
        save_json({"feature_names": feature_names}, tmp_meta)
        os.replace(tmp_population, dest)
        os.replace(tmp_meta, _meta_path(dest))
    except (TypeError, ValueError, LegacyPickleFormatError) as e:
        raise HTTPException(status_code=400,
                            detail=client_error(e, "Could not store the dataset", out_dir)) from e
    finally:
        tmp_population.unlink(missing_ok=True)
        tmp_meta.unlink(missing_ok=True)

    item_shape = list(data.shape[1:]) if data.ndim > 1 else [1]
    meta = DataMeta(
        data_type=dataset.data_type,
        shape=item_shape,
        n_samples=int(data.shape[0]),
        n_classes=int(len(np.unique(np.asarray(targets)))),
        dtype=str(np.asarray(data).dtype),  # "float32" whether data was loaded as an array or a tensor
    )
    return dest, meta
