#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Tests for leakpro.utils.safe_io: every on-disk format loads without running code."""

import json
import os
import zipfile
from collections import OrderedDict
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn

from leakpro.schemas import (
    DataLoaderConfig,
    EvalOutput,
    LossConfig,
    MIAMetaDataSchema,
    OptimizerConfig,
    ShadowModelTrainingSchema,
)
from leakpro.utils.safe_io import (
    MIGRATION_DOC,
    POPULATION_HEADER_KEY,
    LegacyPickleFormatError,
    UnsupportedPopulationError,
    check_legacy_sibling,
    load_arrays,
    load_json,
    load_population,
    load_state_dict,
    save_arrays,
    save_json,
    save_population,
    save_population_from_dataset,
    save_state_dict,
)


class _Canary:
    """A pickle payload that, if unpickled, touches a marker file. Used to prove a load never ran it."""

    def __init__(self, marker: Path) -> None:
        self.marker = str(marker)

    def __reduce__(self):  # noqa: ANN204
        return (os.system, (f"touch {self.marker}",))


# ---------------------------------------------------------------------------------------------------
# Populations
# ---------------------------------------------------------------------------------------------------
def _roundtrip(tmp_path: Path, data, targets, **params):  # noqa: ANN001, ANN202
    path = tmp_path / "population.npz"
    save_population(path, data, targets, **params)
    return load_population(path)


def test_image_float_tensor_roundtrip_with_array_params(tmp_path: Path) -> None:
    data = torch.rand(6, 3, 8, 8)
    targets = torch.arange(6)
    mean, std = torch.tensor([0.4, 0.5, 0.6]), torch.tensor([0.2, 0.2, 0.2])
    pop = _roundtrip(tmp_path, data, targets, mean=mean, std=std, name="cifar")
    assert isinstance(pop.data, torch.Tensor) and torch.equal(pop.data, data)
    assert isinstance(pop.targets, torch.Tensor) and torch.equal(pop.targets, targets)
    assert torch.equal(pop.params["mean"], mean) and torch.equal(pop.params["std"], std)
    assert pop.params["name"] == "cifar"
    assert len(pop) == 6


def test_image_uint8_numpy_roundtrip(tmp_path: Path) -> None:
    data = np.random.randint(0, 255, size=(5, 32, 32, 3), dtype=np.uint8)
    targets = np.arange(5, dtype=np.int64)
    pop = _roundtrip(tmp_path, data, targets)
    assert pop.data.dtype == np.uint8 and np.array_equal(pop.data, data)
    assert np.array_equal(pop.targets, targets)
    assert pop.params == {}


def test_tabular_roundtrip_with_json_params(tmp_path: Path) -> None:
    data = np.random.rand(10, 4).astype(np.float32)
    targets = np.random.randint(0, 2, size=10)
    params = {"feature_names": ["a", "b", "c", "d"], "one_hot": {"col": [1, 2]},
              "n_cont": np.int64(3), "eps": np.float32(0.5), "shape": (2, 2)}
    pop = _roundtrip(tmp_path, data, targets, **params)
    assert np.array_equal(pop.data, data)
    assert pop.params["feature_names"] == ["a", "b", "c", "d"]
    assert pop.params["one_hot"] == {"col": [1, 2]}
    assert pop.params["n_cont"] == 3 and isinstance(pop.params["n_cont"], int)
    assert pop.params["eps"] == 0.5
    assert pop.params["shape"] == [2, 2]  # tuples come back as lists (JSON)


def test_arrays_nested_in_list_and_dict_params_come_back_as_arrays(tmp_path: Path) -> None:
    """stats=[mean, std] must not come back as nested Python lists."""
    stats = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]
    pop = _roundtrip(tmp_path, np.ones((2, 2)), np.zeros(2), stats=stats, pair=(np.arange(3), "label"),
                     scaler={"mean": np.array([0.5, 1.5]), "kind": "standard", "ragged": [np.arange(2), np.arange(3)]})
    assert isinstance(pop.params["stats"], list)
    assert all(isinstance(t, torch.Tensor) for t in pop.params["stats"])
    assert torch.equal(torch.zeros(2) - pop.params["stats"][0], -stats[0])
    assert np.array_equal(pop.params["pair"][0], np.arange(3)) and pop.params["pair"][1] == "label"
    assert np.array_equal(pop.params["scaler"]["mean"], [0.5, 1.5]) and pop.params["scaler"]["kind"] == "standard"
    assert [len(a) for a in pop.params["scaler"]["ragged"]] == [2, 3]


def test_time_series_roundtrip(tmp_path: Path) -> None:
    data = torch.randn(7, 24, 3)
    targets = torch.randn(7, 6, 3)
    scaler_mean, scaler_scale = np.random.rand(3), np.random.rand(3)
    pop = _roundtrip(tmp_path, data, targets, lookback=24, horizon=6,
                     scaler_mean=scaler_mean, scaler_scale=scaler_scale,
                     individual_indices=[(0, 4), (4, 7)])
    assert torch.equal(pop.data, data) and torch.equal(pop.targets, targets)
    assert np.array_equal(pop.params["scaler_mean"], scaler_mean)
    assert pop.params["individual_indices"] == [[0, 4], [4, 7]]
    assert pop.params["lookback"] == 24


def test_fixed_length_llm_tensor_roundtrip(tmp_path: Path) -> None:
    ids = torch.randint(0, 50000, (4, 16), dtype=torch.int64)
    pop = _roundtrip(tmp_path, ids, ids, pad_token_id=50256)
    assert pop.data.dtype == torch.int64 and torch.equal(pop.data, ids)
    assert pop.params == {"pad_token_id": 50256}


def test_ragged_llm_sequences_roundtrip_and_fancy_indexing(tmp_path: Path) -> None:
    seqs = [np.arange(n, dtype=np.int64) for n in (3, 7, 1, 5)]
    ids = np.empty(len(seqs), dtype=object)
    for i, s in enumerate(seqs):
        ids[i] = s
    pop = _roundtrip(tmp_path, ids, ids, pad_token_id=0)
    assert pop.data.dtype == object and len(pop.data) == 4
    for got, want in zip(pop.data, seqs):
        assert got.dtype == np.int64 and np.array_equal(got, want)
    picked = pop.data[np.array([3, 0])]  # MIAHandler.get_dataset uses NumPy fancy indexing
    assert np.array_equal(picked[0], seqs[3]) and np.array_equal(picked[1], seqs[0])


def test_ragged_list_of_tensors_roundtrip(tmp_path: Path) -> None:
    seqs = [torch.arange(n) for n in (2, 4, 3)]
    pop = _roundtrip(tmp_path, seqs, torch.zeros(3, dtype=torch.long))
    assert pop.data.dtype == object
    assert all(isinstance(t, torch.Tensor) and torch.equal(t, s) for t, s in zip(pop.data, seqs))


def test_equal_length_list_of_tensors_is_stacked(tmp_path: Path) -> None:
    seqs = [torch.arange(4) for _ in range(3)]
    pop = _roundtrip(tmp_path, seqs, torch.zeros(3, dtype=torch.long))
    assert isinstance(pop.data, torch.Tensor) and pop.data.shape == (3, 4)


def test_string_arrays_roundtrip(tmp_path: Path) -> None:
    fixed = np.array(["cat", "dog", "bird"])
    texts = ["short", "a much longer text with ünïcödé", ""]
    pop = _roundtrip(tmp_path, fixed, np.zeros(3))
    assert pop.data.dtype.kind == "U" and list(pop.data) == ["cat", "dog", "bird"]
    pop = _roundtrip(tmp_path, texts, np.zeros(3))
    assert list(pop.data) == texts


def test_save_population_from_dataset_uses_return_params(tmp_path: Path) -> None:
    class DS:
        def __init__(self) -> None:
            self.data = np.ones((3, 2))
            self.targets = np.array([0, 1, 0])
            self.lookback = 5

        def return_params(self) -> dict:
            return {"lookback": self.lookback}

    path = tmp_path / "p.npz"
    save_population_from_dataset(path, DS())
    pop = load_population(path)
    assert pop.params == {"lookback": 5}


@pytest.mark.parametrize(("data", "params", "match"), [
    (np.ones((2, 2)), {"scaler": object()}, "param 'scaler'"),
    (np.ones((2, 2)), {"fn": len}, "param 'fn'"),
    (torch.utils.data.TensorDataset(torch.ones(2, 2)), {}, "'data'"),
    (np.array([{"a": 1}, {"b": 2}], dtype=object), {}, "'data'"),
    (np.ones((2, 2), dtype=object), {}, "'data'"),
    (torch.ones(2, 2, dtype=torch.bfloat16), {}, "bfloat16"),
    ([torch.ones(3, dtype=torch.bfloat16), torch.ones(5, dtype=torch.bfloat16)], {}, "bfloat16.*cast to float32"),
    (np.ones((2, 2)), {"labels": [np.bytes_(b"a")]}, r"param 'labels'\[0\]"),
    (np.ones((2, 2)), {"z": {"c": np.complex128(1 + 2j)}}, r"param 'z'\['c'\]"),
])
def test_unrepresentable_population_is_rejected(tmp_path: Path, data, params, match) -> None:  # noqa: ANN001
    path = tmp_path / "p.npz"
    with pytest.raises(UnsupportedPopulationError, match=match):
        save_population(path, data, np.zeros(2), **params)
    assert not path.exists()


@pytest.mark.parametrize(("header", "match"), [
    ('{"format_version": 1}', "'data' and 'targets'"),
    ('{"format_version": 1, "arrays": {}}', "'data' and 'targets'"),
    ("[1, 2]", "must be a JSON object"),
    ("not json", "not valid JSON"),
    ('{"format_version": 1, "arrays": {"data": {}, "targets": {}, "param:x": {}}}', "does not contain"),
    ('{"format_version": 1, "arrays": {"data": {}, "targets": {}}, "params": [1]}', "'params' must be"),
    ('{"format_version": 1, "arrays": {"data": {"ragged": true}, "targets": {}}}', "offsets"),
])
def test_malformed_population_header_raises_value_error(tmp_path: Path, header: str, match: str) -> None:
    """A header with the wrong shape gets a ValueError naming the file, not a bare KeyError/AttributeError."""
    path = tmp_path / "p.npz"
    with open(path, "wb") as f:
        np.savez(f, **{POPULATION_HEADER_KEY: np.array(header), "data": np.ones((2, 2)), "targets": np.zeros(2)})
    with pytest.raises(ValueError, match=match):
        load_population(path)


def test_population_load_never_allows_pickle(tmp_path: Path) -> None:
    path = tmp_path / "p.npz"
    save_population(path, np.ones((2, 2)), np.zeros(2))
    real_load = np.load
    calls = []

    def spy(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        calls.append(kwargs.get("allow_pickle"))
        return real_load(*args, **kwargs)

    with mock.patch("leakpro.utils.safe_io.np.load", side_effect=spy):
        load_population(path)
        load_arrays(path)
    assert calls == [False, False]


def test_npz_with_object_array_payload_is_rejected_without_executing(tmp_path: Path) -> None:
    marker = tmp_path / "EXECUTED"
    payload = np.empty(1, dtype=object)
    payload[0] = _Canary(marker)
    path = tmp_path / "evil.npz"
    np.savez(path, data=payload, targets=np.zeros(1))  # np.savez pickles object arrays
    with pytest.raises(ValueError, match="pickled object arrays"):
        load_population(path)
    with pytest.raises(ValueError):  # noqa: PT011
        load_arrays(path)
    assert not marker.exists()


def test_header_object_payload_is_rejected(tmp_path: Path) -> None:
    marker = tmp_path / "EXECUTED"
    header = np.empty((), dtype=object)
    header[()] = _Canary(marker)
    path = tmp_path / "evil.npz"
    np.savez(path, **{POPULATION_HEADER_KEY: header, "data": np.ones(1), "targets": np.ones(1)})
    with pytest.raises(ValueError):  # noqa: PT011
        load_population(path)
    assert not marker.exists()


@pytest.mark.parametrize(("dkey", "tkey"), [("data", "targets"), ("x", "y"), ("X", "Y")])
def test_plain_npz_without_header(tmp_path: Path, dkey: str, tkey: str) -> None:
    path = tmp_path / "plain.npz"
    np.savez(path, **{dkey: np.ones((4, 3)), tkey: np.arange(4)})
    pop = load_population(path)
    assert pop.data.shape == (4, 3) and np.array_equal(pop.targets, np.arange(4)) and pop.params == {}


def test_plain_npz_missing_targets_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "plain.npz"
    np.savez(path, data=np.ones((4, 3)))
    with pytest.raises(ValueError, match="no data/target arrays"):
        load_population(path)


def test_corrupt_npz_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "broken.npz"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("data.npy", b"not an npy")
    with pytest.raises(ValueError):  # noqa: PT011
        load_population(path)


@pytest.mark.parametrize("name", ["population.pkl", "population.pickle", "population.joblib"])
def test_legacy_population_path_raises_migration_error(tmp_path: Path, name: str) -> None:
    marker = tmp_path / "EXECUTED"
    path = tmp_path / name
    torch.save(_Canary(marker), path)  # a pickle stream; LeakPro must refuse it by name, unread
    with pytest.raises(LegacyPickleFormatError, match="MIGRATING_FROM_PICKLE"):
        load_population(path)
    with pytest.raises(LegacyPickleFormatError):
        save_population(path, np.ones(1), np.ones(1))
    assert not marker.exists()
    assert "MIGRATING_FROM_PICKLE.md" in MIGRATION_DOC


def test_check_legacy_sibling(tmp_path: Path) -> None:
    check_legacy_sibling(tmp_path / "target_model.pt", "target_model.pkl")  # neither exists: no error
    (tmp_path / "target_model.pkl").write_bytes(b"x")
    with pytest.raises(LegacyPickleFormatError, match="target_model.pt"):
        check_legacy_sibling(tmp_path / "target_model.pt", "target_model.pkl")
    (tmp_path / "target_model.pt").write_bytes(b"x")
    check_legacy_sibling(tmp_path / "target_model.pt", "target_model.pkl")  # new file wins


# ---------------------------------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------------------------------
def test_state_dict_roundtrip_moves_to_cpu(tmp_path: Path) -> None:
    model = nn.Sequential(nn.Linear(3, 2), nn.BatchNorm1d(2))
    path = tmp_path / "target_model.pt"
    save_state_dict(model.state_dict(), path)
    loaded = load_state_dict(path)
    assert isinstance(loaded, OrderedDict)
    fresh = nn.Sequential(nn.Linear(3, 2), nn.BatchNorm1d(2))
    fresh.load_state_dict(loaded)
    for k, v in model.state_dict().items():
        assert torch.equal(v, loaded[k]) and loaded[k].device.type == "cpu"


def test_optimizer_state_loads_with_weights_only(tmp_path: Path) -> None:
    model = nn.Linear(2, 2)
    opt = torch.optim.Adam(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    opt.step()
    path = tmp_path / "opt.pt"
    save_state_dict(opt.state_dict(), path)
    torch.optim.Adam(model.parameters()).load_state_dict(load_state_dict(path))


def test_load_state_dict_rejects_pickled_module(tmp_path: Path) -> None:
    path = tmp_path / "whole_model.pt"
    torch.save(nn.Linear(2, 2), path)
    with pytest.raises(ValueError, match="weights_only=True"):
        load_state_dict(path)


def test_load_state_dict_rejects_reduce_payload_without_executing(tmp_path: Path) -> None:
    marker = tmp_path / "EXECUTED"
    path = tmp_path / "evil.pt"
    torch.save({"weight": torch.ones(1), "x": _Canary(marker)}, path)
    with pytest.raises(ValueError, match="weights_only=True"):
        load_state_dict(path)
    assert not marker.exists()


def test_load_state_dict_has_no_unsafe_fallback(tmp_path: Path) -> None:
    path = tmp_path / "evil.pt"
    torch.save(nn.Linear(2, 2), path)
    seen = []
    real = torch.load

    def spy(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        seen.append(kwargs.get("weights_only"))
        return real(*args, **kwargs)

    with mock.patch("leakpro.utils.safe_io.torch.load", side_effect=spy), pytest.raises(ValueError):
        load_state_dict(path)
    assert seen == [True]


def test_load_state_dict_refuses_pkl_name(tmp_path: Path) -> None:
    path = tmp_path / "target_model.pkl"
    torch.save({"w": torch.ones(1)}, path)
    with pytest.raises(LegacyPickleFormatError):
        load_state_dict(path)


def test_load_state_dict_reports_io_and_truncation_errors_as_such(tmp_path: Path) -> None:
    """Only a weights_only refusal gets the "re-save model.state_dict()" migration hint."""
    with pytest.raises(FileNotFoundError):
        load_state_dict(tmp_path / "missing.pt")
    (tmp_path / "a_dir.pt").mkdir()
    with pytest.raises(IsADirectoryError):  # an OSError, passed through unwrapped
        load_state_dict(tmp_path / "a_dir.pt")
    path = tmp_path / "truncated.pt"
    torch.save({"w": torch.ones(100)}, path)
    path.write_bytes(path.read_bytes()[:50])
    with pytest.raises(ValueError, match="truncated") as info:
        load_state_dict(path)
    assert "state_dict()" not in str(info.value)
    # Not a torch archive at all (garbage, a renamed safetensors file): torch says "Weights only load
    # failed" here too, but without a refused global, so no whole-model advice either.
    path = tmp_path / "garbage.pt"
    path.write_bytes(b"\x00not a torch file" * 10)
    with pytest.raises(ValueError, match="as a torch.save file") as info:
        load_state_dict(path)
    assert "state_dict()" not in str(info.value)


def test_save_state_dict_keeps_namedtuples(tmp_path: Path) -> None:
    from collections import namedtuple

    point = namedtuple("Point", ["x", "y"])
    with mock.patch("leakpro.utils.safe_io.torch.save") as fake_save:  # inspect what would be written
        save_state_dict({"meta": point(torch.ones(1), torch.zeros(2))}, tmp_path / "ckpt.pt")
    saved = fake_save.call_args.args[0]["meta"]
    assert type(saved) is point and saved.x.shape == (1,) and saved.y.shape == (2,)


# ---------------------------------------------------------------------------------------------------
# JSON metadata
# ---------------------------------------------------------------------------------------------------
def _metadata(**overrides) -> MIAMetaDataSchema:  # noqa: ANN003
    fields = {
        "train_indices": [0, 1, 2],
        "test_indices": [3, 4],
        "num_train": 3,
        "init_params": {"num_classes": np.int64(10), "dims": (3, 4)},
        "optimizer": OptimizerConfig(name="Adam", params={"lr": 1e-3, "betas": (0.9, 0.999)}),
        "criterion": LossConfig(name="CrossEntropyLoss", params={"reduction": "mean"}),
        "data_loader": DataLoaderConfig(params={"batch_size": 8, "shuffle": True}),
        "epochs": 2,
        "train_result": EvalOutput(accuracy=0.9, loss=0.1, extra={"loss_history": np.array([0.3, 0.1])}),
        "test_result": EvalOutput(accuracy=0.8, loss=0.2),
        "dataset": "cifar10",
    }
    fields.update(overrides)
    return MIAMetaDataSchema(**fields)


def test_mia_metadata_json_roundtrip(tmp_path: Path) -> None:
    meta = _metadata()
    path = tmp_path / "model_metadata.json"
    save_json(meta, path)
    loaded = load_json(path, MIAMetaDataSchema)
    assert loaded == meta
    assert loaded.init_params == {"num_classes": 10, "dims": [3, 4]}
    assert loaded.optimizer.params["betas"] == [0.9, 0.999]
    assert loaded.train_result.extra == {"loss_history": [0.3, 0.1]}


def test_metadata_rejects_non_json_values() -> None:
    with pytest.raises(ValueError, match="not JSON-representable"):
        _metadata(init_params={"activation": nn.ReLU()})  # a module instance, not a class
    with pytest.raises(ValueError, match="not JSON-representable"):
        _metadata(init_params={"x": object()})
    with pytest.raises(ValueError, match="cannot be stored in metadata"):
        _metadata(init_params={"x": torch.tensor([1j])})


def test_metadata_roundtrips_tensors_dtypes_devices_and_torch_nn_objects(tmp_path: Path) -> None:
    weight = torch.tensor([1.0, 5.0])
    meta = _metadata(
        criterion=LossConfig(name="CrossEntropyLoss", params={"weight": weight, "reduction": "mean"}),
        init_params={"act": nn.ReLU, "fn": nn.functional.relu, "dtype": torch.float64, "device": torch.device("cpu"),
                     "empty": torch.zeros(0, 3), "half": torch.ones(2, dtype=torch.bfloat16)})
    path = tmp_path / "model_metadata.json"
    save_json(meta, path)
    loaded = load_json(path, MIAMetaDataSchema)

    assert torch.equal(loaded.criterion.params["weight"], weight)
    # The reloaded params rebuild a working loss (a list here would fail at the first forward pass).
    nn.CrossEntropyLoss(**loaded.criterion.params)(torch.randn(3, 2), torch.tensor([0, 1, 1]))
    params = loaded.init_params
    assert params["act"] is nn.ReLU and params["fn"] is nn.functional.relu
    assert params["dtype"] is torch.float64 and params["device"] == torch.device("cpu")
    assert params["empty"].shape == (0, 3) and params["half"].dtype == torch.bfloat16


def test_metadata_roundtrips_builtin_activations(tmp_path: Path) -> None:
    """F.gelu/F.softplus are C builtins (module torch._C._nn); torch.tanh/sigmoid live in torch.

    F.logsigmoid is exported under a different name than its own __name__ (log_sigmoid).
    """
    import torch.nn.functional as F  # noqa: N812

    fns = {"gelu": F.gelu, "softplus": F.softplus, "tanh": torch.tanh, "sigmoid": torch.sigmoid, "silu": F.silu,
           "logsigmoid": F.logsigmoid}
    path = tmp_path / "model_metadata.json"
    save_json(_metadata(init_params=fns), path)
    loaded = load_json(path, MIAMetaDataSchema).init_params
    assert all(loaded[name] is fn for name, fn in fns.items())


@pytest.mark.parametrize("path", [
    "os:system",                             # outside torch.nn: never imported
    "torch.serialization:load",
    "torch.nn.functional:torch.load",        # reached through a re-export
    "torch.nn.functional:__builtins__",
    "torch:load",                            # top-level torch: allow-listed functions only
    "torch:from_file",
    "torch._C._nn:gelu",                     # private module
])
def test_metadata_refuses_forged_object_references(path: str) -> None:
    text = _metadata().model_dump_json().replace(
        '"num_classes":10', '"num_classes":' + json.dumps({"__leakpro_type__": "torch_object", "path": path}))
    assert path in text
    with pytest.raises(ValueError, match="not a torch.nn class or function|cannot find"):
        MIAMetaDataSchema.model_validate_json(text)


def test_metadata_rejects_non_allowlisted_torch_functions() -> None:
    for fn in (torch.load, torch.save, torch.manual_seed):
        with pytest.raises(ValueError, match="not JSON-representable"):
            _metadata(init_params={"f": fn})


def test_metadata_nan_and_inf_survive_a_roundtrip(tmp_path: Path) -> None:
    """A diverged run's loss must be readable again, not written as null and rejected on load."""
    meta = _metadata(train_result=EvalOutput(accuracy=0.1, loss=float("-inf")),
                     test_result=EvalOutput(accuracy=0.1, loss=float("nan"), extra={"hist": [float("inf")]}))
    path = tmp_path / "model_metadata.json"
    save_json(meta, path)
    loaded = load_json(path, MIAMetaDataSchema)
    assert np.isnan(loaded.test_result.loss) and loaded.train_result.loss == -np.inf
    assert loaded.test_result.extra["hist"] == [np.inf]

    shadow = ShadowModelTrainingSchema(
        init_params={}, train_indices=[1], num_train=1, optimizer="sgd", criterion="crossentropyloss", epochs=1,
        train_result=EvalOutput(accuracy=0.0, loss=float("nan")), test_result=EvalOutput(accuracy=0.0, loss=np.inf),
        model_class="Net", target_model_hash="abc")
    save_json(shadow, tmp_path / "metadata_0.json")
    assert load_json(tmp_path / "metadata_0.json", ShadowModelTrainingSchema).test_result.loss == np.inf


def _unpickled_like(meta: MIAMetaDataSchema, dataloader_params: dict) -> MIAMetaDataSchema:
    """Mimic an object unpickled from an older LeakPro: fields set without validation, no collate_fn field."""
    loader = DataLoaderConfig.model_construct(params=dataloader_params)
    loader.__dict__.pop("collate_fn", None)
    object.__setattr__(meta, "__dict__", {**meta.__dict__, "data_loader": loader})
    return meta


def _custom_collate(batch: list) -> list:
    return batch


def test_save_mia_metadata_converts_old_unpickled_metadata(tmp_path: Path) -> None:
    """The MIGRATING_FROM_PICKLE.md recipe: joblib.load(...) then LeakPro.save_mia_metadata(old, folder)."""
    from torch.utils.data._utils.collate import default_collate

    from leakpro import LeakPro

    old = _unpickled_like(_metadata(), {"batch_size": 8, "shuffle": True, "collate_fn": default_collate,
                                        "generator": torch.Generator(), "worker_init_fn": None})
    loaded = load_json(LeakPro.save_mia_metadata(old, tmp_path / "default"), MIAMetaDataSchema)
    assert loaded.data_loader.params == {"batch_size": 8, "shuffle": True}
    assert loaded.data_loader.collate_fn is None

    old = _unpickled_like(_metadata(), {"batch_size": 8, "collate_fn": _custom_collate})
    loaded = load_json(LeakPro.save_mia_metadata(old, tmp_path / "custom"), MIAMetaDataSchema)
    assert loaded.data_loader.collate_fn == f"{__name__}:_custom_collate"
    assert "collate_fn" not in loaded.data_loader.params


def test_shadow_model_metadata_json_roundtrip(tmp_path: Path) -> None:
    meta = ShadowModelTrainingSchema(
        init_params={"n": 2}, train_indices=[1, 2], num_train=2, optimizer="sgd",
        optimizer_params={"lr": torch.tensor(0.1).item()}, criterion="crossentropyloss",
        epochs=1, train_result=EvalOutput(accuracy=1.0, loss=0.0), test_result=EvalOutput(accuracy=1.0, loss=0.0),
        model_class="Net", target_model_hash="abc")
    path = tmp_path / "metadata_0.json"
    save_json(meta, path)
    assert load_json(path, ShadowModelTrainingSchema) == meta


def test_dict_json_roundtrip_and_rejection(tmp_path: Path) -> None:
    path = tmp_path / "dpsgd_config.json"
    save_json({"target_epsilon": np.float64(3.5), "sample_rate": 0.01, "virtual_batch_size": 16}, path)
    assert load_json(path) == {"target_epsilon": 3.5, "sample_rate": 0.01, "virtual_batch_size": 16}
    with pytest.raises(ValueError, match="not JSON-representable"):
        save_json({"x": object()}, tmp_path / "bad.json")
    for bad in (np.array([b"a", b"b"]), np.array([1 + 2j]), torch.tensor([1j])):
        with pytest.raises(ValueError, match=r"json\['x'\].*not JSON-representable"):
            save_json({"x": bad}, tmp_path / "bad.json")


def test_dataloader_to_config_drops_runtime_objects() -> None:
    from leakpro.utils.conversion import dataloader_to_config
    ds = torch.utils.data.TensorDataset(torch.zeros(4, 2))
    params = dataloader_to_config(torch.utils.data.DataLoader(ds, batch_size=2, shuffle=True)).params
    assert "collate_fn" not in params and "generator" not in params
    assert params["batch_size"] == 2 and params["shuffle"] is True
    assert dataloader_to_config(torch.utils.data.DataLoader(ds, batch_size=2)).collate_fn is None
    config = dataloader_to_config(torch.utils.data.DataLoader(ds, batch_size=2, collate_fn=_custom_collate))
    assert "collate_fn" not in config.params
    assert config.collate_fn == f"{__name__}:_custom_collate"


class _CollateDataset(torch.utils.data.Dataset):
    pass


def _bare_mia_handler() -> "MIAHandler":  # noqa: F821
    from leakpro.input_handler.mia_handler import MIAHandler

    handler = MIAHandler.__new__(MIAHandler)
    handler.UserDataset = _CollateDataset
    return handler


def test_collate_fn_from_handler_wins() -> None:
    class Handler:
        collate_fn = staticmethod(_custom_collate)

    class MethodHandler:
        def collate_fn(self, batch: list) -> tuple:  # noqa: ANN101
            return self, batch

    handler = _bare_mia_handler()
    assert handler._resolve_collate_fn("elsewhere:other", (Handler, None)) is _custom_collate
    bound = handler._resolve_collate_fn(None, (MethodHandler,))
    assert bound([1]) == (handler, [1])  # bound to the MIAHandler like the other handler methods


def test_collate_fn_found_by_name_in_user_modules_only() -> None:
    class Handler:  # defined in this test module, so the module is searched
        pass

    handler = _bare_mia_handler()
    assert handler._resolve_collate_fn("train_script:_custom_collate", (Handler,)) is _custom_collate
    assert handler._resolve_collate_fn(None, (Handler,)) is None
    # A name from a module that is not the user's is not looked up there (os.system is never returned).
    with pytest.raises(ValueError, match="cannot find it"):
        handler._resolve_collate_fn("os:system", (Handler,))
    with pytest.raises(ValueError, match="cannot find it"):  # this module imports os; no walking into it
        handler._resolve_collate_fn("x:os.system", (Handler,))
    with pytest.raises(ValueError, match="cannot find it"):  # a Python function, but reached via a module
        handler._resolve_collate_fn("x:os.path.join", (Handler,))
    with pytest.raises(ValueError, match="staticmethod"):
        handler._resolve_collate_fn("train:<lambda>", (Handler,))
    with pytest.raises(ValueError, match="cannot find it"):  # classes are not used as collate functions
        handler._resolve_collate_fn("train:_CollateDataset", (Handler,))


def test_get_dataloader_uses_resolved_collate_fn() -> None:
    handler = _bare_mia_handler()
    handler.dataloader_config = DataLoaderConfig(params={"batch_size": 2, "shuffle": False})
    handler.collate_fn = _custom_collate
    handler.get_dataset = lambda *_args, **_kwargs: [torch.zeros(1), torch.zeros(3)]  # ragged
    batch = next(iter(handler.get_dataloader(np.arange(2))))
    assert [t.shape[0] for t in batch] == [1, 3]


def test_unresolvable_collate_fails_when_a_loader_is_built_not_at_startup() -> None:
    """Attacks with their own loaders (LLM) still run; rebuilding the training loader fails loudly."""
    handler = _bare_mia_handler()
    handler.target_model_metadata = _metadata(
        data_loader=DataLoaderConfig(params={"batch_size": 2}, collate_fn="train:pad_batch"))
    handler._load_dataloader_params(None)  # warns, does not raise
    assert handler.collate_fn is None
    with pytest.raises(ValueError, match="custom DataLoader collate_fn"):
        handler.get_dataloader(np.arange(2))


def test_pytorch_default_collates_are_not_recorded() -> None:
    """batch_size=None makes the DataLoader use default_convert; that is PyTorch's default, not custom."""
    from leakpro.utils.conversion import dataloader_to_config

    ds = torch.utils.data.TensorDataset(torch.zeros(4, 2))
    assert dataloader_to_config(torch.utils.data.DataLoader(ds, batch_size=None)).collate_fn is None


def test_callable_object_collate_is_recorded_as_instance_and_advice_builds_one() -> None:
    from leakpro.signals.token_evidence import CausalLMCollate
    from leakpro.utils.conversion import dataloader_to_config

    ds = torch.utils.data.TensorDataset(torch.zeros(4, 2))
    config = dataloader_to_config(torch.utils.data.DataLoader(ds, batch_size=2, collate_fn=CausalLMCollate(0)))
    assert config.collate_fn == "leakpro.signals.token_evidence:CausalLMCollate()"

    class Handler:  # this module imports CausalLMCollate, but an instance is never looked up by name
        pass

    with pytest.raises(ValueError, match=r"collate_fn = CausalLMCollate\(<the arguments") as info:
        _bare_mia_handler()._resolve_collate_fn(config.collate_fn, (Handler,))
    assert "staticmethod" not in str(info.value)

    class InstanceHandler:
        collate_fn = CausalLMCollate(pad_token_id=0)

    fn = _bare_mia_handler()._resolve_collate_fn(config.collate_fn, (InstanceHandler,))
    assert fn is InstanceHandler.collate_fn


def test_handler_collate_method_is_bound_to_leakpro_handler() -> None:
    """A `def collate_fn(self, batch)` on the handler sees LeakPro's handler as self (the LLM example's pattern)."""
    from types import SimpleNamespace

    from leakpro.signals.token_evidence import CausalLMCollate

    class Handler:
        def collate_fn(self, batch: list) -> tuple:  # noqa: ANN101
            return CausalLMCollate(pad_token_id=self.population.pad_token_id)(batch)

    handler = _bare_mia_handler()
    handler.population = SimpleNamespace(pad_token_id=9)
    fn = handler._resolve_collate_fn("leakpro.signals.token_evidence:CausalLMCollate()", (Handler,))
    ids, mask = fn([(np.array([1, 2, 3]), None), (np.array([4, 5]), None)])
    assert ids.tolist() == [[1, 2, 3], [4, 5, 9]] and mask.tolist() == [[1, 1, 1], [1, 1, 0]]


def test_user_dataset_errors_are_not_reported_as_param_mismatch(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from leakpro.input_handler.mia_handler import MIAHandler

    class Broken(torch.utils.data.Dataset):
        def __init__(self, data, targets, **kwargs) -> None:  # noqa: ANN001, ANN003, ARG002
            targets.size(2)  # a bug in the user's own code: ndarray.size is not callable

    class Strict(torch.utils.data.Dataset):
        def __init__(self, data, targets) -> None:  # noqa: ANN001, ARG002
            pass

    path = tmp_path / "pop.npz"
    save_population(path, np.ones((2, 2)), np.zeros(2), scale=2.0)
    handler = MIAHandler.__new__(MIAHandler)
    handler.configs = SimpleNamespace(target=SimpleNamespace(data_path=str(path)))
    handler.UserDataset = Broken
    with pytest.raises(TypeError, match="not callable") as info:
        handler._load_population()
    assert "do not match its constructor" not in str(info.value)
    handler.UserDataset = Strict
    with pytest.raises(TypeError, match=r"stored params \['scale'\] do not match its constructor"):
        handler._load_population()


# ---------------------------------------------------------------------------------------------------
# Array caches
# ---------------------------------------------------------------------------------------------------
def test_arrays_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "trajectory_train_data.npz"
    save_arrays(path, losses=np.random.rand(3, 4), labels=torch.tensor([0, 1, 1]))
    out = load_arrays(path)
    assert set(out) == {"losses", "labels"} and out["labels"].tolist() == [0, 1, 1]
    assert path.exists()  # np.savez must not append a second ".npz"


def test_save_arrays_rejects_object_arrays(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedPopulationError):
        save_arrays(tmp_path / "x.npz", bad=np.array([{"a": 1}], dtype=object))


# ---------------------------------------------------------------------------------------------------
# read_population_rows: one sample without loading the population (webapp sample endpoints, F-04)
# ---------------------------------------------------------------------------------------------------
def _assert_same(a: object, b: object) -> None:
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    else:
        assert type(a) is type(b) and a == b


def _rows_match_full_load(path: Path) -> None:
    from leakpro.utils.safe_io import read_population_rows

    full = load_population(path)
    for i in (0, 1, len(full) - 1):
        data, target, params = read_population_rows(path, i)
        _assert_same(full.data[i], data)
        _assert_same(full.targets[i], target)
        assert params.keys() == full.params.keys()


@pytest.mark.parametrize("make", [
    # float images as tensors, with an array param and a nested one
    lambda: (torch.rand(7, 3, 8, 8), torch.arange(7) % 3,
             {"mean": torch.tensor([0.5, 0.4, 0.3]), "stats": [np.ones(2)], "name": "imgs"}),
    # tabular numpy floats with int targets
    lambda: (np.random.rand(9, 5).astype(np.float32), np.arange(9, dtype=np.int64) % 2, {}),
    # fixed-width string arrays
    lambda: (np.array(["a", "bb", "ccc", "dddd"]), np.array(["x", "y", "x", "y"]), {}),
    # ragged token ids (torch) and ragged strings
    lambda: ([torch.arange(n) for n in (1, 4, 2, 6)], ["one", "three", "", "forty-two"], {}),
], ids=["float-images", "tabular", "strings", "ragged"])
def test_read_population_rows_matches_full_load(tmp_path: Path, make: object) -> None:
    """Rows read through the memory map equal the fully loaded population's rows."""
    from leakpro.utils import safe_io

    data, targets, params = make()  # type: ignore[operator]
    path = tmp_path / "pop.npz"
    save_population(path, data, targets, **params)
    expected = load_population(path)
    with mock.patch.object(safe_io, "load_population", side_effect=AssertionError("full load")):
        for i in range(len(expected)):
            row, target, _ = safe_io.read_population_rows(path, i)
            _assert_same(expected.data[i], row)
            _assert_same(expected.targets[i], target)
    _rows_match_full_load(path)


def test_read_population_rows_plain_npz(tmp_path: Path) -> None:
    """A plain data/targets .npz (no LeakPro header) is read row by row too."""
    path = tmp_path / "plain.npz"
    np.savez(path, x=np.random.rand(6, 4), y=np.arange(6))
    _rows_match_full_load(path)


def test_read_population_rows_members_without_npy_suffix(tmp_path: Path) -> None:
    """An .npz whose members are named without ".npy" (load_population reads it) is read row by row too."""
    import io
    import zipfile

    path = tmp_path / "raw_names.npz"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for name, array in (("data", np.random.rand(6, 4)), ("targets", np.arange(6))):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, array, allow_pickle=False)
            zf.writestr(name, buf.getvalue())
    _rows_match_full_load(path)


@pytest.mark.parametrize("index", [-1, 5, 10**12])
def test_read_population_rows_out_of_range(tmp_path: Path, index: int) -> None:
    """Indices outside 0 <= index < n raise IndexError (no negative indexing)."""
    from leakpro.utils.safe_io import read_population_rows

    path = tmp_path / "pop.npz"
    save_population(path, np.zeros((5, 2)), np.zeros(5))
    with pytest.raises(IndexError, match="out of range"):
        read_population_rows(path, index)


def test_read_population_rows_refuses_object_arrays(tmp_path: Path) -> None:
    """A pickled object member is refused, never unpickled."""
    from leakpro.utils.safe_io import read_population_rows

    path = tmp_path / "evil.npz"
    np.savez(path, data=np.array([{"a": 1}, {"b": 2}], dtype=object), targets=np.zeros(2))
    with pytest.raises(ValueError, match="pickled object arrays"):
        read_population_rows(path, 0)


def test_read_population_rows_compressed_falls_back(tmp_path: Path) -> None:
    """Compressed members cannot be memory-mapped; the full loader is used instead."""
    from leakpro.utils import safe_io

    path = tmp_path / "compressed.npz"
    np.savez_compressed(path, data=np.random.rand(4, 3), targets=np.arange(4))
    with mock.patch.object(safe_io, "load_population", wraps=safe_io.load_population) as full:
        _rows_match_full_load(path)
        assert full.called
    with pytest.raises(IndexError):
        safe_io.read_population_rows(path, 4)


def test_read_population_rows_truncated_file(tmp_path: Path) -> None:
    """A member whose header claims more data than the file holds is rejected."""
    from leakpro.utils.safe_io import read_population_rows

    path = tmp_path / "pop.npz"
    save_population(path, np.random.rand(50, 10), np.zeros(50))
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo("data.npy")
    blob = bytearray(path.read_bytes())
    # Corrupt the stored .npy header's shape so it claims more rows than are stored.
    old, new = b"'shape': (50, 10)", b"'shape': (99, 10)"
    at = blob.index(old, info.header_offset)
    blob[at:at + len(old)] = new
    path.write_bytes(bytes(blob))
    with pytest.raises(ValueError, match="truncated"):
        read_population_rows(path, 0)
