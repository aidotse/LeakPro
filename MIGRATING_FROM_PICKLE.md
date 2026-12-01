# Migrating from pickle files

LeakPro no longer reads or writes pickle files (`.pkl`, `.pickle`, `.joblib`). If you point it at one,
it stops with an error that links here. This page explains how to convert artefacts you created with an
older version.

## Why

Loading a pickle file runs code that is stored inside the file. LeakPro is often used on files that came
from somewhere else (a model zoo, a vendor, a shared directory), so a pickled dataset, model or metadata
file could run anything on the machine doing the audit. Every LeakPro format now holds only arrays,
tensors and JSON:

| Artefact | Old | New | Write it with |
|---|---|---|---|
| Population / dataset | `*.pkl` | `*.npz` | `leakpro.utils.safe_io.save_population` |
| Target weights | `target_model.pkl` | `target_model.pt` (a `state_dict`) | `LeakPro.save_target_model` |
| Target metadata | `model_metadata.pkl` | `model_metadata.json` | `LeakPro.save_mia_metadata` |
| DP-SGD config | `dpsgd_dic.pkl` | `dpsgd_config.json` | `leakpro.utils.safe_io.save_json` |
| Caches in `output_dir` | `*.pkl` | `*.pt`, `*.json`, `*.npz` | written by LeakPro |

Weights are read with `torch.load(..., weights_only=True)`, which needs torch 2.6 or newer.

## Before you start

The conversion below loads your old file with `pickle` or `joblib` one last time. **Only do this for files
you created yourself** (or otherwise fully trust). Run it in your own script, in the environment and with
the code that originally wrote the file, so that its classes can be imported. LeakPro itself does not ship
a converter.

```python
import joblib  # or: import pickle; with open(path, "rb") as f: obj = pickle.load(f)

old = joblib.load("data/cifar10.pkl")  # ONLY for a file you created yourself
```

## 1. Populations (`target.data_path`)

A population is two arrays plus the extra constructor parameters of your handler's `UserDataset`.
LeakPro rebuilds it as `UserDataset(data, targets, **params)`, exactly as `get_dataset` already did.

If the old object is a `UserDataset` (it has `.data`, `.targets` and `return_params()`):

```python
from leakpro.utils.safe_io import save_population_from_dataset

save_population_from_dataset("data/cifar10.npz", old)
```

Or with explicit arrays (clearer, and what the examples do):

```python
from leakpro.utils.safe_io import save_population

save_population(
    "data/cifar10.npz",
    data=old.data,        # numpy array or tensor, e.g. (N, 3, 32, 32)
    targets=old.targets,  # (N,)
    mean=old.mean,        # array/tensor params are stored as arrays
    std=old.std,
)
```

Then set `data_path: "data/cifar10.npz"` in `audit.yaml`.

What can go into `params`: arrays, tensors, numbers, strings, lists and dicts with **string** keys.
Arrays and tensors inside a list or dict (e.g. `stats=[mean, std]`) are stored as arrays and come back
as arrays in the same place. Anything else is rejected with an error naming the offending entry. Typical cases:

- **A fitted scaler or other sklearn object**: store its arrays and rebuild the object in your dataset
  class.

  ```python
  save_population(path, data=x, targets=y,
                  scaler_mean=scaler.mean_, scaler_scale=scaler.scale_)
  ```

  ```python
  class UserDataset(AbstractInputHandler.UserDataset):
      def __init__(self, data, targets, scaler_mean=None, scaler_scale=None, **kwargs):
          ...
          self.scaler_mean, self.scaler_scale = scaler_mean, scaler_scale
  ```

- **A `TensorDataset`** (or any dataset object): store its tensors, e.g.
  `data=ds.tensors[0], targets=ds.tensors[1]`.
- **Dicts with integer keys** (e.g. `dec_to_onehot = {0: [0], 1: [1, 2, 3]}`): store
  `{str(k): v for k, v in d.items()}` and convert back with `int(k)` in your dataset's `__init__`.
- **Variable-length sequences** (e.g. token ids): pass a list of 1-D arrays or a 1-D object array of
  1-D arrays. They are stored flat with offsets and come back as an object array of 1-D arrays, so
  `population.data[indices]` still works.
- **Variable-length text**: a list of strings is stored as UTF-8 and comes back as an object array of
  strings. Tokenising first is usually better.
- **bfloat16 tensors**: cast to `float32` first (NumPy has no bfloat16).

A plain `.npz` with `data` and `targets` arrays (or `x`/`y`, `X`/`Y`) also works as a population with no
params.

For MINV, `target.data_path` and `target.public_data_path` take the same format:
`save_population(path, data=dataset.x, targets=dataset.y)`.

## 2. Metadata (`model_metadata.pkl`)

If the old file holds a `MIAMetaDataSchema` object:

```python
from leakpro import LeakPro

LeakPro.save_mia_metadata(old_metadata, "target")  # writes target/model_metadata.json
```

`LeakPro.save_mia_metadata` is the same as
`leakpro.utils.safe_io.save_json(old_metadata, "target/model_metadata.json")`. The object is validated
again before it is written, so runtime-only DataLoader arguments stored by older versions
(`collate_fn=default_collate`, `generator`, `worker_init_fn`, `multiprocessing_context`) are dropped.

What the free-form fields (`init_params`, optimizer/loss/dataloader `params`, `EvalOutput.extra`) may
hold:

| Value | Stored as |
|-------|-----------|
| numbers, strings, booleans, `None`, lists, dicts with string keys | plain JSON (NaN/inf as `NaN`/`Infinity`) |
| NumPy scalars and arrays | plain numbers and lists |
| tensors | a tagged entry with dtype and shape; loaded back as a tensor (e.g. `CrossEntropyLoss(weight=...)`) |
| `torch.dtype`, `torch.device` | a tagged entry; loaded back as the same object |
| classes and functions from `torch.nn` (`nn.ReLU`, `nn.GELU`, `F.relu`, `F.gelu`, `F.softplus`) and elementwise torch functions (`torch.tanh`, `torch.sigmoid`, `torch.relu`, `torch.exp`, ...) | a tagged `module:name` reference |

Anything else (a module instance, a class from your own code, an arbitrary object) is rejected when the
metadata is built. Store a plain value instead (e.g. `activation="relu"`) and build the object in your
model's `__init__`. When metadata is loaded, only `torch.nn` modules are ever imported.

**Custom `collate_fn`.** A custom DataLoader `collate_fn` is recorded by name only
(`data_loader.collate_fn`, e.g. `"my_utils:pad_batch"`). At audit time LeakPro uses, in order:

1. a `collate_fn` on your input handler, e.g. `collate_fn = staticmethod(pad_batch)`;
2. a function with that name *defined* in your handler's, `UserDataset`'s or target model's module (a
   function those modules only import from elsewhere is not used; a method on a class only if it is a
   `staticmethod`).

If neither exists LeakPro logs a warning at startup and raises as soon as it needs to rebuild the
training DataLoader (e.g. to train shadow models), instead of falling back to PyTorch's default collate.
Attacks that build their own loaders, such as the LLM attacks, are not affected.
LeakPro never imports a module because a metadata file names it. Lambdas cannot be found by name, and
neither can a configured callable object such as `CausalLMCollate(pad_token_id=0)` (recorded as
`"leakpro.signals.token_evidence:CausalLMCollate()"`). Put those on the handler: either build the object,
`collate_fn = CausalLMCollate(pad_token_id=0)`, or write a method `def collate_fn(self, batch)`. LeakPro
binds the method to its own handler, so `self.population` (and the params stored with it) is available.
The LLM example's `LLMDataHandler.collate_fn` does exactly this.

For new targets, build the metadata with `LeakPro.make_mia_metadata(...)` as before and save it with
`LeakPro.save_mia_metadata`.

## 3. Weights (`target_model.pkl`)

Older LeakPro versions already wrote these with `torch.save(model.state_dict(), ...)`, so usually you only
rename the file:

```bash
mv target/target_model.pkl target/target_model.pt
```

If the file holds a whole `nn.Module` instead of a state dict, re-save its state dict:

```python
import torch

model = torch.load("target/target_model.pkl", weights_only=False)  # ONLY for a file you created yourself
torch.save(model.state_dict(), "target/target_model.pt")
```

The same applies to MINV evaluation models and to generator/discriminator checkpoints: LeakPro loads
state dicts only.

## 4. DP-SGD config (`dpsgd_dic.pkl`)

```python
from leakpro.utils.safe_io import save_json

save_json(old_dpsgd_dict, "target/dpsgd_config.json")
```

and set `dpsgd_path: "target/dpsgd_config.json"` in `audit.yaml`. Handlers that read the file use
`json.load` (or `leakpro.utils.safe_io.load_json`).

## 5. StyleGAN2 generators

`load_pretrained_gan(..., architecture="stylegan2")` now needs `model_class` (the generator class plus
its constructor arguments) and a checkpoint holding a state dict. rosinality/stylegan2-pytorch training
checkpoints (`{"g_ema": ..., "args": Namespace}`) load as they are. NVIDIA stylegan2-ada `.pkl` files are
pickled modules: convert them inside NVIDIA's repository, which has the code they need:

```python
import legacy, torch

G = legacy.load_network_pkl(open("ffhq.pkl", "rb"))["G_ema"]
torch.save(G.state_dict(), "ffhq_g_ema.pt")
```

## 6. Caches in `output_dir`

Shadow models, distillation checkpoints, loss-trajectory and SeqMIA data, TS2Vec models and diff-MI
features are regenerated automatically. Old `.pkl` cache files are ignored; delete them to save space:

```bash
find leakpro_output -name "*.pkl" -delete
```
