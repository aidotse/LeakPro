# LeakPro Webapp: CIFAR-10 Example

Files for running a CIFAR-10 membership inference audit through the LeakPro webapp.

## Setup

```bash
pip install -e ".[webapp,mia]"
cd leakpro/webapp/frontend && npm install
```

Build the population file first by running the data cells of `../cifar_main.ipynb`. They write
`examples/mia/cifar/data/cifar10.npz` with `leakpro.utils.safe_io.save_population`: the `data`
(N x 3 x 32 x 32 images in [0, 1]) and `targets` arrays, plus the per-channel `mean`/`std` the
dataset normalizes with.

## Running

**Backend** (from the repo root):
```bash
uvicorn leakpro.webapp.backend.main:app --host 127.0.0.1 --port 8000
```

The backend prints an API token at startup; paste it into the UI when prompted, or set
`LEAKPRO_WEBAPP_TOKEN` to pin your own. Keep the bind address on `127.0.0.1`: the backend loads
user model files and runs user-supplied Python by design. See
[`leakpro/webapp/SECURITY.md`](../../../../leakpro/webapp/SECURITY.md).

**Frontend** (from `leakpro/webapp/frontend/`):
```bash
npm run dev
```

Open the URL npm prints (usually `http://localhost:5173`).

## Files

| File | Step | Required |
|------|------|----------|
| `../data/cifar10.npz` | Step 1: Load Dataset | **Mandatory.** The population built by the notebook (see Setup) |
| `../cifar_data_handler.py` | Step 1: Load Dataset | **Mandatory.** The notebook's data handler; its `UserDataset` is rebuilt from the `.npz` arrays |
| `cifar_model_architecture.py` | Step 3: Architecture & Training | Optional. WideResNet-28-2, the model `cifar_main.ipynb` audits; skip to use the default ResNet-18 |
| `cifar_model_handler.py` | Step 3: Architecture & Training | Optional. Training loop with a cosine LR schedule for both standard and DP-SGD training; skip to use the built-in default |

### What to upload

- **Dataset (Step 1).** Upload `cifar10.npz`, or give its absolute path on the server. The webapp
  reads `.npz` files with `allow_pickle=False`; pickled datasets (`.pkl`) are refused. It keeps the
  `data` and `targets` arrays and rebuilds the population as `CifarDataHandler.UserDataset(data,
  targets, ...)` from the uploaded `cifar_data_handler.py`, which computes the per-channel
  `mean`/`std` from the population when they are not passed in (the same values the notebook
  stores). Upload the data handler unchanged.
- **A model trained outside the webapp (Step 4, "I have a trained model to upload").** Upload the
  weights as `target_model.pt`, the `state_dict` written by `LeakPro.save_target_model(model,
  folder)` (the webapp loads it with `torch.load(..., weights_only=True)`, so a pickled whole
  `nn.Module` is rejected), and `model_metadata.json`, written by
  `LeakPro.save_mia_metadata(metadata, folder)` (train/test indices, optimizer, criterion and
  results as plain JSON). The weights must match the architecture file uploaded in Step 3.
- **DP-SGD.** When you train with DP-SGD in the webapp, it writes the privacy settings to
  `dpsgd_config.json` in the model's folder and passes that path to `cifar_model_handler.py` as
  `dpsgd_metadata_path`; the handler reads it with `json.load`.

For Step 3, use the files in this folder rather than `../target_model_class.py` and
`../cifar_model_handler.py`:

- The webapp trains the first `nn.Module` subclass in the architecture file's namespace and
  constructs it with only `num_classes`. In `target_model_class.py` that is the file's own
  `BasicBlock`: torchvision's `BasicBlock` is imported first, and the later local definition takes
  over the same namespace slot. Its constructor requires `in_planes`, `out_planes` and `stride`, so
  the webapp fails to build the model ([#484](https://github.com/aidotse/LeakPro/issues/484)).
- The notebook's training handler holds out 10% of the training set for early stopping. Those
  records are labelled members in the metadata but never trained on, which mislabels membership in
  the audit ([#482](https://github.com/aidotse/LeakPro/issues/482)).

## Runtime

A full audit on the 60,000-image population trains every shadow model on as much data as the target.
For a quick run, keep the number of shadow models and epochs low in the attack step.
