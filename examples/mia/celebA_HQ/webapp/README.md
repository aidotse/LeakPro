# LeakPro Webapp — CelebA-HQ Example

Example files for running a CelebA-HQ membership inference audit through the LeakPro webapp.

## Setup

Install extra dependencies into your LeakPro conda environment:

```bash
conda activate <your_env>
pip install -e ".[webapp]" opacus
cd leakpro/webapp/frontend && npm install
```

## Running

**Backend** (from repo root):
```bash
uvicorn leakpro.webapp.backend.main:app --reload --host 127.0.0.1 --port 8000
# To use a different port:
uvicorn leakpro.webapp.backend.main:app --reload --host 127.0.0.1 --port 8001
```

The backend prints an API token at startup; paste it into the UI when prompted.
Set `LEAKPRO_WEBAPP_TOKEN` to pin your own instead. Keep the bind address on
`127.0.0.1`: this backend loads user model files and runs user-supplied Python
by design. See [`leakpro/webapp/SECURITY.md`](../../../../leakpro/webapp/SECURITY.md).

**Frontend** (from `leakpro/webapp/frontend/`):
```bash
npm install   # only needed once
npm run dev
# To use a different backend port:
BACKEND_PORT=8001 npm run dev
```

Open the URL shown by npm in your browser (usually `http://localhost:5173`).

## Files

| File | Step | Required |
|------|------|----------|
| `../data/celeba_hq_data.npz` | Step 1 — Load Dataset | **Mandatory** — the population built by `../main_celebA_hq.ipynb` (see Data) |
| `celebA_data_handler.py` | Step 1 — Load Dataset | **Mandatory** — the `UserDataset` LeakPro rebuilds the population with |
| `model_architecture.py` | Step 3 — Architecture & Training | Optional — pretrained ResNet-18 for CelebA; skip to use the default (random init ResNet-18) |
| `celebA_model_handler.py` | Step 3 — Architecture & Training | Optional — custom train/eval loop with DP-SGD support; skip to use the built-in default |

## Data

Build the population before running the webapp: the data cells of `../main_celebA_hq.ipynb` write
`examples/mia/celebA_HQ/data/celeba_hq_data.npz` with `leakpro.utils.safe_io.save_population` (the
`data` array of preprocessed 3 x 224 x 224 images and the `targets` array of identity labels).

## What to upload

- **Dataset (Step 1).** Upload `celeba_hq_data.npz`, or give its absolute path on the server. The
  webapp reads `.npz` files with `allow_pickle=False`; pickled datasets (`.pkl`) are refused. The
  population is rebuilt as `CelebADataHandler.UserDataset(data, targets, ...)` from the uploaded
  `celebA_data_handler.py`.
- **A model trained outside the webapp (Step 4, "I have a trained model to upload").** Upload the
  weights as `target_model.pt`, the `state_dict` written by `LeakPro.save_target_model(model,
  folder)` (loaded with `torch.load(..., weights_only=True)`, so a pickled whole `nn.Module` is
  rejected), and `model_metadata.json`, written by `LeakPro.save_mia_metadata(metadata, folder)`.
  The weights must match the architecture file uploaded in Step 3.
- **DP-SGD.** When you train with DP-SGD in the webapp, it writes the privacy settings to
  `dpsgd_config.json` in the model's folder and passes that path to `celebA_model_handler.py` as
  `dpsgd_metadata_path`; the handler reads it with `json.load`.
