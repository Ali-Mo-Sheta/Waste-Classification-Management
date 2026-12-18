# Project Audit — Waste Classification & Management Using Deep Learning

## 1. Current Scope & Strategy

**Single Experiment Only:** `yolov8n_baseline_scratch`

- Architecture: **`yolov8n.yaml` ONLY**
- Initialization: **`pretrained=False`** (fresh random initialization; no transfer learning, no fine-tuning, no `.pt` checkpoint loading)
- Dataset: `data/cleaned/` (preserved untouched) + deterministic, leakage-free **`StratifiedGroupKFold` 70/15/15** manifest (`data/metadata/stratified_split_manifest.json`)
- Tracking: Local file-based **MLflow** (`mlruns/`), archived with checkpoints and plots in `/kaggle/working/baseline_artifacts.zip`
- No additional experiments or hyperparameter sweeps.

## 2. Clean Repository Structure

| Component | Path | Purpose |
|---|---|---|
| Dataset (untouched) | `data/cleaned/` | 10,443 JPEG images (416×416), 10,443 YOLO labels, 73,940 boxes |
| Split Manifest | `data/metadata/stratified_split_manifest.json` | Train 7,309 / Val 1,567 / Test 1,567 (`0` leaked groups) |
| EDA Stats & Figures | `data/metadata/cleaned_dataset_stats.json`, `reports/figures/` | Verified real-data distributions |
| Baseline Config | `configs/baseline.yaml` | Single reproducible experiment configuration |
| Scratch Initializer | `src/training/model.py` | Enforces `yolov8n.yaml` + `pretrained=False` + SHA-256 init fingerprint |
| Dataset Materializer | `src/training/dataset_builder.py` | Builds runtime YOLO view without touching `data/cleaned/` |
| MLflow Tracker | `src/training/tracking.py` | Logs params, per-epoch curves, summary metrics, env, and artifacts |
| Training Script | `scripts/train_baseline.py` | Runs the single Baseline experiment and verifies MLflow + checkpoints |
| Kaggle Notebook Builder | `scripts/build_kaggle_notebook.py` | Generates `kaggle_build/waste-classification-yolov8n-training.ipynb` |
| Final Test Evaluator | `scripts/evaluate_final.py` | Evaluates selected `best.pt` on held-out `test` split (after training) |
| Streamlit App | `app/streamlit_app.py` | Real-checkpoint-only inference + recycling guidance |
| Training Dependencies | `requirements-training.txt` | `ultralytics`, `mlflow`, etc. (keeps Kaggle's CUDA PyTorch untouched) |

## 3. Verified Dataset Status

- Original `data/cleaned/test/` has **0 `GLASS` images** and severe class skew (`BIODEGRADABLE`: 8, `CARDBOARD`: 11; `valid/PAPER`: 15).
- Using `data/metadata/stratified_split_manifest.json` resolves this cleanly with zero data leakage:
  - `train`: 7,309 images (51,786 boxes)
  - `val`: 1,567 images (11,439 boxes)
  - `test`: 1,567 images (10,715 boxes)
- Full breakdown: see `DATASET_AUDIT.md`.

## 4. Baseline Hyperparameters (`configs/baseline.yaml`)

| Parameter | Value | Rationale |
|---|---|---|
| `model_cfg` / `pretrained` | `yolov8n.yaml` / `false` | Mandatory scratch-only policy |
| `epochs` / `patience` | `80` / `20` | Realistic scratch convergence with early stopping |
| `imgsz` | `416` | Native dataset resolution (100% of images are 416×416) |
| `batch` | `64` | Efficient on a single Tesla T4 (16 GB) with AMP |
| `optimizer` / `lr0` / `lrf` | `SGD` / `0.01` / `0.01` | Standard stable baseline for YOLOv8 from scratch |
| `momentum` / `weight_decay` | `0.937` / `0.0005` | Standard Ultralytics SGD defaults |
| `warmup_epochs` | `3.0` | Stabilizes early random gradients |
| `mosaic` / `close_mosaic` | `1.0` / `10` | Standard data augmentation, disabled in final 10 epochs |
| `seed` / `deterministic` / `amp` | `42` / `true` / `true` | Reproducibility and fast T4 mixed precision |

## 5. Status & Next Step

- Obsolete multi-experiment files (`configs/experiments.yaml`, `scripts/train_experiment.py`, `PRESENTATION.md`, `MODEL_ARCHITECTURE.md`) removed/cleaned up.
- Minimal Baseline + MLflow implementation verified for syntax and scratch-policy enforcement.
- **Kaggle training launch blocked only by expired local Kaggle CLI OAuth session:** `kaggle kernels list --mine` requires re-authentication (`kaggle auth login`). Once re-authenticated, run `kaggle kernels push -p kaggle_build` to execute `alisheta/waste-classification-yolov8n-training`.
