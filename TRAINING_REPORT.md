# Training Report — YOLOv8n Baseline (Trained From Scratch)

**Experiment Name:** `yolov8n_baseline_scratch`  
**Kaggle Kernel:** `alisheta/waste-classification-yolov8n-training` (version 4 — `KernelWorkerStatus.COMPLETE`)  
**Source Artifacts:** `baseline_artifacts.zip` (44,254,534 bytes), extracted into `runs/detect/yolov8n_baseline_scratch/`, `models/`, and `mlruns/`  
**MLflow Run ID:** `46b31e5fc5f947b6a2d42da458328ae7` (experiment `waste-classification-yolov8n-baseline`, status `FINISHED`)

> **Scope:** Single Baseline training experiment only. No pretrained weights, no transfer learning, no fine-tuning, and no additional hyperparameter runs. The held-out `test` split was **never** used during training or validation.

---

## 1. Scratch-Training Verification

| Check | Verified Value |
|---|---|
| Model architecture | `yolov8n.yaml` ONLY |
| Pretrained weights | `pretrained=False` |
| Initialization method | `random_from_yaml` |
| Total / trainable parameters | `3,157,200` / `3,157,184` |
| Initial weight SHA-256 fingerprint | `5317afc1f6a068c6` |
| Dataset manifest fingerprint | `adf0ee1bb4521554` (`StratifiedGroupKFold`, seed `42`) |

No `.pt` checkpoint was loaded for initialization.

---

## 2. Dataset & Split Configuration

- **Source directory:** `data/cleaned/` (preserved untouched)
- **Split strategy:** Deterministic `StratifiedGroupKFold` (`n_splits=20`, `seed=42`, `70/15/15`, `0` leaked groups)
  - `train`: **7,309** images (51,786 boxes)
  - `val`: **1,567** images (11,439 boxes)
  - `test`: **1,567** images (10,715 boxes — **held out, unused here**)
- **Classes (6):** `BIODEGRADABLE`, `CARDBOARD`, `GLASS`, `METAL`, `PAPER`, `PLASTIC`
- **Image dimensions:** 100% JPEG, `416 × 416 px`

---

## 3. Environment & GPU Specifications

| Component | Measured Value |
|---|---|
| Platform | `Linux-6.18.55+-x86_64-with-glibc2.39` |
| Python | `3.13.16` |
| PyTorch | `2.11.0+cu130` |
| CUDA | `13.0` (`cuda_available=True`) |
| GPUs available | `2 × Tesla T4` (15,360 MiB each) |
| Training device used | `device="0"` (single Tesla T4) |
| Ultralytics | `8.4.248` |

---

## 4. Training Hyperparameters (`configs/baseline.yaml`)

| Parameter | Value | Parameter | Value |
|---|---|---|---|
| `epochs` | `80` | `patience` | `20` |
| `imgsz` | `416` | `batch` | `64` |
| `optimizer` | `SGD` | `lr0` / `lrf` | `0.01` / `0.01` |
| `momentum` | `0.937` | `weight_decay` | `0.0005` |
| `warmup_epochs` | `3.0` | `cos_lr` | `False` |
| `mosaic` / `close_mosaic` | `1.0` / `10` | `mixup` / `copy_paste` | `0.0` / `0.0` |
| `hsv_h` / `hsv_s` / `hsv_v` | `0.015` / `0.7` / `0.4` | `degrees` / `translate` / `scale` / `fliplr` | `0.0` / `0.1` / `0.5` / `0.5` |
| `amp` | `True` | `deterministic` / `seed` | `True` / `42` |
| `workers` | `4` | | |

---

## 5. Training Summary

| Metric | Actual Value |
|---|---:|
| Epochs completed | **80 / 80** (early stopping did not trigger) |
| Best epoch (by `mAP50-95`) | **80** |
| Training duration | **2,097.21 s** (**34.95 min**) |
| Final epoch `train/box_loss` | `1.27692` |
| Final epoch `train/cls_loss` | `1.06664` |
| Final epoch `train/dfl_loss` | `1.38406` |
| Final epoch `val/box_loss` | `1.22328` |
| Final epoch `val/cls_loss` | `1.25045` |
| Final epoch `val/dfl_loss` | `1.33218` |

### Overall Validation Metrics

| Evaluation Source | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| `results.csv` (epoch 80 / best epoch) | `0.7052` | `0.4949` | `0.5720` | `0.3945` |
| `val_best` re-validation on `best.pt` (`val` split) | **`0.6992`** | **`0.4987`** | **`0.5715`** | **`0.3944`** |

### Per-Class Validation Metrics (`val_best` on `best.pt`)

| Class ID | Class | Precision | Recall | mAP50 | mAP50-95 |
|---:|---|---:|---:|---:|---:|
| 0 | `BIODEGRADABLE` | `0.7194` | `0.4730` | `0.5582` | `0.2987` |
| 1 | `CARDBOARD` | `0.6603` | `0.4706` | `0.5492` | `0.3976` |
| 2 | `GLASS` | **`0.7954`** | **`0.6560`** | **`0.7239`** | **`0.5343`** |
| 3 | `METAL` | `0.7352` | `0.4830` | `0.5540` | `0.3774` |
| 4 | `PAPER` | `0.6944` | `0.4446` | `0.5088` | `0.4123` |
| 5 | `PLASTIC` | `0.5904` | `0.4651` | `0.5353` | `0.3463` |

---

## 6. Learning Curve Progression & Observations (`results.csv`)

| Epoch | `train/box` | `train/cls` | `val/box` | `val/cls` | Precision | Recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `3.6915` | `3.8897` | `3.5903` | `4.0744` | `0.0014` | `0.1643` | `0.0004` | `0.0001` |
| 2 | `3.3944` | `3.3973` | `3.0731` | `17.1084` | `0.0421` | `0.0286` | `0.0096` | `0.0024` |
| 5 | `1.7704` | `2.2276` | `1.7776` | `2.6255` | `0.2660` | `0.2655` | `0.1742` | `0.0901` |
| 10 | `1.5577` | `1.8809` | `1.5762` | `2.2393` | `0.3806` | `0.3267` | `0.2895` | `0.1679` |
| 20 | `1.4485` | `1.6010` | `1.4148` | `1.7387` | `0.5109` | `0.3759` | `0.3940` | `0.2535` |
| 40 | `1.3368` | `1.3892` | `1.3185` | `1.4902` | `0.6140` | `0.4358` | `0.4894` | `0.3258` |
| 60 | `1.2883` | `1.2493` | `1.2519` | `1.3031` | `0.6888` | `0.4699` | `0.5505` | `0.3752` |
| 70 | `1.2537` | `1.1867` | `1.2363` | `1.2610` | `0.6964` | `0.4833` | `0.5664` | `0.3883` |
| 71 | `1.3114` | `1.1601` | `1.2416` | `1.2619` | `0.7067` | `0.4874` | `0.5666` | `0.3872` |
| 77 | `1.2881` | `1.0814` | `1.2228` | `1.2551` | `0.7004` | `0.4983` | **`0.5731`** | `0.3943` |
| 80 | `1.2769` | `1.0666` | `1.2233` | `1.2505` | `0.7052` | `0.4949` | `0.5720` | **`0.3945`** |

**Key Observations:**
1. **Smooth scratch convergence:** Expected epoch-2 warmup `val/cls_loss` spike (`17.11`) resolved immediately by epoch 3 (`5.91`) and dropped monotonically to `1.25` by epoch 80.
2. **Still improving at epoch 80:** `mAP50-95` reached its maximum at the final epoch (`80`), with no overfitting gap between training and validation box/DFL losses (`train/box=1.277` vs `val/box=1.223`).
3. **Strongest vs. weakest classes:**
   - `GLASS` achieved the highest performance (`mAP50=0.7239`, `mAP50-95=0.5343`).
   - `PAPER` had the lowest `mAP50` (`0.5088`), likely influenced by dataset ambiguity (foam cups/containers labeled as `PAPER`).
   - `BIODEGRADABLE` had the lowest `mAP50-95` (`0.2987`) despite strong `mAP50` (`0.5582`) and `precision` (`0.7194`), consistent with dense overlapping organic piles (up to 358 boxes/image) where exact box localization is hardest.
   - `PLASTIC` had the lowest precision (`0.5904`).
4. **Mosaic closing effect (epoch 71):** Turning off mosaic at epoch 71 caused a slight bump in `train/box_loss` (`1.25 → 1.31`) while steadily lowering `train/cls_loss` (`1.19 → 1.07`) and pushing `mAP50-95` from `0.3883` to `0.3945`.
5. **Recall bottleneck:** Overall precision (`0.699`) is substantially higher than recall (`0.499`), typical for a nano detector trained from scratch on small waste objects (median box area `1.99%`).

---

## 7. Checkpoints & MLflow Verification

### Model Checkpoints (Excluded from Git via `.gitignore`)

| Checkpoint | Local Path | Size | SHA-256 |
|---|---|---:|---|
| `best.pt` | `models/best.pt` (also in `runs/detect/yolov8n_baseline_scratch/weights/best.pt`) | `6,224,810` bytes | `890067D5B61B25AB06749F512DA6A3D6ACD9D10D1B234B1EF06E80796EAC4F98` |
| `last.pt` | `models/last.pt` (also in `runs/detect/yolov8n_baseline_scratch/weights/last.pt`) | `6,224,810` bytes | `C75FF4088371984483DEBCBF0A2DE6060D25D125294ABFE2DD2DF5824F1EF0EE` |

### MLflow SQLite Database Verification (`mlruns/mlflow.db`)

Directly queried via `sqlite3`:
- **Experiment ID / Name:** `1` / `waste-classification-yolov8n-baseline`
- **Run ID / Name / Status:** `46b31e5fc5f947b6a2d42da458328ae7` / `yolov8n_baseline_scratch` / `FINISHED`
- **Logged Parameters:** `43` (includes `model_cfg=yolov8n.yaml`, `pretrained=False`, `initial_weight_fingerprint=5317afc1f6a068c6`, `dataset_manifest_fingerprint=adf0ee1bb4521554`, all hyperparameters, and GPU/env metadata)
- **Logged Metrics:** `51` distinct keys / `841` total metric rows (per-epoch curves across all 80 epochs + summary + per-class validation metrics)
- **Logged Artifacts (inside `mlruns/artifacts/46b31e5fc5f947b6a2d42da458328ae7/artifacts/`):** `results.csv`, `args.yaml`, `summary.json`, `weights/best.pt`, `weights/last.pt`, `config/baseline.yaml`

> **Note on SVG vs PNG plots:** Ultralytics `8.4.248` saved evaluation plots as `.svg` (`confusion_matrix.svg`, `confusion_matrix_normalized.svg`, `BoxPR_curve.svg`, `BoxF1_curve.svg`, `BoxP_curve.svg`, `BoxR_curve.svg`, `results.svg`), whereas the artifact archiver pattern looked for `.png`. Those `.svg` plots **are** preserved inside `runs/detect/yolov8n_baseline_scratch/val_best/` and `mlruns/1/3e708a5bc22442f8bc73b584fb0f995a/artifacts/` in `baseline_artifacts.zip`.

---

## 8. Readiness for Next Steps

- **Ready for final held-out `test` set evaluation:** **YES** (`scripts/evaluate_final.py --weights models/best.pt --imgsz 416`).
- **Ready for local Streamlit testing:** **YES** (`models/best.pt` is in place for `app/streamlit_app.py`).
- **Not yet performed:** Held-out `test` set evaluation and live Streamlit app verification.
