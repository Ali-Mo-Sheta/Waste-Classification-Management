# Technical Decisions Log

## TD-01: Keep `data/cleaned/` Untouched and Use a Reproducible `StratifiedGroupKFold` Manifest
- Original `data/cleaned/` splits have **0 `GLASS` images in `test`** and severe skew (`valid/PAPER`: 15 imgs, `test/BIODEGRADABLE`: 8 imgs).
- `data/metadata/stratified_split_manifest.json` (`n_splits=20`, `seed=42`, `14/3/3` = `70/15/15`) groups connected pHash duplicate/group-only pairs with **0 leaked groups**.

## TD-02: Resolve Windows/Git Filename Case Collisions
- Removed duplicate lowercase stub files (`reports/data_quality_report.md`, `reports/eda_report.md`) from Git tracking; kept full canonical uppercase reports.

## TD-03: Strict YOLOv8n-From-Scratch Policy
- Enforced in `src/training/model.py` (`assert_scratch_config`): rejects `.pt`/`.pth`, rejects any config other than `yolov8n.yaml`, and rejects `pretrained != False`. Logs a SHA-256 `initial_weight_fingerprint`.

## TD-04: Single Baseline Experiment Only
- Per updated project scope, only **one** experiment (`yolov8n_baseline_scratch`, configured in `configs/baseline.yaml`) is implemented. All multi-experiment configs and scripts have been removed.

## TD-05: Local File-Based MLflow Tracking
- Uses `mlruns/` (no remote server claimed). Logs parameters, environment/GPU info, per-epoch learning curves, best/final/per-class validation metrics, duration, config, plots, `summary.json`, `best.pt`, and `last.pt`. Archived to `/kaggle/working/baseline_artifacts.zip`.

## TD-06: Preserve Kaggle's Preinstalled CUDA PyTorch
- `requirements-training.txt` omits `torch`/`torchvision` so Kaggle keeps its native `PyTorch 2.11.0+cu130` build.

## TD-07: Single Tesla T4 (`device: "0"`)
- Avoids multi-GPU DDP overhead and ensures clean, reproducible baseline training with AMP at `416×416`, `batch=64`.
