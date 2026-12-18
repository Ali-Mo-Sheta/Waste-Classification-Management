# Project Changelog

## 2026-12-18 — Clean Restart: Single YOLOv8n Baseline From Scratch + MLflow
- Removed obsolete multi-experiment files (`configs/experiments.yaml`, `scripts/train_experiment.py`, `PRESENTATION.md`, `MODEL_ARCHITECTURE.md`).
- Added minimal single-experiment config: `configs/baseline.yaml` (`yolov8n.yaml`, `pretrained=False`, `imgsz=416`, `batch=64`, `epochs=80`, `patience=20`, `SGD`, `lr0=0.01`).
- Rebuilt clean training modules:
  - `src/training/model.py`: strict scratch-only YOLOv8n initializer with SHA-256 initial weight fingerprint.
  - `src/training/tracking.py`: local file-based MLflow tracker logging params, per-epoch curves, summary/per-class metrics, duration, `best.pt`, `last.pt`, plots, and config.
  - `scripts/train_baseline.py`: single Baseline runner with validation-only evaluation (`val` split, never `test`).
  - `scripts/build_kaggle_notebook.py`: minimal Kaggle notebook generator archiving outputs into `/kaggle/working/baseline_artifacts.zip`.
- Updated `requirements-training.txt`, `PROJECT_AUDIT.md`, and `TECHNICAL_DECISIONS.md`.
- Kept untouched: `data/cleaned/`, `data/metadata/`, `src/training/dataset_builder.py`, `scripts/evaluate_final.py`, `scripts/generate_split_and_eda.py`, `app/streamlit_app.py`, `DATASET_AUDIT.md`, `APPLICATION_REPORT.md`.

## 2026-12-18 — Commit `355d548e`
- Initial repository audit, Windows/Git case-collision fix, `StratifiedGroupKFold` manifest, EDA figures, dataset materializer, evaluation script, and Streamlit app.
