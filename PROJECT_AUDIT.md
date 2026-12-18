# Project Audit — Waste Classification & Management Using Deep Learning

## 1. Existing Project Structure

Repository: `https://github.com/Ali-Mo-Sheta/Waste-Classification-Management`  
Branch: `main` (2 prior commits: `ea68d2ab Initial commit`, `2f593e51 waste classification`).

Key existing directories:
- `configs/`: `project.yaml`, `preprocessing.yaml`, `dataset_quality_decisions.yaml`
- `src/`: `acquisition/kaggle.py`, `data/{audit,dataset,preparation,validation}.py`, `utils/files.py`, `validation/annotations.py`
- `scripts/`: 9 dataset acquisition/audit/cleaning/preparation/validation/conflict-review scripts
- `data/cleaned/`: **Committed cleaned dataset** (`train/`, `valid/`, `test/`, `data.yaml`, `cleaning_log.json`, `cleaning_manifest.json`)
- `data/metadata/`: acquisition, audit, inspection, cleaning, preparation, and source-integrity JSON records
- `reports/`: audit, EDA, cleaning, preparation, validation, class mapping, conflict review, and final-audit Markdown reports + sample images
- `tests/`: 7 pytest test modules covering acquisition, annotations, audit, dataset, pipeline, preparation, and conflict review
- `notebooks/`: `01_dataset_exploration.ipynb`

`data/raw/`, `data/interim/`, and `data/processed/` are gitignored and **not present locally**.

## 2. What Is Already Implemented

- Kaggle dataset acquisition metadata (`viswaprakash1990/garbage-detection`, ZIP SHA-256 verified)
- Full source audit & EDA logic (`src/data/audit.py`, `scripts/audit_dataset.py`)
- Deterministic cleaning & `StratifiedGroupKFold` preparation logic (`src/data/preparation.py`, `scripts/prepare_dataset.py`)
- Independent processed-dataset validation (`src/data/validation.py`, `scripts/validate_dataset.py`)
- Visual conflict review package for 17 duplicate-image annotation hash disagreements (`reports/annotation_review/`)
- Unit tests (previously reported as 22 passed in `reports/final_audit/FINAL_TEST_RESULTS.md`)

## 3. What Is Incomplete / Missing

- Model initialization module enforcing **YOLOv8n from scratch** (`yolov8n.yaml`, `pretrained=False`)
- Training pipeline and controlled experiment configurations (3–4 experiments max)
- MLflow experiment tracking integration
- Kaggle GPU training notebook deployed with automated repo sync, smoke test, and artifact persistence
- Stratified split manifest derived directly from `data/cleaned/` (since `data/processed/` is gitignored and absent in Kaggle/local clones)
- Final held-out test set evaluation script and error analysis report
- Streamlit inference application (`app/streamlit_app.py`)
- Academic training, experiment comparison, evaluation, error analysis, and presentation deliverables

## 4. Dataset Status (Verified Directly from `data/cleaned/`)

| Split | Images | Labels | Missing Labels | Orphan Labels | Empty | Invalid Rows | Valid Boxes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 7,321 | 7,321 | 0 | 0 | 0 | 0 | 51,593 |
| `valid` | 2,090 | 2,090 | 0 | 0 | 0 | 0 | 18,800 |
| `test` | 1,032 | 1,032 | 0 | 0 | 0 | 0 | 3,547 |
| **Total** | **10,443** | **10,443** | **0** | **0** | **0** | **0** | **73,940** |

### Critical Finding: Severe Source Split Skew & Missing `GLASS` in `data/cleaned/test/`

| Class ID | Class Name | Train Imgs (Boxes) | Valid Imgs (Boxes) | Test Imgs (Boxes) |
|---:|---|---:|---:|---:|
| 0 | BIODEGRADABLE | 1,603 (31,714) | 673 (13,539) | **8 (49)** |
| 1 | CARDBOARD | 1,053 (3,385) | 437 (1,288) | **11 (20)** |
| 2 | GLASS | 1,878 (5,428) | 804 (2,379) | **0 (0) — ABSENT** |
| 3 | METAL | 1,328 (3,948) | 395 (1,347) | 170 (528) |
| 4 | PAPER | 1,237 (2,978) | **15 (33)** | 508 (1,367) |
| 5 | PLASTIC | 1,018 (4,140) | **91 (214)** | 353 (1,583) |

**Engineering Decision:** Preserve `data/cleaned/` completely untouched. Generate a deterministic, leakage-free **`StratifiedGroupKFold` (20 folds, seed 42, 70/15/15)** split manifest (`data/metadata/stratified_split_manifest.json`) that groups connected `group_only`/`duplicate` pHash pairs from `configs/dataset_quality_decisions.yaml`. Materialize a symlink/copy view at runtime so all 6 classes are reliably represented in `train`, `val`, and `test`.

## 5. Existing Model and Training Implementation

- Previously: **None**. Zero model training, evaluation, or tracking code existed in `src/` or `scripts/`.
- Mandatory policy: **YOLOv8n ONLY**, initialized from `yolov8n.yaml` with `pretrained=False`. Zero transfer learning, zero `.pt` initialization for new experiments.

## 6. Documentation Status

- Existing reports under `reports/` thoroughly document the source audit, cleaning, and conflict review.
- `README.md` previously stated "does not train or benchmark a model" and "blocked pending owner decisions on 17 annotation disagreements" (11 human review, 6 preferred candidates). Those 17 pairs remain documented as a known data-quality limitation (all are minor coordinate/count differences on already-deduplicated canonical images).
- Missing reports to create/update: `DATASET_AUDIT.md`, `MODEL_ARCHITECTURE.md`, `TRAINING_REPORT.md`, `HYPERPARAMETER_OPTIMIZATION_REPORT.md`, `EXPERIMENT_TRACKING_REPORT.md`, `FINAL_EVALUATION_REPORT.md`, `ERROR_ANALYSIS.md`, `APPLICATION_REPORT.md`, `TECHNICAL_DECISIONS.md`, `PROJECT_CHANGELOG.md`, `FINAL_PROJECT_REPORT.md`, and presentation deck outline.

## 7. Detected Bugs and Inconsistencies

1. **Windows/Git filename case collisions (RESOLVED):** Git tracked both `reports/DATA_QUALITY_REPORT.md` & `reports/data_quality_report.md`, and `reports/EDA_REPORT.md` & `reports/eda_report.md`. On Windows (case-insensitive), this caused perpetual phantom `git diff` modifications. Both lowercase files were short stubs pointing to the full uppercase files; removed lowercase stubs from Git index (`git rm --cached`) while preserving the full canonical uppercase files.
2. **Missing `data/processed/` in repo & Kaggle:** `data/processed/` is gitignored, so cloning the repo onto Kaggle gives only `data/cleaned/` (which has severe split skew and 0 `GLASS` test images). Resolved by adding `scripts/generate_split_and_eda.py` + `src/training/dataset_builder.py` driven by a committed split manifest.
3. **Existing Kaggle notebook Cell 3 bug:** Cell 3 checked `data/train`, `data/valid`, `data/test` instead of `data/cleaned/train`, `data/cleaned/valid`, `data/cleaned/test`, printing `NOT FOUND`.
4. **Hardcoded `/workspaces/...` paths** in historical metadata JSONs (`cleaning_log.json`, `REAL_DATASET_AUDIT.md`) from an earlier Linux container environment.
5. **Local Python environment lacks `pytest`** (though `torch`, `ultralytics`, `mlflow`, `streamlit`, `kaggle`, `scikit-learn`, `pandas`, `opencv` are installed).

## 8. Kaggle Integration Status

- Local CLI: `Kaggle CLI 2.2.5` authenticated and working.
- Existing notebook: `alisheta/waste-classification-yolov8n-training` (ID `153110549`, GPU enabled, `NvidiaTeslaT4` x 2, Internet enabled).
- Verified Kaggle environment (from notebook Cell 5 output):
  - Python `3.13.16`
  - PyTorch `2.11.0+cu130`
  - CUDA available: `True` (`2 × Tesla T4`)
  - `ultralytics`: not preinstalled (installed via `requirements-training.txt` at runtime without touching PyTorch).

## 9. Proposed Technical Architecture

- `configs/experiments.yaml`: single source of truth for smoke test + 3–4 controlled YOLOv8n-from-scratch experiments.
- `src/training/model.py`: strict scratch initializer (`yolov8n.yaml`, `pretrained=False`, init weight fingerprint).
- `src/training/dataset_builder.py`: zero-leakage view builder from `data/cleaned/` + `data/metadata/stratified_split_manifest.json`.
- `src/training/tracking.py`: local/file-based MLflow tracking helper (params, metrics, artifacts, environment).
- `scripts/generate_split_and_eda.py`: reproducible EDA & split manifest generator.
- `scripts/train_experiment.py`: experiment runner with MLflow logging + best-val evaluation.
- `scripts/evaluate_final.py`: held-out test-set evaluator (run ONLY after validation-based model selection).
- `app/streamlit_app.py`: real-inference Streamlit application with recycling guidance.

## 10. Prioritized Execution Plan

1. Resolve Windows/Git case collisions and verify `data/cleaned/` statistics *(done)*.
2. Generate `stratified_split_manifest.json`, `cleaned_dataset_stats.json`, and EDA figures *(in progress)*.
3. Finalize training, MLflow tracking, evaluation, and Streamlit modules *(done)*.
4. Push code, configs, and split manifest to GitHub `main`.
5. Push updated Kaggle GPU notebook `alisheta/waste-classification-yolov8n-training` to run:
   - Smoke test (`epochs=2`, `fraction=0.15`, single T4 benchmark).
   - `exp01_baseline` (`imgsz=416`, SGD, 80 epochs).
   - `exp02_res640_adamw_cos` (`imgsz=640`, AdamW, cosine LR, MixUp=0.1, 80 epochs).
   - `exp03_res640_sgd_aug` (`imgsz=640`, SGD, cosine LR, stronger augmentation, 80 epochs).
   - Optional `exp04_final_refine` only if validation evidence justifies it.
6. Pull Kaggle outputs (`summary.json`, `results.csv`, plots, `best.pt`, `mlruns/`).
7. Select final model strictly on validation metrics, run `evaluate_final.py` on held-out test set.
8. Test Streamlit app locally with real `best.pt`.
9. Complete all academic Markdown reports, presentation deck, and final GitHub push.
