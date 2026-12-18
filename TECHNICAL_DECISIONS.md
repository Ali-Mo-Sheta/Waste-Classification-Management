# Technical Decisions Log

## TD-01: Keep `data/cleaned/` Untouched and Derive a Reproducible `StratifiedGroupKFold` Split Manifest
- **Context:** `data/cleaned/` (committed to Git and available on Kaggle) uses the original Roboflow splits (`7,321 / 2,090 / 1,032`), which suffer from extreme skew: `GLASS` is completely absent (`0` images) from `test`, `BIODEGRADABLE` has only `8` test images, `CARDBOARD` has only `11` test images, and `PAPER` has only `15` validation images (`33` boxes). Meanwhile, `data/processed/` is gitignored and absent locally and on Kaggle.
- **Decision:** Leave `data/cleaned/` untouched. Generate `data/metadata/stratified_split_manifest.json` using deterministic `StratifiedGroupKFold` (`n_splits=20`, `seed=42`, `14` train / `3` val / `3` test = `70/15/15`), grouping connected `group_only`/`duplicate` pHash pairs from `configs/dataset_quality_decisions.yaml`. Materialize a symlink/hardlink/copy view at runtime via `src/training/dataset_builder.py`.
- **Consequence:** Zero split leakage, identical splits across Kaggle and local evaluation, and reliable validation/test representation for all 6 classes.

## TD-02: Resolve Windows/Git Filename Case Collisions
- **Context:** Git tracked both uppercase (`DATA_QUALITY_REPORT.md`, `EDA_REPORT.md`) and lowercase (`data_quality_report.md`, `eda_report.md`) files under `reports/`. On case-insensitive Windows, this caused perpetual dirty diffs.
- **Decision:** Verified both lowercase files were short stubs pointing to the full canonical uppercase reports. Removed the two lowercase stubs from Git tracking (`git rm --cached`) while preserving the full uppercase reports.

## TD-03: Strict YOLOv8n-From-Scratch Policy Enforcement
- **Context:** Project requires YOLOv8n only, initialized from `yolov8n.yaml` with `pretrained=False`.
- **Decision:** Encoded hard assertions in `src/training/model.py` (`assert_scratch_config`) and logged an `initial_weight_fingerprint` (SHA-256 of first 5 parameter tensors) to MLflow and `summary.json` for every run.

## TD-04: Controlled 3–4 Experiment Budget Instead of Large Optuna Sweep
- **Context:** Kaggle GPU quota is limited and the task specifically caps full training experiments at 3–4 runs (excluding a short smoke test).
- **Decision:** Design 3 primary, hypothesis-driven experiments (`exp01_baseline`, `exp02_res640_adamw_cos`, `exp03_res640_sgd_aug`) plus 1 conditional refinement (`exp04_final_refine`) to run only if validation evidence justifies it.

## TD-05: Local File-Based MLflow Tracking Persisted via Kaggle Outputs
- **Context:** No remote MLflow tracking server is configured.
- **Decision:** Use local file-based MLflow (`mlruns/`) compatible with Python 3.13 / Kaggle, archive `mlruns/` + `runs/detect/*/summary.json`, plots, and `best.pt` into `/kaggle/working/experiment_artifacts.zip` at the end of the Kaggle run.

## TD-06: Single Tesla T4 (`device=0`) as Default Training Device
- **Context:** Kaggle provides `2 × Tesla T4`. Multi-GPU DDP adds inter-process overhead and occasional Ultralytics dataloader/MLflow synchronization issues on smaller batch/nano models.
- **Decision:** Benchmark single T4 (`device="0"`) first in the smoke test and use single T4 for clean deterministic training and accurate wall-clock comparison unless smoke test proves a clear bottleneck.

## TD-07: Do Not Reinstall PyTorch in Kaggle
- **Context:** Kaggle ships Python `3.13.16` with `PyTorch 2.11.0+cu130` preinstalled.
- **Decision:** Create `requirements-training.txt` omitting `torch`/`torchvision` and install `ultralytics` and `mlflow` with `--no-deps` or standard compatible pins without downgrading PyTorch.

## TD-08: Real-Checkpoint-Only Streamlit Application
- **Context:** Project forbids dummy/untrained predictions.
- **Decision:** `app/streamlit_app.py` fails cleanly with an explicit message if `best.pt` is absent and clearly separates model detections from informational recycling guidance.
