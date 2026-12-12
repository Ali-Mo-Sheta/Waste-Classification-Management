# Final Project Report

## Status

The real-data audit, cleaning, deterministic YOLO preparation, and independent validation have
been executed successfully. The processed dataset is structurally valid and split-leakage checks
pass. **Do not begin training yet:** 17 confirmed duplicate-image pairs have different annotation
file hashes and require human label review. No model was trained, benchmarked, or evaluated.

## Source evidence

- Dataset: `viswaprakash1990/garbage-detection`
- Archive: 199,963,613 bytes; SHA-256
  `eadbff8813b43163b6753938a5838f999fcaa7bf8e9cbb97bce606e075763192`; ZIP test passed.
- Extracted files: 20,929 (10,464 JPEG images, 10,464 YOLO TXT labels, one YAML).
- Source images: all 10,464 decoded, 416x416 pixels; no missing, empty, or orphan labels.
- Source annotations: 74,073 valid boxes and 17 invalid zero-area rows.
- Exact duplicate image pairs: 0. Perceptual candidates at pHash distance <= 4: 54, including
  18 across original source splits.
- Current extracted-source inventory matches the recorded baseline; no source files were changed.

## Class mapping

| ID | Name | Images containing class | Instances | Share |
|---:|---|---:|---:|---:|
| 0 | BIODEGRADABLE | 2,287 | 45,395 | 61.3% |
| 1 | CARDBOARD | 1,502 | 4,696 | 6.3% |
| 2 | GLASS | 2,684 | 7,809 | 10.5% |
| 3 | METAL | 1,898 | 5,841 | 7.9% |
| 4 | PAPER | 1,768 | 4,387 | 5.9% |
| 5 | PLASTIC | 1,464 | 5,945 | 8.0% |

## Cleaning and preparation

- Excluded 21 documented duplicate image copies, keeping a canonical image for each reviewed
  duplicate group.
- Removed 17 zero-area rows from cleaned label copies; no labels were invented or merged.
- All 54 pHash pair decisions are recorded as 21 duplicates, 24 distinct images, and 9
  conservatively grouped candidates.
- Outputs: 10,443 cleaned images/labels and 10,443 processed images/labels with 73,940 boxes.
- Deterministic `StratifiedGroupKFold`, seed 42, 20 folds, target split 70/15/15.

| Split | Images | Labels | Boxes |
|---|---:|---:|---:|
| train | 7,312 | 7,312 | 52,808 |
| val | 1,565 | 1,565 | 10,139 |
| test | 1,566 | 1,566 | 10,993 |

## Validation and readiness

Independent validation passed: all processed images decode, labels parse, boxes/classes validate,
manifests and configuration paths match, source integrity passes, and there are no exact or pHash
candidate links across output splits. The processed set contains 32 within-split pHash candidates.

Training readiness is `requires_manual_annotation_conflict_review`. Compare the 17 duplicate pairs
with differing annotation hashes in `reports/tables/near_duplicate_decisions.csv`; retain the
canonical labels only after an authorized subject-matter review confirms the intended boxes.

Synthetic test results and real-data validation are reported separately in
`reports/final_audit/FINAL_TEST_RESULTS.md` and `reports/DATA_VALIDATION_REPORT.md`.

## Evidence and outputs

- `reports/REAL_DATASET_AUDIT.md`
- `reports/EDA_REPORT.md` and `reports/figures/`
- `reports/DATA_CLEANING_REPORT.md`
- `reports/DATA_PREPARATION_REPORT.md`
- `reports/DATA_VALIDATION_REPORT.md`
- `data/processed/data.yaml`, `dataset_manifest.json`, and `validation_report.json`
- `reports/tables/` and `reports/samples/`

The future training plan remains YOLOv8n from `yolov8n.yaml` with `pretrained=False`; model
training and benchmark work are outside this task.
