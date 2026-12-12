# Waste Classification Management

This repository audits and prepares the real `viswaprakash1990/garbage-detection` dataset for a
future YOLO workflow. It does not train or benchmark a model.

## Status

- The Kaggle archive was acquired and its ZIP integrity passed. The archive SHA-256 is recorded in
  `data/metadata/dataset_acquisition.json`.
- The extracted source contains 10,464 JPEG images and 10,464 YOLO annotation files.
- The source mapping is verified as `0 BIODEGRADABLE`, `1 CARDBOARD`, `2 GLASS`, `3 METAL`,
  `4 PAPER`, and `5 PLASTIC`.
- The cleaned and processed copies contain 10,443 images/labels and 73,940 valid boxes.
- Independent real-data validation passes, including image decoding, annotation parsing,
  configuration paths, source integrity, and cross-split duplicate checks.
- Training readiness remains **blocked pending owner decisions on 17 annotation disagreements**
  among confirmed duplicate photographs. Visual evidence and recommendations are in
  [`reports/annotation_review/ANNOTATION_CONFLICT_REVIEW.md`](reports/annotation_review/ANNOTATION_CONFLICT_REVIEW.md);
  11 cases require human adjudication and six have a preferred candidate, but all decisions remain
  pending.

See `reports/REAL_DATASET_AUDIT.md`, `reports/EDA_REPORT.md`, and the cleaning, preparation, and
validation reports under `reports/`.

## Dataset source and storage

Source: <https://www.kaggle.com/datasets/viswaprakash1990/garbage-detection>

- `data/raw/original_dataset/`: untouched source ZIP.
- `data/interim/`: extracted source files; do not edit these.
- `data/cleaned/`: source-split copies after documented cleaning.
- `data/processed/`: deterministic `train/val/test` YOLO structure and `data.yaml`.
- `data/metadata/`: acquisition record, source integrity baseline, audit, and preparation metadata.
- `reports/`: real-data tables, figures, visual samples, and reports.

Large datasets and credentials must not be committed.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Kaggle credentials are only needed if acquiring the source archive again. The downloader supports
`KAGGLE_API_TOKEN`, `KAGGLE_USERNAME` plus `KAGGLE_KEY`, or a Kaggle `kaggle.json` file. Never
commit or print credentials.

## Reproduce the audit and preparation

The archive is already present; do not download it again unless it is missing or fails integrity
checks.

```bash
.venv/bin/python scripts/audit_dataset.py \
  --source-dir "data/interim/GARBAGE CLASSIFICATION" \
  --report-dir reports \
  --metadata-dir data/metadata \
  --archive data/raw/original_dataset/garbage-detection.zip

.venv/bin/python scripts/prepare_dataset.py \
  --source-dir "data/interim/GARBAGE CLASSIFICATION" \
  --cleaned-dir data/cleaned \
  --processed-dir data/processed \
  --decisions configs/dataset_quality_decisions.yaml \
  --metadata-dir data/metadata \
  --report-dir reports \
  --replace-existing-generated-files

.venv/bin/python scripts/validate_dataset.py \
  --processed-dir data/processed \
  --config configs/project.yaml \
  --source-dir "data/interim/GARBAGE CLASSIFICATION" \
  --metadata-dir data/metadata \
  --report-dir reports

.venv/bin/python -m pytest -q
```

`--replace-existing-generated-files` only removes stale image/label files from the explicitly
specified generated output directories; unrelated files and all extracted source files are
preserved. Review and update `configs/dataset_quality_decisions.yaml` whenever the source audit
produces a changed pHash candidate set. The preparation step rejects missing or stale decisions.

## Documentation and evidence

- `reports/DATASET_CLASS_MAPPING.md`: source class IDs and meanings.
- `reports/REAL_DATASET_AUDIT.md`: source inventory, annotation format, and quality findings.
- `reports/EDA_REPORT.md`: measured source distributions and chart/table locations.
- `reports/DATA_CLEANING_REPORT.md`: exclusions and annotation-row decisions.
- `reports/DATA_PREPARATION_REPORT.md`: output structure and split statistics.
- `reports/DATA_VALIDATION_REPORT.md`: independent real-data validation.
- `reports/annotation_review/`: source-preserving conflict comparisons, contact sheets, exact
  annotation diffs, and the pending owner decision template.
- `reports/DETAILED_ENGINEERING_ACTIVITY_LOG.md` and `reports/FILE_CHANGELOG.md`: execution
  evidence and change summary.

The future training plan is YOLOv8n initialized from `yolov8n.yaml` with `pretrained=False`.
Training remains out of scope and must wait until the annotation-conflict gate is resolved.
