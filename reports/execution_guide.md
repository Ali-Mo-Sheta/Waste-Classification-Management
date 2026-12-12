# Execution Guide

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Real-data audit and preparation

The source archive and extraction are already present. Do not run acquisition again unless the
archive is missing or fails integrity verification.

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

Audit pHash candidates after each audit run. Every candidate requires a documented decision in
`configs/dataset_quality_decisions.yaml`; preparation rejects missing or stale decisions.
`group_only` retains both files but keeps them in the same split. The replace flag only removes
stale image/label files from the explicitly provided generated output directories.

## Training boundary

This repository task is data preparation only. Do not train or benchmark a model here. Future
training readiness remains blocked until the 17 conflicting duplicate-image annotations have
been reviewed.
