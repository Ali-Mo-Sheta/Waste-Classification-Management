# Data Directory

The source archive is `raw/original_dataset/garbage-detection.zip`; its Kaggle provenance,
size, SHA-256, and ZIP integrity result are recorded in `metadata/dataset_acquisition.json`.
The archive was extracted under `interim/GARBAGE CLASSIFICATION/`. This source tree is preserved
unchanged and is checked against `metadata/source_integrity_before.json`.

Generated datasets are separate:

- `cleaned/`: source-split image/label copies with invalid zero-area rows and reviewed duplicate
  image copies excluded.
- `processed/`: deterministic `train/images`, `train/labels`, `val/images`, `val/labels`,
  `test/images`, and `test/labels` directories, plus a YOLO-compatible `data.yaml`, manifest,
  preparation metadata, and independent validation report.
- `metadata/`: acquisition and source integrity records, measured audit, preparation log, and
  generated manifests.

Do not edit source data in `interim/` or commit large dataset files or credentials. Reproduce the
pipeline using the commands in the repository README and review quality decisions before changing
or regenerating outputs.
