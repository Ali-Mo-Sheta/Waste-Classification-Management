# Data Preparation Report

- Cleaned dataset: `data/cleaned` (10443 images).
- YOLO-ready dataset: `data/processed` (10443 images and labels).
- Class mapping: `data.yaml` is derived from the source mapping and kept unchanged.
- Split strategy: deterministic `StratifiedGroupKFold`, seed 42, grouped
  reviewed pHash candidates, with target proportions 70% / 15% / 15%.
- The source-provided split files are not changed. The new split was justified by six visually
  confirmed duplicate photographs crossing source splits and severe source test/validation
  class-distribution skew.
- Invalid zero-area boxes were omitted; there was no other label conversion or image alteration.
- The corrected Ultralytics dataset configuration is `data/processed/data.yaml` and uses
  paths relative to its own directory.

| Split | Images | Labels | Valid boxes | Multi-class images |
|---|---:|---:|---:|---:|
| train | 7312 | 7312 | 52808 | 741 |
| val | 1565 | 1565 | 10139 | 163 |
| test | 1566 | 1566 | 10993 | 162 |

Per-class/per-split measurements are in `reports/tables/processed_class_distribution.csv`.
Independent validation is required before training readiness can be claimed.
