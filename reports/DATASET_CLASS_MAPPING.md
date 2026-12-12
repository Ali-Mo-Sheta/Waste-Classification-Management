# Dataset Class Mapping

The mapping below was read from the extracted source `data.yaml` and verified against the YOLO
annotation class IDs and the processed dataset configuration. IDs are zero-based and preserved
without renumbering.

| Class ID | Source name | Source images containing class | Source instances | Instance share |
|---:|---|---:|---:|---:|
| 0 | BIODEGRADABLE | 2,287 | 45,395 | 61.3% |
| 1 | CARDBOARD | 1,502 | 4,696 | 6.3% |
| 2 | GLASS | 2,684 | 7,809 | 10.5% |
| 3 | METAL | 1,898 | 5,841 | 7.9% |
| 4 | PAPER | 1,768 | 4,387 | 5.9% |
| 5 | PLASTIC | 1,464 | 5,945 | 8.0% |

The source contains 74,073 valid annotation rows before cleaning; the 17 invalid zero-area rows
are excluded from the prepared outputs. The source instance distribution is imbalanced:
`BIODEGRADABLE` contributes 61.3% of valid instances. No class mapping was inferred from filenames
or invented during preparation.

The mapping is also stored in `configs/project.yaml`, `data/cleaned/data.yaml`, and
`data/processed/data.yaml`. Detailed distributions are in `reports/tables/class_distribution.csv`
and `reports/tables/processed_class_distribution.csv`.
