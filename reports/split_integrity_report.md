# Split Integrity Report

The prepared dataset uses deterministic `StratifiedGroupKFold` assignment (seed 42, 20 folds,
target 70/15/15). All 54 source pHash candidate links were grouped before split assignment;
duplicate copies were mapped to their canonical image. Validation found zero exact duplicate
groups and zero pHash candidates crossing output splits.

| Split | Images | Labels | Valid boxes |
|---|---:|---:|---:|
| train | 7,312 | 7,312 | 52,808 |
| val | 1,565 | 1,565 | 10,139 |
| test | 1,566 | 1,566 | 10,993 |

Validation details: `reports/DATA_VALIDATION_REPORT.md`,
`reports/tables/processed_cross_split_near_duplicates.csv`, and
`data/processed/validation_report.json`.
