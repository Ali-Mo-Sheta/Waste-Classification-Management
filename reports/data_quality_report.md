# Data Quality Report

The real source audit and processed dataset validation are complete. Current measured results and
the remaining manual annotation review gate are documented in:

- `reports/REAL_DATASET_AUDIT.md`
- `reports/DATA_CLEANING_REPORT.md`
- `reports/DATA_VALIDATION_REPORT.md`

The source contains 10,464 readable images and 17 zero-area annotation rows. The processed dataset
validates structurally with no cross-split duplicate candidates. Training remains blocked until
17 duplicate-image annotation disagreements receive human review.
