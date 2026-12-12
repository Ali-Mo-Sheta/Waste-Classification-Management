# Final Engineering Handover

## Status

Real-dataset audit, cleaning, deterministic YOLO preparation, and independent validation have
completed. The processed dataset is structurally validated and has no exact or pHash candidate
overlap across splits. It is **not yet approved for training** because 17 confirmed duplicate-image
pairs have different annotation-file hashes and require human label review.

## Dataset and outputs

- Source: `viswaprakash1990/garbage-detection`; 20,929 extracted files, 10,464 JPEG images,
  10,464 YOLO label files.
- Source quality: all images decode; 74,073 valid source boxes; 17 invalid zero-area annotation
  rows; no missing, empty, or orphan labels.
- Source class IDs/names and measured distributions: `reports/DATASET_CLASS_MAPPING.md`.
- Cleaned/processed: 10,443 images and labels, 73,940 valid boxes.
- Splits: train 7,312 / 52,808 boxes; val 1,565 / 10,139 boxes; test 1,566 / 10,993 boxes.
- Source integrity is checked against the baseline inventory; the source remained unchanged.

## Next required action

Review the 17 label disagreements listed where `decision=duplicate` and
`labels_equal_sha256=False` in `reports/tables/near_duplicate_decisions.csv`. Confirm whether the
canonical label content is valid; do not merge or fabricate annotations. Update the documented
decision only after review, then rerun preparation and independent validation.

Reproduction commands are in the root README and `reports/execution_guide.md`. Model training,
benchmarking, and weights were not used.
