# Preprocessing Report

The real source pipeline produced cleaned copies and a YOLO-compatible processed dataset. It
retained original image pixels and class IDs, removed 21 reviewed duplicate image copies, and
excluded 17 zero-area label rows. No annotation format conversion, label merge, or label
fabrication was performed.

Outputs:

- `data/cleaned/`: 10,443 images and matching source-split labels.
- `data/processed/`: 10,443 images/labels and 73,940 valid boxes across deterministic
  train/validation/test splits.
- `data/processed/data.yaml`: valid relative image paths and the source-derived class mapping.

Independent validation passes. Training readiness remains conditional on human review of 17
duplicate-image annotation disagreements.
