# Real Data Quality Report

## Source measurements

- 20,929 extracted files: 10,464 JPEG images, 10,464 YOLO annotation files, and one YAML file.
- 10,464/10,464 images decoded; all are 416x416.
- Missing, empty, and orphan annotation files: 0.
- Valid source boxes: 74,073; invalid rows: 17, all zero-width or zero-height.
- Exact duplicate image pairs: 0; pHash candidates at distance <= 4: 54, including 18 across
  original source splits.
- Duplicate annotation rows within a label file: 0.
- Source integrity and archive-to-extraction checks pass.

## Preparation and validation

The pipeline excluded 21 reviewed duplicate image copies and 17 invalid rows, preserving the
original source. It generated 10,443 cleaned and processed images/labels and 73,940 valid boxes.
Independent validation passes with zero errors and zero pHash candidates crossing output splits.

## Remaining data-quality gate

Seventeen of the confirmed duplicate-image pairs have different annotation-file hashes. Their
source labels were not merged or altered; the canonical source annotation was retained. Human
review is required before training readiness can be approved. See
`reports/tables/near_duplicate_decisions.csv`.
