# Data Dictionary

## Source Images

- `path`: Relative path within the extracted source tree.
- `format`: Pillow-decoded image format.
- `width`, `height`: Pixel dimensions.
- `mode`: Pillow image channel mode.
- `aspect_ratio`: Width divided by height.
- `file_size_bytes`: Stored image size.

## YOLO Labels

The source annotation format was verified as YOLO object-detection text rows:
`class_id x_center y_center width height`.

- `class_id`: Integer class index in `reports/DATASET_CLASS_MAPPING.md`.
- `x_center`, `y_center`: Normalized bounding-box center coordinates.
- `width`, `height`: Normalized bounding-box dimensions.
- `line_number`: One-based source annotation line, in the annotation decision manifest.

Normalized coordinates and box boundaries must lie in `[0, 1]`; width and height must be
positive. The cleaned copies exclude the 17 source rows with a zero dimension.

## Processed Outputs

- `data/processed/data.yaml`: YOLO dataset configuration with relative split paths and source
  class names.
- `data/processed/dataset_manifest.json`: Per-image source path, split, image/label paths, hashes,
  and class counts.
- `data/processed/preprocessing_report.json`: Cleaning decisions and split plan.
- `data/processed/validation_report.json`: Independent structural and leakage validation.
- `reports/tables/near_duplicate_decisions.csv`: Candidate-pair decision, canonical image if
  applicable, and whether the annotation file hashes matched.
