# Remaining Tasks

## Required before future model training

1. Human-review the 17 confirmed duplicate-image pairs whose source annotation hashes differ in
   `reports/tables/near_duplicate_decisions.csv`.
2. Confirm canonical labels or make an evidence-based correction using authorized source evidence;
   never merge annotations or invent boxes without review.
3. If any quality decision changes, update `configs/dataset_quality_decisions.yaml`, then rerun the
   source audit, preparation, independent validation, and full test suite.
4. Recheck that source integrity passes and processed split statistics/configuration remain aligned.

## Future stage, outside this data-preparation task

- Train only after the manual annotation-conflict gate is resolved.
- Planned initialization is YOLOv8n from `yolov8n.yaml` with `pretrained=False`.
- Training, benchmarking, architecture comparisons, and weight downloads were not performed here.
