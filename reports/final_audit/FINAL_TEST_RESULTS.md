# Final Test Results

## Synthetic test suite

Command:

```bash
.venv/bin/python -m pytest -q
```

Result: **PASS — 22 passed in 11.21s.** This suite covers synthetic annotation parsing and
validation, image discovery, acquisition behavior, pHash candidate search, deterministic grouping,
and stale generated-output handling. It is not a substitute for real-data validation.

Focused regression command:

```bash
.venv/bin/python -m pytest -q tests/test_audit.py tests/test_preparation.py
```

Result: **PASS — 6 passed.** The pHash regression test confirms candidate search checks eligible
sibling branches in the BK-tree.

## Real-data pipeline

- Acquisition: PASS. Archive ZIP integrity passed; 20,929 files extracted.
- Source audit and EDA: PASS. 10,464 images decoded; 74,073 valid source boxes; 17 invalid rows;
  54 pHash candidates.
- Preparation: completed. 10,443 processed images/labels and 73,940 valid boxes.
- Independent validation: **PASS** — 10,443 images, 10,443 labels, 73,940 boxes, zero errors,
  source integrity passed, zero exact or pHash candidate overlaps across output splits.
- Training readiness: `requires_manual_annotation_conflict_review` due to 17 confirmed duplicate
  image pairs with differing annotation-file hashes.

Real-data validation and synthetic tests are separate evidence. No model training, benchmarking,
pretrained weights, or checkpoint use occurred.
