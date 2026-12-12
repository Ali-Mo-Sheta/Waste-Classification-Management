# Detailed Engineering Activity Log

This is the final audit copy of `reports/DETAILED_ENGINEERING_ACTIVITY_LOG.md`.

## Dataset acquisition and source preservation

- Reused the downloaded Kaggle source; no unnecessary redownload was performed.
- Acquisition metadata records a 199,963,613-byte ZIP, SHA-256
  `eadbff8813b43163b6753938a5838f999fcaa7bf8e9cbb97bce606e075763192`, successful ZIP integrity,
  and 20,929 extracted files.
- The extracted-source baseline contains 20,929 files and remains unchanged.

## Real-data audit and EDA

- The source contains 10,464 JPEG images, 10,464 YOLO label files, one YAML file, and 74,073 valid
  bounding boxes. All images decode and are 416x416.
- Missing, empty, and orphan labels, duplicate stems, exact duplicate image hashes, and duplicate
  box rows: 0. Invalid zero-area annotation rows: 17.
- The initial BK-tree near-duplicate search followed only insertion paths. A regression test
  exposed missing sibling-branch matches; the corrected complete radius search found 54 pHash
  candidate pairs, including 18 across source splits.
- Generated real-data tables, figures, annotated examples, suspicious examples, and 54 candidate
  comparison sheets.

## Cleaning and preparation

- Quality decisions: 21 `duplicate`, 24 `distinct_images`, and 9 `group_only` outcomes. Ambiguous
  cases are kept and grouped; pHash alone does not delete data.
- Excluded 21 documented duplicate image copies and 17 zero-area label rows. Source data was not
  changed, and annotations were not merged or fabricated.
- Updated deterministic grouped preparation uses seed 42, 20-fold `StratifiedGroupKFold`, and
  target ratios 70/15/15. Re-runs can replace only stale generated image/label files.
- Prepared 10,443 images/labels and 73,940 boxes. Seventeen duplicate-image pairs have different
  annotation-file hashes and remain a manual review gate.

## Independent validation and testing

- Independent validation: PASS; 10,443 images, 10,443 labels, 73,940 boxes, zero errors, source
  integrity passed, and zero exact or pHash candidate links across output splits.
- Focused regression tests: 6 passed. Full synthetic suite: 22 passed in 11.21s.
- A first optional metric probe found `skimage` unavailable; no dependency was added and the probe
  was performed with existing Pillow/NumPy tooling.
- Fixed the legacy EDA helper's relative-root bug after it produced a false zero-image summary;
  the regression test and real rerun report 10,464 images. Isolated the empty-validator test report
  from the repository reports directory and regenerated the real validation report after testing.
- No model training, benchmarking, pretrained weights, or checkpoint commands were run.
