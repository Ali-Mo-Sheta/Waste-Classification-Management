# Detailed Engineering Activity Log

## Dataset acquisition and source preservation

- Used the already downloaded Kaggle source; did not redownload it.
- Acquisition metadata records a 199,963,613-byte ZIP, SHA-256
  `eadbff8813b43163b6753938a5838f999fcaa7bf8e9cbb97bce606e075763192`, successful ZIP integrity,
  and 20,929 extracted files.
- Captured/checked the extracted-source inventory at `data/metadata/source_integrity_before.json`.

## Real-data audit and EDA

- Executed `scripts/audit_dataset.py` against the extracted source and verified the archive
  extraction. The source has 10,464 JPEG images, 10,464 YOLO label files, one YAML file, and
  74,073 valid bounding boxes.
- All images decode and are 416x416. No missing, empty, or orphan labels, duplicate stems, exact
  duplicate image hashes, or duplicate box rows were found.
- Found 17 invalid zero-area annotation rows and 54 pHash candidate pairs at distance <= 4,
  including 18 across the source-provided splits.
- The first audit implementation's BK-tree search checked only the insertion path. A regression
  test demonstrated missed sibling-branch candidates; the complete radius search now traverses
  all eligible BK-tree edges. The corrected audit reports all 54 candidate pairs.
- Generated real-data tables, figures, annotated examples, suspicious examples, and 54
  near-duplicate comparison sheets under `reports/`.

## Cleaning and preparation

- Added explicit candidate decisions: 21 `duplicate`, 24 `distinct_images`, and 9 `group_only`.
  Uncertain candidates are retained and grouped; pHash alone does not remove a sample.
- Excluded 21 documented duplicate image copies and 17 zero-area label rows. Source data was not
  changed, and canonical labels were not merged or fabricated.
- Updated preparation to map repeated duplicate decisions to canonical images and group every
  candidate edge for split assignment. Added an explicit flag to replace only stale generated
  image/label files on reruns; unrelated output files and source files are preserved.
- Prepared 10,443 cleaned and processed images/labels with 73,940 boxes. The deterministic grouped
  split uses seed 42 and targets 70/15/15.
- Seventeen confirmed duplicate-image pairs have different label-file hashes. Their annotation
  disagreements remain documented and are a manual training-readiness gate.

## Independent validation

Executed `scripts/validate_dataset.py` on the processed output with the source integrity check.
Result: PASS, 10,443 images, 10,443 labels, 73,940 boxes, zero errors, zero exact cross-split
duplicates, and zero pHash candidates crossing output splits. The validator reports
`requires_manual_annotation_conflict_review` for training readiness.

## Annotation conflict visual review

- Generated `reports/annotation_review/` for the 17 duplicate-image pairs whose label hashes differ.
- Recomputed source image SHA-256 and pHash values; all 17 image SHA pairs differ while their
  pHash Hamming distances match the audit candidate table. Parsed and compared every YOLO box,
  class ID/name, coordinate, line, and count.
- Produced 17 side-by-side overlays, five contact-sheet pages, byte-identical copies of the 34
  original pair images, a detailed CSV, per-case visual findings, and a structured owner decision
  template. Six candidates are recommended (five A, one B); 11 cases are explicitly marked
  `human_review`. All 17 owner decisions remain pending.
- Rehashed the complete extracted source against `data/metadata/source_integrity_before.json`:
  20,929 expected/actual files, zero missing, extra, or changed files.
- Did not alter source labels, update quality decisions, rerun preparation/validation, or claim
  training readiness because no owner approvals were recorded.

## Verification commands and encountered issues

- Focused regression tests: `.venv/bin/python -m pytest -q tests/test_audit.py tests/test_preparation.py`
  — 6 passed.
- A first optional similarity-metric probe could not import `skimage`; no dependency was added.
  The review-prioritization probe was rerun with installed Pillow and NumPy.
- The legacy EDA helper initially reported zero images because it compared resolved image paths
  with a relative root and swallowed the mismatch. It now resolves the source root and surfaces
  image-read failures; its regression test and real rerun report all 10,464 images.
- An empty-validator test initially overwrote the real validation markdown in `reports/`; the
  test now writes under its temporary directory, and the final real validation report was
  regenerated after the full test suite.
- No model-training, model-benchmark, pretrained-weight, or checkpoint command was run.

Full-suite results are recorded in `reports/final_audit/FINAL_TEST_RESULTS.md`.

The focused annotation-review test module passes 3 tests. The review generator completed with
17 conflicts, 17 comparison images, five contact sheets, and source-file hash checks passing.
