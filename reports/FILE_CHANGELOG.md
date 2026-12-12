# File Changelog

| Path | Change | Reason/evidence |
|---|---|---|
| `README.md`, `data/README.md` | Updated actual source, pipeline commands, outputs, safety, and readiness | Reproducible real-data preparation instructions |
| `configs/project.yaml` | Recorded the verified six-class mapping and 70/15/15 split targets | Preserve source class semantics and split policy |
| `configs/dataset_quality_decisions.yaml` | Added explicit outcomes for all 54 pHash candidates | Document 21 duplicate, 24 distinct, and 9 group-only outcomes |
| `src/data/audit.py` | Fixed BK-tree radius search across eligible child branches | Corrected audit now finds 54 candidate pairs; regression test added |
| `src/data/preparation.py` | Added duplicate-canonical remapping, conservative candidate grouping, and optional stale generated-file replacement | Prevent split leakage and allow safe deterministic reruns |
| `src/data/validation.py`, `scripts/validate_dataset.py` | Added independent checks of processed images, annotations, manifests, config paths, source integrity, and cross-split candidates | Validate actual prepared data rather than relying on preparation output |
| `scripts/audit_dataset.py` | Updated source-audit rationale and pHash decision reporting | Generated report no longer asserts obsolete duplicate counts |
| `scripts/prepare_dataset.py` | Added `--replace-existing-generated-files` | Rebuild only the generated dataset image/label files on reruns |
| `scripts/analyze_dataset.py`, `tests/test_dataset.py` | Fixed relative source-root handling and stopped silently swallowing image-read failures | Prevented a false zero-image EDA summary; regression test covers relative paths |
| `tests/test_pipeline.py` | Redirected empty-validator test reports to the temporary test directory | Prevented synthetic tests from overwriting real-data validation reports |
| `src/data/preparation.py` | Writes the current cleaning outcome and 17 annotation conflicts to `data/metadata/cleaning_log.json` | Replaced obsolete no-source cleaning status with actual pipeline evidence |
| `scripts/inspect_dataset.py`, `scripts/analyze_dataset.py` | Refreshed actual extracted-source inspection and image-characteristics summary | Replace stale empty-source metadata with 10,464-image evidence |
| `src/acquisition/kaggle.py`, `tests/test_acquisition.py` | Added standalone `KAGGLE_API_TOKEN` handling and coverage | Support the available authenticated acquisition route |
| `src/validation/annotations.py`, `tests/test_annotations.py` | Reject non-finite coordinates and negative class IDs | Ensure annotations meet parser/validator requirements |
| `tests/test_audit.py`, `tests/test_preparation.py` | Added BK-tree sibling-branch, duplicate canonical grouping, and safe stale-output tests | Prevent recurrence of audit and split regressions |
| `reports/REAL_DATASET_AUDIT.md`, `reports/EDA_REPORT.md` | Regenerated measured source inventory, statistics, charts, and samples | Evidence from the real extracted dataset |
| `reports/DATASET_CLASS_MAPPING.md`, `reports/data_dictionary.md` | Documented measured source class IDs and data fields | Keep class mapping and annotation schema explicit |
| `reports/DATA_CLEANING_REPORT.md`, `reports/DATA_PREPARATION_REPORT.md`, `reports/DATA_VALIDATION_REPORT.md` | Updated real cleaning, splits, validation, and readiness gate | Match generated outputs and independent validation |
| `reports/DETAILED_ENGINEERING_ACTIVITY_LOG.md`, `reports/FILE_CHANGELOG.md` | Added execution evidence and this change inventory | Requested final engineering handover artifacts |
| `reports/final_audit/` and legacy status reports | Replaced obsolete no-data/acquisition-blocked claims with measured results | Keep repository documentation consistent |
| `data/cleaned/`, `data/processed/` | Regenerated data copies, manifests, YOLO YAML, and validation output | 10,443 images/labels and 73,940 valid boxes; source remains unchanged |
| `reports/tables/`, `reports/figures/`, `reports/samples/` | Generated real-data tables, figures, annotated examples, suspicious samples, and 54 pair sheets | Real EDA and review evidence |
| `scripts/review_annotation_conflicts.py`, `tests/test_review_annotation_conflicts.py` | Added source-preserving YOLO box comparison, visual rendering, and focused matching/parser tests | Investigate all 17 confirmed duplicate-image annotation disagreements |
| `reports/annotation_review/` | Added 17 side-by-side comparisons, 34 byte-identical source-image copies, five contact sheets, a full box/hash CSV, review findings, and pending owner decisions | Evidence-based recommendations without silently modifying or approving labels |
| `README.md`, `reports/DATA_VALIDATION_REPORT.md`, `reports/DETAILED_ENGINEERING_ACTIVITY_LOG.md` | Linked the review package and recorded the remaining human decision gate | Keep the current readiness blocker and validation scope explicit |

No source image, source annotation, or downloaded archive was modified. No model training,
benchmarking, or pretrained checkpoint work was performed.
