# Data Validation Report

- Result: **PASS**
- Processed images: 10443
- Annotation files: 10443
- Valid bounding-box instances: 73940
- Manifest box total: 73940
- Exact cross-split duplicate image groups: 0
- Perceptual near-duplicate candidates (threshold <= 4): 32
- Cross-split perceptual duplicate candidates: 0
- Dataset config valid: True
- Source integrity: True
- Future training readiness: `requires_manual_annotation_conflict_review`

## Annotation conflict decision gate

The 17 confirmed duplicate-image pairs with different annotation hashes now have visual evidence
and recommendations in `annotation_review/ANNOTATION_CONFLICT_REVIEW.md`. Eleven cases are
marked for human adjudication; six have a preferred candidate, but every owner decision is still
`pending` in `annotation_review/owner_decisions.yaml`. The structural validation result below
predates those decisions and remains a PASS for the prepared files only; training readiness is
still blocked. Preparation and validation were not rerun because no decisions have been approved.

## Split totals

| Split | Images | Labels | Valid boxes |
|---|---:|---:|---:|
| train | 7312 | 7312 | 52808 |
| val | 1565 | 1565 | 10139 |
| test | 1566 | 1566 | 10993 |

## Checks and errors

Each processed image was fully decoded, matched to a label path, parsed for finite normalized
boxes and class IDs, compared with the processing manifest, and checked for exact and perceptual
cross-split overlap. Dataset and project YAML class mappings and split paths were checked.

- None.
