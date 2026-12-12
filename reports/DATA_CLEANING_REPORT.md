# Data Cleaning Report

The original extracted source was not modified. Cleaned copies are at `data/cleaned`.

- Source images: 10464
- Cleaned images retained: 10443
- Confirmed duplicate image copies excluded: 21
- Invalid/duplicate annotation rows removed from cleaned copies: 17
- Source unreadable images: 0
- Source missing labels: 0
- Source orphan labels: 0
- Source exact duplicate box rows: 0
- Zero-area source annotation rows removed: 17
- Annotation-format conversion: none; source YOLO rows and class IDs were preserved.
- Corrections/invented labels: none.

Fourteen visually confirmed duplicate photographs were reduced to one canonical copy each.
Canonical selection was recorded per pair in `configs/dataset_quality_decisions.yaml`: prefer
the train-split copy across splits, otherwise retain the first source-path candidate. The single
false-positive pHash pair (two visibly different glass bottles) was retained. 17
of the confirmed duplicate pairs had differing annotation-file hashes; the selected original
annotation was retained without merging or inventing boxes. Review these conflicts in
`reports/tables/near_duplicate_decisions.csv` before training.

All 17 invalid source rows had zero width or zero height. Those rows were excluded from cleaned
label copies; all valid source rows were kept. Per-line evidence is in
`reports/tables/annotation_line_decisions.csv`; image exclusions are in
`reports/tables/cleaning_exclusions.csv`.
