# Dataset Audit — `data/cleaned` & Reproducible Stratified Split

**Source:** `viswaprakash1990/garbage-detection` (Roboflow export, CC BY 4.0)  
**Verified Directory:** `data/cleaned/` (preserved untouched)  
**Measurement Script:** `scripts/generate_split_and_eda.py`  
**Raw Measured JSON:** `data/metadata/cleaned_dataset_stats.json`  
**Split Manifest:** `data/metadata/stratified_split_manifest.json`

## 1. Inventory & Integrity Checks

| Metric | Measured Value |
|---|---:|
| Total images | 10,443 |
| Total label files | 10,443 |
| Valid bounding-box instances | 73,940 |
| Missing labels | 0 |
| Orphan labels | 0 |
| Empty label files | 0 |
| Invalid bounding-box rows | 0 |
| Out-of-range class IDs | 0 |
| Multi-class images | 1,066 (10.2%) |
| Decoded image format | JPEG (10,443 / 10,443) |
| Image dimensions | 416 × 416 px (10,443 / 10,443) |
| File size (bytes) | min 4,188 / median 16,569 / mean 19,154.6 / max 67,006 |

No `TRASH` class exists or is introduced. The 6 verified classes are:
`0: BIODEGRADABLE`, `1: CARDBOARD`, `2: GLASS`, `3: METAL`, `4: PAPER`, `5: PLASTIC`.

## 2. Bounding-Box & Density Statistics (Normalized `[0, 1]`)

| Statistic | Min | P25 | Median | Mean | P75 | P95 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Box width | 0.0036 | 0.0697 | 0.1346 | 0.2302 | 0.2909 | 0.8269 | 1.0000 |
| Box height | 0.0036 | 0.0745 | 0.1466 | 0.2461 | 0.3173 | 0.8486 | 1.0000 |
| Box area | 0.000023 | 0.0055 | 0.0199 | 0.0999 | 0.0882 | 0.5476 | 0.9952 |
| Objects / image | 1 | 1 | 2 | 7.08 | 5 | 32 | 358 |

**Key takeaway:** Half of all waste annotations occupy **less than 2% of image area**, motivating our controlled experiment increasing input resolution from native `416×416` (`exp01_baseline`) to `640×640` (`exp02_res640_adamw_cos`, `exp03_res640_sgd_aug`).

## 3. Original `data/cleaned/` Split Skew (Why We Do Not Evaluate Directly on It)

| Split | Images | Boxes | BIODEGRADABLE | CARDBOARD | GLASS | METAL | PAPER | PLASTIC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 7,321 | 51,593 | 1,603 (31,714) | 1,053 (3,385) | 1,878 (5,428) | 1,328 (3,948) | 1,237 (2,978) | 1,018 (4,140) |
| `valid` | 2,090 | 18,800 | 673 (13,539) | 437 (1,288) | 804 (2,379) | 395 (1,347) | **15 (33)** | **91 (214)** |
| `test` | 1,032 | 3,547 | **8 (49)** | **11 (20)** | **0 (0)** | 170 (528) | 508 (1,367) | 353 (1,583) |

**Critical limitations of the original split:**
- **`GLASS` is completely absent (`0` images, `0` boxes) from `data/cleaned/test/`.** Test performance for `GLASS` cannot be measured on the original test split.
- `BIODEGRADABLE` (8 imgs) and `CARDBOARD` (11 imgs) are severely underrepresented in `data/cleaned/test/`.
- `PAPER` (15 imgs, 33 boxes) and `PLASTIC` (91 imgs) are severely underrepresented in `data/cleaned/valid/`, making validation-based model selection unreliable.

## 4. Reproducible `StratifiedGroupKFold` 70/15/15 Split (Used for All Experiments)

Without modifying `data/cleaned/`, we generated `data/metadata/stratified_split_manifest.json` (`n_splits=20`, `seed=42`, `14` train / `3` val / `3` test), grouping connected `group_only`/`duplicate` pHash pairs from `configs/dataset_quality_decisions.yaml`. **Leaked groups: `0`.**

| Split | Images | Share | Boxes | Multi-Class | BIODEGRADABLE | CARDBOARD | GLASS | METAL | PAPER | PLASTIC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 7,309 | 70.0% | 51,786 | 724 | 1,597 (32,016) | 1,044 (3,199) | 1,876 (5,323) | 1,316 (3,913) | 1,236 (3,200) | 1,013 (4,135) |
| `val` | 1,567 | 15.0% | 11,439 | 161 | 342 (6,991) | 226 (697) | 402 (1,122) | 285 (1,060) | 261 (623) | 224 (946) |
| `test` | 1,567 | 15.0% | 10,715 | 181 | 345 (6,295) | 231 (797) | 404 (1,362) | 292 (850) | 263 (555) | 225 (856) |

Cells show `images (boxes)`.

## 5. Class Imbalance Analysis

- **Instance-level imbalance (~10:1):** `BIODEGRADABLE` accounts for `45,302 / 73,940` boxes (**61.3%**) because organic scenes often contain dozens to hundreds of clustered items (up to 358 boxes/image). Meanwhile `PAPER` has 4,378 boxes (5.9%) and `CARDBOARD` has 4,693 boxes (6.3%).
- **Image-level balance (< 2:1):** Across the 10,443 images, every class appears in 1,462–2,682 images.
- **Mitigation strategy:** Stratified splitting ensures all 6 classes are balanced across train/val/test; `exp03_res640_sgd_aug` adds geometric/composition augmentations (`degrees`, `translate`, `mixup`, `copy_paste`) to improve generalization on minority classes. We deliberately avoid oversampling/duplicating images across splits.

## 6. Known Data-Quality Limitations

- **17 duplicate-image annotation hash disagreements** remain documented in `reports/annotation_review/ANNOTATION_CONFLICT_REVIEW.md` (already deduplicated to one canonical image each in `data/cleaned/`).
- **Dataset labeling noise:** As noted in the source audit, a subset of foam cups/containers are labeled under `PAPER` in the original Roboflow dataset.

## 7. Generated EDA Figures

Generated locally under `reports/figures/`:
- `reports/figures/class_distribution.png`
- `reports/figures/split_comparison.png`
- `reports/figures/bounding_box_distributions.png`
- `reports/figures/objects_per_image.png`
