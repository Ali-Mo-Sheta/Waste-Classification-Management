# Real Dataset Audit

## Dataset and method

- Dataset: `viswaprakash1990/garbage-detection`
- Source root: `/workspaces/Waste-Classification-Management/data/interim/GARBAGE CLASSIFICATION`
- Annotation format: YOLO object-detection text rows (`class_id x_center y_center width height`), confirmed by inspecting files.
- Source class mapping: `data.yaml`, `nc=6`, Roboflow-declared license: `CC BY 4.0`.
- Source split folders: `train`, `valid`, and `test`; source files are preserved as supplied.
- The processed output is re-split deterministically 70/15/15 with grouped stratification. The
  reviewed pHash candidate links are kept within a single split, and source class balance is
  considered during assignment.
- Source split path notes:
- Source YAML `train` path `../train/images` does not resolve from the YAML location; actual files were found in the extracted `train` split directory.
- Source YAML `val` path `../valid/images` does not resolve from the YAML location; actual files were found in the extracted `valid` split directory.
- Source YAML `test` path `../test/images` does not resolve from the YAML location; actual files were found in the extracted `test` split directory.

## Measured inventory

- Extracted files: 20929
- Images: 10464 (10464 fully decoded; 0 unreadable)
- Pillow-decoded formats: JPEG: 10464
- File extensions: .jpg: 10464, .txt: 10464, .yaml: 1
- Annotation files: 10464
- Valid bounding-box instances: 74073
- Missing annotations: 0
- Empty annotation files: 0
- Orphan annotation files: 0
- Duplicate image stems: 0
- Exact duplicate image pairs: 0 (cross-split: 0)
- Perceptual near-duplicate candidates (pHash Hamming distance <= 4): 54 (cross-split: 18; see `configs/dataset_quality_decisions.yaml` for pair decisions; pHash alone does not trigger deletion)
- Duplicate bounding-box rows in labels: 0
- Duplicate annotation-content groups across files: 68 (reported for review; not automatically removed)

## Class mapping and distribution

| ID | Name | Images containing class | Valid instances | Instance share |
|---:|---|---:|---:|---:|
| 0 | BIODEGRADABLE | 2287 | 45395 | 61.3% |
| 1 | CARDBOARD | 1502 | 4696 | 6.3% |
| 2 | GLASS | 2684 | 7809 | 10.5% |
| 3 | METAL | 1898 | 5841 | 7.9% |
| 4 | PAPER | 1768 | 4387 | 5.9% |
| 5 | PLASTIC | 1464 | 5945 | 8.0% |

## Source split counts

| Split | Images | Label files | Valid boxes | Missing labels | Orphan labels |
|---|---:|---:|---:|---:|---:|
| train | 7324 | 7324 | 51601 | 0 | 0 |
| val | 2098 | 2098 | 18910 | 0 | 0 |
| test | 1042 | 1042 | 3562 | 0 | 0 |

## Issues

| Finding | Count |
|---|---:|
| invalid_annotation | 17 |

Warnings: 3. See `reports/tables/source_warnings.csv` and `reports/tables/invalid_annotations.csv` for details.

## EDA outputs

- `reports/figures/image_dimensions.png`
- `reports/figures/aspect_ratio_distribution.png`
- `reports/figures/class_distribution.png`
- `reports/figures/bounding_box_distributions.png`
- `reports/figures/bounding_box_width_height.png`
- `reports/figures/objects_per_image.png`
- `reports/figures/class_cooccurrence.png`

Annotated source samples:
- Class 0 (BIODEGRADABLE): `reports/samples/annotated/class_0_biodegradable.jpg` from `train/images/biodegradable1001_jpg.rf.7903fa84ae12e27e6ee0149bdeeb1876.jpg`
- Class 2 (GLASS): `reports/samples/annotated/class_2_glass.jpg` from `train/images/biodegradable1055_jpg.rf.776c6232ca670f1b6dbd96048aaa61bc.jpg`
- Class 3 (METAL): `reports/samples/annotated/class_3_metal.jpg` from `train/images/biodegradable1055_jpg.rf.776c6232ca670f1b6dbd96048aaa61bc.jpg`
- Class 1 (CARDBOARD): `reports/samples/annotated/class_1_cardboard.jpg` from `train/images/biodegradable1194_jpg.rf.04c920781701ea24842c27b93aadef01.jpg`
- Class 5 (PLASTIC): `reports/samples/annotated/class_5_plastic.jpg` from `train/images/biodegradable1210_jpg.rf.1345dece925ab7ad3fa964eba6d09254.jpg`
- Class 4 (PAPER): `reports/samples/annotated/class_4_paper.jpg` from `train/images/biodegradable1226_jpg.rf.55230f0fd75804ffca224e5a55fee67f.jpg`

Suspicious annotation samples:
- `reports/samples/suspicious/invalid_01_biodegradable1465_jpg.rf.6554b314de4df3aed0117f0283e9df7f.jpg` from `train/images/biodegradable1465_jpg.rf.6554b314de4df3aed0117f0283e9df7f.jpg`: line 54: zero or negative box dimension
- `reports/samples/suspicious/invalid_02_biodegradable1740_jpg.rf.5f00e1157464c17341765a596a148298.jpg` from `train/images/biodegradable1740_jpg.rf.5f00e1157464c17341765a596a148298.jpg`: line 64: zero or negative box dimension
- `reports/samples/suspicious/invalid_03_biodegradable1998_jpeg.rf.17921ee65cee3e00f10a24d639dff35b.jpg` from `train/images/biodegradable1998_jpeg.rf.17921ee65cee3e00f10a24d639dff35b.jpg`: line 261: zero or negative box dimension
- `reports/samples/suspicious/invalid_04_biodegradable2012_jpeg.rf.f157a4549b3da5de53b7d15eb8ed051d.jpg` from `train/images/biodegradable2012_jpeg.rf.f157a4549b3da5de53b7d15eb8ed051d.jpg`: line 26: zero or negative box dimension
- `reports/samples/suspicious/invalid_05_biodegradable366_jpg.rf.09e6cd29dee38feb3b4df80653e5fb0f.jpg` from `train/images/biodegradable366_jpg.rf.09e6cd29dee38feb3b4df80653e5fb0f.jpg`: line 18: zero or negative box dimension
- `reports/samples/suspicious/invalid_06_biodegradable419_jpg.rf.3cb6ccbe84af9a0d1a083252e479def4.jpg` from `train/images/biodegradable419_jpg.rf.3cb6ccbe84af9a0d1a083252e479def4.jpg`: line 32: zero or negative box dimension
- `reports/samples/suspicious/invalid_07_biodegradable421_jpg.rf.0d8bc76989848c2d9173e3c49c133867.jpg` from `train/images/biodegradable421_jpg.rf.0d8bc76989848c2d9173e3c49c133867.jpg`: line 94: zero or negative box dimension
- `reports/samples/suspicious/invalid_08_cardboard895_jpg.rf.9fe0d5e9a4d71705fa33323a01dcc534.jpg` from `train/images/cardboard895_jpg.rf.9fe0d5e9a4d71705fa33323a01dcc534.jpg`: line 3: zero or negative box dimension
- `reports/samples/suspicious/invalid_09_paper1805_jpeg.rf.3cbe8e415d51c085ff0165a12cea5880.jpg` from `train/images/paper1805_jpeg.rf.3cbe8e415d51c085ff0165a12cea5880.jpg`: line 1: zero or negative box dimension
- `reports/samples/suspicious/invalid_10_paper787_jpg.rf.a776cf355b31868a4cfda6ff51850600.jpg` from `train/images/paper787_jpg.rf.a776cf355b31868a4cfda6ff51850600.jpg`: line 1: zero or negative box dimension
- `reports/samples/suspicious/invalid_11_biodegradable1145_jpg.rf.b9e1cd4bc10c262d5314e200e0589b13.jpg` from `valid/images/biodegradable1145_jpg.rf.b9e1cd4bc10c262d5314e200e0589b13.jpg`: line 58: zero or negative box dimension
- `reports/samples/suspicious/invalid_12_biodegradable1214_jpg.rf.4eda27606038a69880d17b5b05f0e406.jpg` from `valid/images/biodegradable1214_jpg.rf.4eda27606038a69880d17b5b05f0e406.jpg`: line 76: zero or negative box dimension

Perceptual-duplicate comparison sheets:
- Pair 1: `reports/samples/near_duplicates/pair_01.jpg` (train / train, pHash distance 4)
- Pair 2: `reports/samples/near_duplicates/pair_02.jpg` (train / train, pHash distance 4)
- Pair 3: `reports/samples/near_duplicates/pair_03.jpg` (train / train, pHash distance 4)
- Pair 4: `reports/samples/near_duplicates/pair_04.jpg` (train / train, pHash distance 4)
- Pair 5: `reports/samples/near_duplicates/pair_05.jpg` (train / train, pHash distance 2)
- Pair 6: `reports/samples/near_duplicates/pair_06.jpg` (train / train, pHash distance 4)
- Pair 7: `reports/samples/near_duplicates/pair_07.jpg` (train / train, pHash distance 4)
- Pair 8: `reports/samples/near_duplicates/pair_08.jpg` (train / train, pHash distance 2)
- Pair 9: `reports/samples/near_duplicates/pair_09.jpg` (train / train, pHash distance 4)
- Pair 10: `reports/samples/near_duplicates/pair_10.jpg` (train / train, pHash distance 4)
- Pair 11: `reports/samples/near_duplicates/pair_11.jpg` (train / train, pHash distance 2)
- Pair 12: `reports/samples/near_duplicates/pair_12.jpg` (train / train, pHash distance 2)
- Pair 13: `reports/samples/near_duplicates/pair_13.jpg` (train / train, pHash distance 4)
- Pair 14: `reports/samples/near_duplicates/pair_14.jpg` (train / train, pHash distance 4)
- Pair 15: `reports/samples/near_duplicates/pair_15.jpg` (train / train, pHash distance 4)
- Pair 16: `reports/samples/near_duplicates/pair_16.jpg` (train / train, pHash distance 2)
- Pair 17: `reports/samples/near_duplicates/pair_17.jpg` (train / train, pHash distance 0)
- Pair 18: `reports/samples/near_duplicates/pair_18.jpg` (train / train, pHash distance 4)
- Pair 19: `reports/samples/near_duplicates/pair_19.jpg` (train / train, pHash distance 2)
- Pair 20: `reports/samples/near_duplicates/pair_20.jpg` (train / train, pHash distance 4)
- Pair 21: `reports/samples/near_duplicates/pair_21.jpg` (train / train, pHash distance 0)
- Pair 22: `reports/samples/near_duplicates/pair_22.jpg` (train / val, pHash distance 0)
- Pair 23: `reports/samples/near_duplicates/pair_23.jpg` (val / val, pHash distance 0)
- Pair 24: `reports/samples/near_duplicates/pair_24.jpg` (val / val, pHash distance 0)
- Pair 25: `reports/samples/near_duplicates/pair_25.jpg` (val / val, pHash distance 2)
- Pair 26: `reports/samples/near_duplicates/pair_26.jpg` (train / val, pHash distance 0)
- Pair 27: `reports/samples/near_duplicates/pair_27.jpg` (train / val, pHash distance 4)
- Pair 28: `reports/samples/near_duplicates/pair_28.jpg` (train / val, pHash distance 4)
- Pair 29: `reports/samples/near_duplicates/pair_29.jpg` (train / val, pHash distance 4)
- Pair 30: `reports/samples/near_duplicates/pair_30.jpg` (train / val, pHash distance 4)
- Pair 31: `reports/samples/near_duplicates/pair_31.jpg` (val / val, pHash distance 4)
- Pair 32: `reports/samples/near_duplicates/pair_32.jpg` (train / val, pHash distance 4)
- Pair 33: `reports/samples/near_duplicates/pair_33.jpg` (train / val, pHash distance 2)
- Pair 34: `reports/samples/near_duplicates/pair_34.jpg` (val / val, pHash distance 2)
- Pair 35: `reports/samples/near_duplicates/pair_35.jpg` (train / val, pHash distance 2)
- Pair 36: `reports/samples/near_duplicates/pair_36.jpg` (val / val, pHash distance 2)
- Pair 37: `reports/samples/near_duplicates/pair_37.jpg` (train / val, pHash distance 0)
- Pair 38: `reports/samples/near_duplicates/pair_38.jpg` (train / val, pHash distance 0)
- Pair 39: `reports/samples/near_duplicates/pair_39.jpg` (train / test, pHash distance 0)
- Pair 40: `reports/samples/near_duplicates/pair_40.jpg` (val / test, pHash distance 4)
- Pair 41: `reports/samples/near_duplicates/pair_41.jpg` (val / test, pHash distance 4)
- Pair 42: `reports/samples/near_duplicates/pair_42.jpg` (test / test, pHash distance 0)
- Pair 43: `reports/samples/near_duplicates/pair_43.jpg` (test / test, pHash distance 0)
- Pair 44: `reports/samples/near_duplicates/pair_44.jpg` (test / test, pHash distance 4)
- Pair 45: `reports/samples/near_duplicates/pair_45.jpg` (test / test, pHash distance 2)
- Pair 46: `reports/samples/near_duplicates/pair_46.jpg` (train / test, pHash distance 4)
- Pair 47: `reports/samples/near_duplicates/pair_47.jpg` (test / test, pHash distance 4)
- Pair 48: `reports/samples/near_duplicates/pair_48.jpg` (test / test, pHash distance 0)
- Pair 49: `reports/samples/near_duplicates/pair_49.jpg` (test / test, pHash distance 4)
- Pair 50: `reports/samples/near_duplicates/pair_50.jpg` (test / test, pHash distance 4)
- Pair 51: `reports/samples/near_duplicates/pair_51.jpg` (train / test, pHash distance 4)
- Pair 52: `reports/samples/near_duplicates/pair_52.jpg` (train / test, pHash distance 0)
- Pair 53: `reports/samples/near_duplicates/pair_53.jpg` (test / test, pHash distance 2)
- Pair 54: `reports/samples/near_duplicates/pair_54.jpg` (train / test, pHash distance 2)

No source file was modified during this audit. Full per-image and per-box measurements are in `reports/tables/`.
