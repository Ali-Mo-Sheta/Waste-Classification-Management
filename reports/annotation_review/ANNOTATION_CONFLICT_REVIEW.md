# Annotation Conflict Visual Review

## Scope and guardrails

This package covers all 17 records in `near_duplicate_decisions.csv` with `decision=duplicate` and different annotation SHA-256 hashes. Source images and labels were read only; byte-for-byte copies of the original images and their SHA-256 values are recorded in `annotation_conflicts.csv`. No annotation was changed, merged, or selected, and the preparation/validation pipeline was not rerun.

The pair-level perceptual hash is recomputed from each source image and its Hamming distance is reported. Annotation rows are parsed as YOLO `(class_id, x_center, y_center, width, height)`. Same-class boxes are paired greedily by IoU >= 0.5; exact matches require coordinate equality within 1e-08. A box pair below that threshold is shown as unmatched. The matching is a comparison aid, not a label-correction algorithm.

## How to review

- Open each comparison; orange outlines are from A, blue from B, and green are exact shared boxes.
- Inspect the corresponding original image copies in `source_images/` when overlay occlusion matters.
- Review normalized coordinates and class counts in `annotation_conflicts.csv`.
- Record an explicit decision in `owner_decisions.yaml`. The default for every case is `pending`.
- Do not rerun preparation until all 17 owner decisions have been recorded and the approved choice is applied through the project quality-decision workflow.

## Contact sheets

- [contact_sheet_01.jpg](contact_sheets/contact_sheet_01.jpg)
- [contact_sheet_02.jpg](contact_sheets/contact_sheet_02.jpg)
- [contact_sheet_03.jpg](contact_sheets/contact_sheet_03.jpg)
- [contact_sheet_04.jpg](contact_sheets/contact_sheet_04.jpg)
- [contact_sheet_05.jpg](contact_sheets/contact_sheet_05.jpg)

## Case findings

### AC-01

![AC-01 annotation comparison](comparisons/AC-01_comparison.jpg)

- A image/label: `train/images/glass48_jpg.rf.3f05d67abf5ce7da98f1bc78b6a93ebf.jpg` / `train/labels/glass48_jpg.rf.3f05d67abf5ce7da98f1bc78b6a93ebf.txt`
- B image/label: `train/images/glass4_jpg.rf.8ce0fdf44b993093023df6d51dee15de.jpg` / `train/labels/glass4_jpg.rf.8ce0fdf44b993093023df6d51dee15de.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `4`.
- Box counts: A `1`, B `1`; class counts: A `2 GLASS: 1`, B `2 GLASS: 1`.
- Exact shared boxes: `0`; same-class coordinate edits: `1`; unmatched A/B boxes: `0` / `0`.
- Measured discrepancy: 1 same-class box(es) differ in coordinates; no class-count change. Class counts A: 2 GLASS: 1. Class counts B: 2 GLASS: 1.
- Recommendation: **prefer_a**. A and B cover the same bottle. Their top edges are nearly identical, while A's lower edge ends closer to the visible bottle boundary; the difference is only a few pixels.
- Original image copies: [AC-01 A](source_images/AC-01_a_glass48_jpg.rf.3f05d67abf5ce7da98f1bc78b6a93ebf.jpg), [AC-01 B](source_images/AC-01_b_glass4_jpg.rf.8ce0fdf44b993093023df6d51dee15de.jpg).

### AC-02

![AC-02 annotation comparison](comparisons/AC-02_comparison.jpg)

- A image/label: `train/images/paper1565_jpeg.rf.c01a02bf3a965fa0fb310eec464a21e1.jpg` / `train/labels/paper1565_jpeg.rf.c01a02bf3a965fa0fb310eec464a21e1.txt`
- B image/label: `train/images/paper1664_jpeg.rf.141adb52a7568177f28de95652a4b5f9.jpg` / `train/labels/paper1664_jpeg.rf.141adb52a7568177f28de95652a4b5f9.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `0`.
- Box counts: A `1`, B `1`; class counts: A `4 PAPER: 1`, B `4 PAPER: 1`.
- Exact shared boxes: `0`; same-class coordinate edits: `1`; unmatched A/B boxes: `0` / `0`.
- Measured discrepancy: 1 same-class box(es) differ in coordinates; no class-count change. Class counts A: 4 PAPER: 1. Class counts B: 4 PAPER: 1.
- Recommendation: **human_review**. Both boxes cover the same broad crumpled-paper region and differ only modestly in placement. The rendered comparison does not show a defensible clear winner.
- Original image copies: [AC-02 A](source_images/AC-02_a_paper1565_jpeg.rf.c01a02bf3a965fa0fb310eec464a21e1.jpg), [AC-02 B](source_images/AC-02_b_paper1664_jpeg.rf.141adb52a7568177f28de95652a4b5f9.jpg).

### AC-03

![AC-03 annotation comparison](comparisons/AC-03_comparison.jpg)

- A image/label: `train/images/plastic514_jpg.rf.192adedb706887b631fd85954b671f8a.jpg` / `train/labels/plastic514_jpg.rf.192adedb706887b631fd85954b671f8a.txt`
- B image/label: `train/images/plastic563_jpg.rf.28936a7e7bd64e9f4db87cffd55468a4.jpg` / `train/labels/plastic563_jpg.rf.28936a7e7bd64e9f4db87cffd55468a4.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `0`.
- Box counts: A `6`, B `6`; class counts: A `5 PLASTIC: 6`, B `5 PLASTIC: 6`.
- Exact shared boxes: `3`; same-class coordinate edits: `3`; unmatched A/B boxes: `0` / `0`.
- Measured discrepancy: 3 same-class box(es) differ in coordinates; no class-count change. Class counts A: 5 PLASTIC: 6. Class counts B: 5 PLASTIC: 6.
- Recommendation: **human_review**. Three of six boxes match exactly; the remaining three have small edge shifts around bags. The bag boundaries are irregular and the overlay does not establish which extent is intended.
- Original image copies: [AC-03 A](source_images/AC-03_a_plastic514_jpg.rf.192adedb706887b631fd85954b671f8a.jpg), [AC-03 B](source_images/AC-03_b_plastic563_jpg.rf.28936a7e7bd64e9f4db87cffd55468a4.jpg).

### AC-04

![AC-04 annotation comparison](comparisons/AC-04_comparison.jpg)

- A image/label: `train/images/biodegradable1830_jpeg.rf.b62e40cbfa8a7bd8ba0a27f33865ab47.jpg` / `train/labels/biodegradable1830_jpeg.rf.b62e40cbfa8a7bd8ba0a27f33865ab47.txt`
- B image/label: `valid/images/biodegradable1064_jpg.rf.995f497902b7570b677d43af6eb6e7e7.jpg` / `valid/labels/biodegradable1064_jpg.rf.995f497902b7570b677d43af6eb6e7e7.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `0`.
- Box counts: A `81`, B `77`; class counts: A `0 BIODEGRADABLE: 81`, B `0 BIODEGRADABLE: 77`.
- Exact shared boxes: `0`; same-class coordinate edits: `70`; unmatched A/B boxes: `11` / `7`.
- Measured discrepancy: 70 same-class box(es) are geometrically matched but have different coordinates; 11 unmatched A box(es), 7 unmatched B box(es). Class counts A: 0 BIODEGRADABLE: 81. Class counts B: 0 BIODEGRADABLE: 77.
- Recommendation: **human_review**. The pair differs across a dense 81-versus-77 fruit annotation set. Numerous overlapping boxes make object-by-object correspondence uncertain; review the original labels and full-resolution images.
- Original image copies: [AC-04 A](source_images/AC-04_a_biodegradable1830_jpeg.rf.b62e40cbfa8a7bd8ba0a27f33865ab47.jpg), [AC-04 B](source_images/AC-04_b_biodegradable1064_jpg.rf.995f497902b7570b677d43af6eb6e7e7.jpg).

### AC-05

![AC-05 annotation comparison](comparisons/AC-05_comparison.jpg)

- A image/label: `valid/images/biodegradable1078_jpg.rf.d95507cc01b0093227c24d65feb242bc.jpg` / `valid/labels/biodegradable1078_jpg.rf.d95507cc01b0093227c24d65feb242bc.txt`
- B image/label: `valid/images/biodegradable1153_jpg.rf.110fd524aebdffcd3e74c595c2728495.jpg` / `valid/labels/biodegradable1153_jpg.rf.110fd524aebdffcd3e74c595c2728495.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `0`.
- Box counts: A `1`, B `1`; class counts: A `0 BIODEGRADABLE: 1`, B `0 BIODEGRADABLE: 1`.
- Exact shared boxes: `0`; same-class coordinate edits: `1`; unmatched A/B boxes: `0` / `0`.
- Measured discrepancy: 1 same-class box(es) differ in coordinates; no class-count change. Class counts A: 0 BIODEGRADABLE: 1. Class counts B: 0 BIODEGRADABLE: 1.
- Recommendation: **human_review**. Both single boxes surround the same avocado and differ slightly in position and size. The small silhouette-edge differences are not decisive at the available image resolution.
- Original image copies: [AC-05 A](source_images/AC-05_a_biodegradable1078_jpg.rf.d95507cc01b0093227c24d65feb242bc.jpg), [AC-05 B](source_images/AC-05_b_biodegradable1153_jpg.rf.110fd524aebdffcd3e74c595c2728495.jpg).

### AC-06

![AC-06 annotation comparison](comparisons/AC-06_comparison.jpg)

- A image/label: `valid/images/biodegradable2017_jpeg.rf.2a29353540894a8b124d3aa3444a511e.jpg` / `valid/labels/biodegradable2017_jpeg.rf.2a29353540894a8b124d3aa3444a511e.txt`
- B image/label: `valid/images/biodegradable2250_jpeg.rf.812cb60a65d0bc5ec5521ca6a32ca8bc.jpg` / `valid/labels/biodegradable2250_jpeg.rf.812cb60a65d0bc5ec5521ca6a32ca8bc.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `0`.
- Box counts: A `12`, B `15`; class counts: A `0 BIODEGRADABLE: 12`, B `0 BIODEGRADABLE: 15`.
- Exact shared boxes: `0`; same-class coordinate edits: `10`; unmatched A/B boxes: `2` / `5`.
- Measured discrepancy: 10 same-class box(es) are geometrically matched but have different coordinates; 2 unmatched A box(es), 5 unmatched B box(es). Class counts A: 0 BIODEGRADABLE: 12. Class counts B: 0 BIODEGRADABLE: 15.
- Recommendation: **human_review**. The broccoli pair has 12 versus 15 boxes with overlapping, differently grouped regions. Object-level coverage cannot be reliably reconciled from these overlays alone.
- Original image copies: [AC-06 A](source_images/AC-06_a_biodegradable2017_jpeg.rf.2a29353540894a8b124d3aa3444a511e.jpg), [AC-06 B](source_images/AC-06_b_biodegradable2250_jpeg.rf.812cb60a65d0bc5ec5521ca6a32ca8bc.jpg).

### AC-07

![AC-07 annotation comparison](comparisons/AC-07_comparison.jpg)

- A image/label: `train/images/cardboard287_jpg.rf.94e08cac518cb09db347bc13b7f6e537.jpg` / `train/labels/cardboard287_jpg.rf.94e08cac518cb09db347bc13b7f6e537.txt`
- B image/label: `valid/images/cardboard627_jpg.rf.2115d3492f95bfbacd245a1b0c93c266.jpg` / `valid/labels/cardboard627_jpg.rf.2115d3492f95bfbacd245a1b0c93c266.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `0`.
- Box counts: A `3`, B `3`; class counts: A `1 CARDBOARD: 3`, B `1 CARDBOARD: 3`.
- Exact shared boxes: `0`; same-class coordinate edits: `3`; unmatched A/B boxes: `0` / `0`.
- Measured discrepancy: 3 same-class box(es) differ in coordinates; no class-count change. Class counts A: 1 CARDBOARD: 3. Class counts B: 1 CARDBOARD: 3.
- Recommendation: **human_review**. Both files contain three large CARDBOARD boxes over the same box arrangement, with small boundary shifts. The apparent overlaps make the intended individual-object boundaries ambiguous.
- Original image copies: [AC-07 A](source_images/AC-07_a_cardboard287_jpg.rf.94e08cac518cb09db347bc13b7f6e537.jpg), [AC-07 B](source_images/AC-07_b_cardboard627_jpg.rf.2115d3492f95bfbacd245a1b0c93c266.jpg).

### AC-08

![AC-08 annotation comparison](comparisons/AC-08_comparison.jpg)

- A image/label: `valid/images/glass1259_jpg.rf.1201a28a73aae5bb55e36ed695f530bd.jpg` / `valid/labels/glass1259_jpg.rf.1201a28a73aae5bb55e36ed695f530bd.txt`
- B image/label: `valid/images/glass705_jpg.rf.5f68c1331c2ef187a4b2f72196dda6cb.jpg` / `valid/labels/glass705_jpg.rf.5f68c1331c2ef187a4b2f72196dda6cb.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `2`.
- Box counts: A `1`, B `1`; class counts: A `2 GLASS: 1`, B `2 GLASS: 1`.
- Exact shared boxes: `0`; same-class coordinate edits: `1`; unmatched A/B boxes: `0` / `0`.
- Measured discrepancy: 1 same-class box(es) differ in coordinates; no class-count change. Class counts A: 2 GLASS: 1. Class counts B: 2 GLASS: 1.
- Recommendation: **human_review**. Both single GLASS boxes cover the same jar. The size difference is small and the thin, reflective jar edge does not establish which box better follows the intended boundary.
- Original image copies: [AC-08 A](source_images/AC-08_a_glass1259_jpg.rf.1201a28a73aae5bb55e36ed695f530bd.jpg), [AC-08 B](source_images/AC-08_b_glass705_jpg.rf.5f68c1331c2ef187a4b2f72196dda6cb.jpg).

### AC-09

![AC-09 annotation comparison](comparisons/AC-09_comparison.jpg)

- A image/label: `valid/images/metal708_jpg.rf.fab11a793baab3e9338a198db3b25198.jpg` / `valid/labels/metal708_jpg.rf.fab11a793baab3e9338a198db3b25198.txt`
- B image/label: `valid/images/metal764_jpg.rf.04ebfb22cb7cfa049bc786652823dc22.jpg` / `valid/labels/metal764_jpg.rf.04ebfb22cb7cfa049bc786652823dc22.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `2`.
- Box counts: A `2`, B `2`; class counts: A `3 METAL: 2`, B `3 METAL: 2`.
- Exact shared boxes: `0`; same-class coordinate edits: `2`; unmatched A/B boxes: `0` / `0`.
- Measured discrepancy: 2 same-class box(es) differ in coordinates; no class-count change. Class counts A: 3 METAL: 2. Class counts B: 3 METAL: 2.
- Recommendation: **prefer_a**. Both versions identify the same two METAL cans. A's boxes are slightly tighter around the visible can silhouettes, while B extends farther into background; this remains a recommendation, not approval.
- Original image copies: [AC-09 A](source_images/AC-09_a_metal708_jpg.rf.fab11a793baab3e9338a198db3b25198.jpg), [AC-09 B](source_images/AC-09_b_metal764_jpg.rf.04ebfb22cb7cfa049bc786652823dc22.jpg).

### AC-10

![AC-10 annotation comparison](comparisons/AC-10_comparison.jpg)

- A image/label: `train/images/metal73_jpg.rf.706087b23b0016d79903eaa8ec628f23.jpg` / `train/labels/metal73_jpg.rf.706087b23b0016d79903eaa8ec628f23.txt`
- B image/label: `valid/images/metal812_jpg.rf.016942cfc11df1f5d5c8ee741a47f871.jpg` / `valid/labels/metal812_jpg.rf.016942cfc11df1f5d5c8ee741a47f871.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `0`.
- Box counts: A `5`, B `5`; class counts: A `3 METAL: 5`, B `3 METAL: 5`.
- Exact shared boxes: `0`; same-class coordinate edits: `5`; unmatched A/B boxes: `0` / `0`.
- Measured discrepancy: 5 same-class box(es) differ in coordinates; no class-count change. Class counts A: 3 METAL: 5. Class counts B: 3 METAL: 5.
- Recommendation: **human_review**. Both files contain five METAL boxes over a three-can composition. Several boxes overlap, and the overlay does not make the intended object grouping clear enough to select one annotation set.
- Original image copies: [AC-10 A](source_images/AC-10_a_metal73_jpg.rf.706087b23b0016d79903eaa8ec628f23.jpg), [AC-10 B](source_images/AC-10_b_metal812_jpg.rf.016942cfc11df1f5d5c8ee741a47f871.jpg).

### AC-11

![AC-11 annotation comparison](comparisons/AC-11_comparison.jpg)

- A image/label: `train/images/metal26_jpg.rf.ab59ddfce2b205d33d9d7d14a5b66bd5.jpg` / `train/labels/metal26_jpg.rf.ab59ddfce2b205d33d9d7d14a5b66bd5.txt`
- B image/label: `valid/images/metal910_jpg.rf.799355d344c8b694c4014eb789f82eac.jpg` / `valid/labels/metal910_jpg.rf.799355d344c8b694c4014eb789f82eac.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `0`.
- Box counts: A `6`, B `6`; class counts: A `3 METAL: 6`, B `3 METAL: 6`.
- Exact shared boxes: `0`; same-class coordinate edits: `6`; unmatched A/B boxes: `0` / `0`.
- Measured discrepancy: 6 same-class box(es) differ in coordinates; no class-count change. Class counts A: 3 METAL: 6. Class counts B: 3 METAL: 6.
- Recommendation: **human_review**. Both files contain six METAL boxes over the same six-can arrangement, but every box shifts slightly. No consistent visual advantage is clear across the full set.
- Original image copies: [AC-11 A](source_images/AC-11_a_metal26_jpg.rf.ab59ddfce2b205d33d9d7d14a5b66bd5.jpg), [AC-11 B](source_images/AC-11_b_metal910_jpg.rf.799355d344c8b694c4014eb789f82eac.jpg).

### AC-12

![AC-12 annotation comparison](comparisons/AC-12_comparison.jpg)

- A image/label: `test/images/metal100_jpg.rf.8605f3d87c15f6f37575fa2907d5bc6c.jpg` / `test/labels/metal100_jpg.rf.8605f3d87c15f6f37575fa2907d5bc6c.txt`
- B image/label: `train/images/metal834_jpg.rf.6aaf1971af2cff81013a8e5101a14b20.jpg` / `train/labels/metal834_jpg.rf.6aaf1971af2cff81013a8e5101a14b20.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `0`.
- Box counts: A `3`, B `2`; class counts: A `3 METAL: 3`, B `3 METAL: 2`.
- Exact shared boxes: `0`; same-class coordinate edits: `2`; unmatched A/B boxes: `1` / `0`.
- Measured discrepancy: 2 same-class box(es) are geometrically matched but have different coordinates; 1 unmatched A box(es), 0 unmatched B box(es). Class counts A: 3 METAL: 3. Class counts B: 3 METAL: 2.
- Recommendation: **prefer_b**. The image shows a detached lid above an open can body. B labels those two separated visible objects; A contains those regions plus an additional large box enclosing both, which duplicates their coverage.
- Original image copies: [AC-12 A](source_images/AC-12_a_metal100_jpg.rf.8605f3d87c15f6f37575fa2907d5bc6c.jpg), [AC-12 B](source_images/AC-12_b_metal834_jpg.rf.6aaf1971af2cff81013a8e5101a14b20.jpg).

### AC-13

![AC-13 annotation comparison](comparisons/AC-13_comparison.jpg)

- A image/label: `test/images/metal1028_jpg.rf.bcd1921de5b9a4df22bbcce4e32344b6.jpg` / `test/labels/metal1028_jpg.rf.bcd1921de5b9a4df22bbcce4e32344b6.txt`
- B image/label: `valid/images/metal708_jpg.rf.fab11a793baab3e9338a198db3b25198.jpg` / `valid/labels/metal708_jpg.rf.fab11a793baab3e9338a198db3b25198.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `4`.
- Box counts: A `2`, B `2`; class counts: A `3 METAL: 2`, B `3 METAL: 2`.
- Exact shared boxes: `0`; same-class coordinate edits: `2`; unmatched A/B boxes: `0` / `0`.
- Measured discrepancy: 2 same-class box(es) differ in coordinates; no class-count change. Class counts A: 3 METAL: 2. Class counts B: 3 METAL: 2.
- Recommendation: **prefer_a**. Both files identify the two visible METAL cans. A's boxes end closer to the visible can boundaries; B extends farther beyond the objects. The source pair includes a color-edited image, so confirm before approval.
- Original image copies: [AC-13 A](source_images/AC-13_a_metal1028_jpg.rf.bcd1921de5b9a4df22bbcce4e32344b6.jpg), [AC-13 B](source_images/AC-13_b_metal708_jpg.rf.fab11a793baab3e9338a198db3b25198.jpg).

### AC-14

![AC-14 annotation comparison](comparisons/AC-14_comparison.jpg)

- A image/label: `test/images/paper1538_jpeg.rf.e1aecb33c3e0b03011bba2c1ae8729fc.jpg` / `test/labels/paper1538_jpeg.rf.e1aecb33c3e0b03011bba2c1ae8729fc.txt`
- B image/label: `test/images/paper1610_jpeg.rf.a1bdbcd304ab1651a0ab9d7fc5723bc6.jpg` / `test/labels/paper1610_jpeg.rf.a1bdbcd304ab1651a0ab9d7fc5723bc6.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `0`.
- Box counts: A `1`, B `1`; class counts: A `4 PAPER: 1`, B `4 PAPER: 1`.
- Exact shared boxes: `0`; same-class coordinate edits: `1`; unmatched A/B boxes: `0` / `0`.
- Measured discrepancy: 1 same-class box(es) differ in coordinates; no class-count change. Class counts A: 4 PAPER: 1. Class counts B: 4 PAPER: 1.
- Recommendation: **prefer_a**. Both single PAPER boxes surround the same crumpled-paper item. A's smaller box follows the visible paper more closely; B extends farther into the surrounding white background.
- Original image copies: [AC-14 A](source_images/AC-14_a_paper1538_jpeg.rf.e1aecb33c3e0b03011bba2c1ae8729fc.jpg), [AC-14 B](source_images/AC-14_b_paper1610_jpeg.rf.a1bdbcd304ab1651a0ab9d7fc5723bc6.jpg).

### AC-15

![AC-15 annotation comparison](comparisons/AC-15_comparison.jpg)

- A image/label: `test/images/paper2300_jpg.rf.f935733dabaad3bb86780b11f2c2e1a9.jpg` / `test/labels/paper2300_jpg.rf.f935733dabaad3bb86780b11f2c2e1a9.txt`
- B image/label: `train/images/paper2287_jpg.rf.3c0130a038674d255ecf685c7205e01c.jpg` / `train/labels/paper2287_jpg.rf.3c0130a038674d255ecf685c7205e01c.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `4`.
- Box counts: A `1`, B `1`; class counts: A `4 PAPER: 1`, B `4 PAPER: 1`.
- Exact shared boxes: `0`; same-class coordinate edits: `1`; unmatched A/B boxes: `0` / `0`.
- Measured discrepancy: 1 same-class box(es) differ in coordinates; no class-count change. Class counts A: 4 PAPER: 1. Class counts B: 4 PAPER: 1.
- Recommendation: **prefer_a**. Both single PAPER boxes cover the same brochure. A includes more of the visible upper edge while their lower edges are essentially aligned; the visual evidence slightly favors A.
- Original image copies: [AC-15 A](source_images/AC-15_a_paper2300_jpg.rf.f935733dabaad3bb86780b11f2c2e1a9.jpg), [AC-15 B](source_images/AC-15_b_paper2287_jpg.rf.3c0130a038674d255ecf685c7205e01c.jpg).

### AC-16

![AC-16 annotation comparison](comparisons/AC-16_comparison.jpg)

- A image/label: `test/images/paper1124_jpg.rf.2c376d76614c337a21968137bd72f755.jpg` / `test/labels/paper1124_jpg.rf.2c376d76614c337a21968137bd72f755.txt`
- B image/label: `test/images/paper899_jpg.rf.999e71699de641259b065666937e6c54.jpg` / `test/labels/paper899_jpg.rf.999e71699de641259b065666937e6c54.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `0`.
- Box counts: A `2`, B `2`; class counts: A `4 PAPER: 2`, B `4 PAPER: 2`.
- Exact shared boxes: `0`; same-class coordinate edits: `2`; unmatched A/B boxes: `0` / `0`.
- Measured discrepancy: 2 same-class box(es) differ in coordinates; no class-count change. Class counts A: 4 PAPER: 2. Class counts B: 4 PAPER: 2.
- Recommendation: **human_review**. Both files have two PAPER boxes for the two foam cups, with small shifts on both instances. The isolated cup edges on white backgrounds do not clearly favor either annotation.
- Original image copies: [AC-16 A](source_images/AC-16_a_paper1124_jpg.rf.2c376d76614c337a21968137bd72f755.jpg), [AC-16 B](source_images/AC-16_b_paper899_jpg.rf.999e71699de641259b065666937e6c54.jpg).

### AC-17

![AC-17 annotation comparison](comparisons/AC-17_comparison.jpg)

- A image/label: `test/images/plastic130_jpg.rf.9fee68bd7e84a04bc2ce2c8857ef824d.jpg` / `test/labels/plastic130_jpg.rf.9fee68bd7e84a04bc2ce2c8857ef824d.txt`
- B image/label: `train/images/plastic1058_jpg.rf.6e5b6c9bdfcc525300eb015f339af550.jpg` / `train/labels/plastic1058_jpg.rf.6e5b6c9bdfcc525300eb015f339af550.txt`
- Image SHA-256 equal: `False`; pHash Hamming distance: `0`.
- Box counts: A `2`, B `2`; class counts: A `5 PLASTIC: 2`, B `5 PLASTIC: 2`.
- Exact shared boxes: `0`; same-class coordinate edits: `2`; unmatched A/B boxes: `0` / `0`.
- Measured discrepancy: 2 same-class box(es) differ in coordinates; no class-count change. Class counts A: 5 PLASTIC: 2. Class counts B: 5 PLASTIC: 2.
- Recommendation: **human_review**. Both files contain a bottle box and a separate cap box. The two versions differ by only a few pixels, and the white bottle edge is low-contrast, so human review is needed.
- Original image copies: [AC-17 A](source_images/AC-17_a_plastic130_jpg.rf.9fee68bd7e84a04bc2ce2c8857ef824d.jpg), [AC-17 B](source_images/AC-17_b_plastic1058_jpg.rf.6e5b6c9bdfcc525300eb015f339af550.jpg).

## Decision status

All 17 cases remain unresolved and pending owner review, including the cases with a preferred candidate. A recommendation is not approval. No annotation corrections have been approved. The dataset remains blocked from training-readiness status until the project owner decides these cases and the approved decisions are applied and independently validated.
