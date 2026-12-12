from pathlib import Path

import pytest

from scripts.review_annotation_conflicts import _difference_summary, _read_boxes


def _box(class_id: int, x_center: float) -> dict:
    return {
        "class_id": class_id,
        "class_name": ("BIODEGRADABLE", "CARDBOARD")[class_id],
        "xywh": (x_center, 0.5, 0.4, 0.5),
        "line": 1,
    }


def test_difference_summary_pairs_coordinate_edits_without_hiding_them() -> None:
    summary = _difference_summary(
        [_box(0, 0.5)],
        [_box(0, 0.505)],
    )

    assert summary["coordinate_edits"] == 1
    assert summary["exact_matches"] == 0
    assert summary["only_a"] == 0
    assert summary["only_b"] == 0


def test_difference_summary_keeps_class_disagreements_unmatched() -> None:
    summary = _difference_summary(
        [_box(0, 0.5)],
        [_box(1, 0.5)],
    )

    assert summary["matches"] == []
    assert summary["only_a"] == 1
    assert summary["only_b"] == 1
    assert summary["class_count_deltas"] == {"0": 1, "1": -1}


def test_read_boxes_rejects_non_positive_dimensions(tmp_path: Path) -> None:
    label = tmp_path / "invalid.txt"
    label.write_text("0 0.5 0.5 0 0.2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="non-positive box dimensions"):
        _read_boxes(label, ["BIODEGRADABLE"])
