from pathlib import Path

from src.validation.annotations import parse_yolo_label, validate_yolo_dataset


def test_valid_yolo_annotation(tmp_path: Path) -> None:
    label = tmp_path / "sample.txt"
    label.write_text("0 0.5 0.5 0.2 0.3\n", encoding="utf-8")
    result = parse_yolo_label(label, class_count=6)
    assert not result.errors
    assert len(result.boxes) == 1


def test_invalid_class_and_bounds_are_reported(tmp_path: Path) -> None:
    label = tmp_path / "sample.txt"
    label.write_text("6 1.2 0.5 -0.1 0.3\n", encoding="utf-8")
    result = parse_yolo_label(label, class_count=6)
    assert any("invalid class id" in error for error in result.errors)
    assert any("coordinates outside" in error for error in result.errors)
    assert any("zero or negative" in error for error in result.errors)


def test_non_finite_coordinates_are_rejected(tmp_path: Path) -> None:
    label = tmp_path / "sample.txt"
    label.write_text("0 nan 0.5 0.2 0.3\n", encoding="utf-8")
    result = parse_yolo_label(label, class_count=6)
    assert any("non-finite coordinate" in error for error in result.errors)


def test_negative_class_id_is_rejected_without_class_count(tmp_path: Path) -> None:
    label = tmp_path / "sample.txt"
    label.write_text("-1 0.5 0.5 0.2 0.3\n", encoding="utf-8")
    result = parse_yolo_label(label)
    assert any("invalid class id" in error for error in result.errors)


def test_image_label_correspondence(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (images / "a.jpg").touch()
    (labels / "a.txt").write_text("", encoding="utf-8")
    (images / "missing.jpg").touch()
    result = validate_yolo_dataset([images / "a.jpg", images / "missing.jpg"], labels, 6)
    assert result["image_count"] == 2
    assert result["missing_labels"] == 1
    assert result["images_without_objects"] == 1
