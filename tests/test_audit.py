from pathlib import Path

from PIL import Image

from src.data.audit import _near_duplicate_pairs, audit_source_dataset


def _create_source(root: Path, names: list[str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        f"nc: {len(names)}\n"
        f"names: {names!r}\n",
        encoding="utf-8",
    )
    for split in ("train", "valid", "test"):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir()


def _write_image(path: Path, color: tuple[int, int, int]) -> None:
    Image.new("RGB", (16, 12), color).save(path, format="JPEG")


def test_audit_detects_exact_cross_split_duplicate_and_duplicate_boxes(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _create_source(source, ["BIODEGRADABLE", "PLASTIC"])
    train_image = source / "train/images/sample.jpg"
    valid_image = source / "valid/images/copy.jpg"
    _write_image(train_image, (20, 40, 60))
    valid_image.write_bytes(train_image.read_bytes())
    _write_image(source / "test/images/other.jpg", (200, 30, 80))

    duplicated_box = "0 0.5 0.5 0.2 0.3\n"
    (source / "train/labels/sample.txt").write_text(
        duplicated_box + duplicated_box, encoding="utf-8"
    )
    (source / "valid/labels/copy.txt").write_text(
        "1 0.5 0.5 0.2 0.3\n", encoding="utf-8"
    )
    (source / "test/labels/other.txt").write_text(
        "1 0.5 0.5 0.2 0.3\n", encoding="utf-8"
    )

    audit = audit_source_dataset(source)

    assert audit["counts"]["images"] == 3
    assert audit["counts"]["exact_duplicate_image_pairs"] == 1
    assert audit["counts"]["cross_split_exact_duplicate_pairs"] == 1
    assert audit["counts"]["duplicate_annotation_rows"] == 1
    assert audit["class_distribution"][0]["class_name"] == "BIODEGRADABLE"
    assert audit["class_distribution"][1]["instances"] == 2


def test_audit_reports_non_finite_box_and_orphan_label(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _create_source(source, ["GLASS"])
    _write_image(source / "train/images/bad.jpg", (20, 40, 60))
    (source / "train/labels/bad.txt").write_text(
        "0 nan 0.5 0.2 0.3\n", encoding="utf-8"
    )
    (source / "train/labels/orphan.txt").write_text("", encoding="utf-8")

    audit = audit_source_dataset(source)

    assert audit["counts"]["invalid_annotation_lines"] == 1
    assert audit["counts"]["orphan_labels"] == 1
    assert audit["counts"]["valid_boxes"] == 0
    assert any(error["code"] == "invalid_annotation" for error in audit["errors"])


def test_perceptual_hash_search_checks_sibling_branches() -> None:
    rows = [
        {
            "path": f"train/images/{index}.jpg",
            "split": "train",
            "phash_int": value,
            "sha256": str(index),
            "valid_box_count": 1,
            "class_ids": "0",
            "label_sha256": str(index),
        }
        for index, value in enumerate((0, 15, 1))
    ]

    pairs = _near_duplicate_pairs(rows, threshold=4)

    assert len(pairs) == 3
