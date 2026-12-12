from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Box:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float
    line_number: int


@dataclass(frozen=True)
class AnnotationResult:
    boxes: tuple[Box, ...]
    errors: tuple[str, ...]


def parse_yolo_label(path: Path, class_count: int | None = None) -> AnnotationResult:
    boxes: list[Box] = []
    errors: list[str] = []
    if not path.exists():
        return AnnotationResult(tuple(boxes), ("missing_label_file",))
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        return AnnotationResult(tuple(boxes), (f"unreadable_label:{exc}",))

    for line_number, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"line {line_number}: expected 5 fields, got {len(parts)}")
            continue
        try:
            class_id = int(parts[0])
            x_center, y_center, width, height = map(float, parts[1:])
        except ValueError:
            errors.append(f"line {line_number}: malformed numeric fields")
            continue
        if class_id < 0 or (class_count is not None and class_id >= class_count):
            errors.append(f"line {line_number}: invalid class id {class_id}")
        if not all(
            math.isfinite(value)
            for value in (x_center, y_center, width, height)
        ):
            errors.append(f"line {line_number}: non-finite coordinate")
            boxes.append(Box(class_id, x_center, y_center, width, height, line_number))
            continue
        if not all(0.0 <= value <= 1.0 for value in (x_center, y_center, width, height)):
            errors.append(f"line {line_number}: coordinates outside normalized [0,1] range")
        if width <= 0 or height <= 0:
            errors.append(f"line {line_number}: zero or negative box dimension")
        if x_center - width / 2 < 0 or x_center + width / 2 > 1:
            errors.append(f"line {line_number}: box exceeds horizontal image boundary")
        if y_center - height / 2 < 0 or y_center + height / 2 > 1:
            errors.append(f"line {line_number}: box exceeds vertical image boundary")
        boxes.append(Box(class_id, x_center, y_center, width, height, line_number))
    return AnnotationResult(tuple(boxes), tuple(errors))


def validate_yolo_dataset(
    image_paths: list[Path],
    label_root: Path,
    class_count: int | None = None,
) -> dict:
    results = []
    for image_path in image_paths:
        label_path = label_root / f"{image_path.stem}.txt"
        annotation = parse_yolo_label(label_path, class_count)
        results.append(
            {
                "image": str(image_path),
                "label": str(label_path),
                "label_exists": label_path.exists(),
                "box_count": len(annotation.boxes),
                "errors": list(annotation.errors),
            }
        )
    return {
        "image_count": len(image_paths),
        "images_without_objects": sum(r["label_exists"] and r["box_count"] == 0 for r in results),
        "missing_labels": sum(not r["label_exists"] for r in results),
        "invalid_labels": sum(bool(r["errors"]) for r in results),
        "samples": results,
    }
