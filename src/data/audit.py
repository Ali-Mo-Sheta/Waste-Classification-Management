from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import imagehash
import yaml
from PIL import Image, UnidentifiedImageError

from src.data.dataset import IMAGE_SUFFIXES
from src.utils.files import sha256_file
from src.validation.annotations import parse_yolo_label


SOURCE_SPLIT_NAMES = {"train": "train", "val": "valid", "test": "test"}


@dataclass(frozen=True)
class SplitLayout:
    name: str
    source_name: str
    image_dir: Path
    label_dir: Path


def _class_names(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(name) for name in value]
    if isinstance(value, dict):
        try:
            return [str(value[key]) for key in sorted(value, key=lambda key: int(key))]
        except (TypeError, ValueError) as exc:
            raise ValueError("Class mapping keys must be integer IDs") from exc
    raise ValueError("Dataset YAML must define class names as a list or ID mapping")


def load_source_layout(source_root: Path) -> tuple[dict[str, Any], list[str], list[SplitLayout]]:
    source_root = source_root.resolve()
    yaml_path = source_root / "data.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Dataset YAML must contain a mapping: {yaml_path}")
    names = _class_names(config.get("names"))
    if not names or len(set(names)) != len(names):
        raise ValueError("Dataset YAML class names must be non-empty and unique")
    if config.get("nc") != len(names):
        raise ValueError(
            f"Dataset YAML nc={config.get('nc')!r} does not match {len(names)} class names"
        )

    splits = []
    for normalized_name, source_name in SOURCE_SPLIT_NAMES.items():
        image_dir = source_root / source_name / "images"
        label_dir = source_root / source_name / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(
                f"Expected source split {source_name!r} with images/ and labels/ under {source_root}"
            )
        splits.append(
            SplitLayout(normalized_name, source_name, image_dir, label_dir)
        )
    return config, names, splits


def _line_numbers_with_errors(errors: tuple[str, ...]) -> set[int]:
    result = set()
    for error in errors:
        match = re.match(r"line (\d+):", error)
        if match:
            result.add(int(match.group(1)))
    return result


def _duplicate_hash_groups(
    rows: list[dict[str, Any]], field: str
) -> list[list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = row.get(field)
        if value:
            grouped[str(value)].append(row)
    return [group for group in grouped.values() if len(group) > 1]


@dataclass
class _HashNode:
    value: int
    row_indices: list[int] = field(default_factory=list)
    children: dict[int, _HashNode] = field(default_factory=dict)


class _HashTree:
    """BK-tree for finding perceptual hashes within a small Hamming radius."""

    def __init__(self) -> None:
        self.root: _HashNode | None = None

    def add_and_find(self, value: int, row_index: int, radius: int) -> list[int]:
        if self.root is None:
            self.root = _HashNode(value, [row_index])
            return []

        matches: list[int] = []
        def find_matches(node: _HashNode) -> None:
            distance = (value ^ node.value).bit_count()
            if distance <= radius:
                matches.extend(node.row_indices)
            lower = distance - radius
            upper = distance + radius
            for edge_distance, child in node.children.items():
                if lower <= edge_distance <= upper:
                    find_matches(child)

        find_matches(self.root)

        node = self.root
        while True:
            distance = (value ^ node.value).bit_count()
            if distance == 0:
                node.row_indices.append(row_index)
                return matches
            if distance in node.children:
                node = node.children[distance]
            else:
                node.children[distance] = _HashNode(value, [row_index])
                return matches


def _near_duplicate_pairs(
    image_rows: list[dict[str, Any]], threshold: int
) -> list[dict[str, Any]]:
    tree = _HashTree()
    pairs = []
    for index, row in enumerate(image_rows):
        value = row.get("phash_int")
        if value is None:
            continue
        for other_index in tree.add_and_find(int(value), index, threshold):
            other = image_rows[other_index]
            pairs.append(
                {
                    "path_a": other["path"],
                    "path_b": row["path"],
                    "split_a": other["split"],
                    "split_b": row["split"],
                    "phash_distance": (int(other["phash_int"]) ^ int(value)).bit_count(),
                    "cross_split": other["split"] != row["split"],
                    "sha256_equal": other["sha256"] == row["sha256"],
                    "labels_equal_sha256": other.get("label_sha256")
                    == row.get("label_sha256"),
                    "box_count_a": other["valid_box_count"],
                    "box_count_b": row["valid_box_count"],
                    "class_ids_a": other["class_ids"],
                    "class_ids_b": row["class_ids"],
                }
            )
    return pairs


def audit_source_dataset(source_root: Path, near_duplicate_threshold: int = 4) -> dict[str, Any]:
    config, names, splits = load_source_layout(source_root)
    source_root = source_root.resolve()
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    image_rows: list[dict[str, Any]] = []
    box_rows: list[dict[str, Any]] = []
    orphan_labels: list[dict[str, str]] = []
    duplicate_annotation_rows: list[dict[str, Any]] = []
    split_counts: dict[str, dict[str, int]] = {}
    extension_counts: Counter[str] = Counter()
    actual_image_formats: Counter[str] = Counter()
    dimensions: Counter[str] = Counter()
    class_instances: Counter[int] = Counter()
    class_images: Counter[int] = Counter()
    split_class_instances: dict[str, Counter[int]] = {
        split.name: Counter() for split in splits
    }
    split_class_images: dict[str, Counter[int]] = {
        split.name: Counter() for split in splits
    }
    cooccurrence: Counter[tuple[int, int]] = Counter()
    objects_per_image: Counter[int] = Counter()
    box_widths: list[float] = []
    box_heights: list[float] = []
    box_areas: list[float] = []
    image_stems: dict[str, list[dict[str, str]]] = defaultdict(list)
    annotation_hashes: dict[str, list[str]] = defaultdict(list)

    for path in sorted(source_root.rglob("*")):
        if path.is_file():
            extension_counts[path.suffix.lower() or "[no extension]"] += 1

    yaml_split_paths = {}
    for split_name in ("train", "valid", "val", "test"):
        declared_path = config.get(split_name)
        if isinstance(declared_path, str):
            candidate = (source_root / declared_path).resolve()
            yaml_split_paths[split_name] = {
                "declared": declared_path,
                "resolved_exists": candidate.exists(),
                "resolved_path": str(candidate),
            }
            if not candidate.exists():
                warnings.append(
                    {
                        "code": "source_yaml_split_path_missing",
                        "message": f"{split_name} path {declared_path!r} does not resolve from data.yaml",
                    }
                )

    for split in splits:
        images = sorted(
            path
            for path in split.image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        labels = sorted(
            path for path in split.label_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".txt"
        )
        images_by_stem: dict[str, list[Path]] = defaultdict(list)
        for image_path in images:
            images_by_stem[image_path.stem].append(image_path)
        for stem, paths in images_by_stem.items():
            if len(paths) > 1:
                errors.append(
                    {
                        "code": "duplicate_image_stem",
                        "message": f"{split.source_name}/{stem}: {len(paths)} images share a stem",
                    }
                )

        image_stems_in_split = set(images_by_stem)
        for label_path in labels:
            if label_path.stem not in image_stems_in_split:
                orphan_labels.append(
                    {
                        "split": split.name,
                        "path": str(label_path.relative_to(source_root)),
                        "reason": "no image with matching stem",
                    }
                )

        split_counts[split.name] = {
            "images": len(images),
            "labels": len(labels),
            "missing_labels": 0,
            "empty_labels": 0,
            "orphan_labels": sum(path.stem not in image_stems_in_split for path in labels),
            "corrupt_images": 0,
            "invalid_annotations": 0,
        }

        for image_path in images:
            relative_path = str(image_path.relative_to(source_root))
            label_path = split.label_dir / f"{image_path.stem}.txt"
            row: dict[str, Any] = {
                "path": relative_path,
                "split": split.name,
                "source_split": split.source_name,
                "image_name": image_path.name,
                "label_path": str(label_path.relative_to(source_root)),
                "label_exists": label_path.is_file(),
                "label_sha256": None,
                "image_bytes": image_path.stat().st_size,
                "format": None,
                "width": None,
                "height": None,
                "aspect_ratio": None,
                "sha256": sha256_file(image_path),
                "phash": None,
                "phash_int": None,
                "box_count": 0,
                "valid_box_count": 0,
                "class_ids": "",
                "multi_class": False,
                "image_error": "",
                "label_errors": "",
                "duplicate_annotation_rows": 0,
            }
            image_stems[image_path.stem].append(
                {"path": relative_path, "split": split.name}
            )
            try:
                with Image.open(image_path) as image:
                    image.load()
                    width, height = image.size
                    if width <= 0 or height <= 0:
                        raise ValueError(f"Invalid image dimensions: {width}x{height}")
                    perceptual_hash = imagehash.phash(image)
                    row.update(
                        {
                            "format": image.format,
                            "width": width,
                            "height": height,
                            "aspect_ratio": width / height,
                            "phash": str(perceptual_hash),
                            "phash_int": int(str(perceptual_hash), 16),
                        }
                    )
                    actual_image_formats[str(image.format)] += 1
                    dimensions[f"{width}x{height}"] += 1
            except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
                row["image_error"] = f"{type(exc).__name__}: {exc}"
                split_counts[split.name]["corrupt_images"] += 1
                errors.append(
                    {
                        "code": "unreadable_image",
                        "message": f"{relative_path}: {row['image_error']}",
                    }
                )

            if not label_path.is_file():
                split_counts[split.name]["missing_labels"] += 1
                row["label_errors"] = "missing_label_file"
                errors.append(
                    {"code": "missing_label", "message": f"{relative_path} has no matching label"}
                )
            else:
                raw_label = label_path.read_bytes()
                row["label_sha256"] = hashlib.sha256(raw_label).hexdigest()
                annotation_hashes[row["label_sha256"]].append(
                    str(label_path.relative_to(source_root))
                )
                parsed = parse_yolo_label(label_path, len(names))
                row["box_count"] = len(parsed.boxes)
                row["label_errors"] = " | ".join(parsed.errors)
                invalid_lines = _line_numbers_with_errors(parsed.errors)
                row["valid_box_count"] = sum(
                    box.line_number not in invalid_lines for box in parsed.boxes
                )
                if not raw_label.strip():
                    split_counts[split.name]["empty_labels"] += 1
                if parsed.errors:
                    split_counts[split.name]["invalid_annotations"] += 1
                    errors.extend(
                        {
                            "code": "invalid_annotation",
                            "message": f"{relative_path}: {error}",
                        }
                        for error in parsed.errors
                    )

                seen_boxes: set[tuple[int, float, float, float, float]] = set()
                for box in parsed.boxes:
                    signature = (
                        box.class_id,
                        box.x_center,
                        box.y_center,
                        box.width,
                        box.height,
                    )
                    if signature in seen_boxes:
                        row["duplicate_annotation_rows"] += 1
                        duplicate_annotation_rows.append(
                            {
                                "image": relative_path,
                                "label": str(label_path.relative_to(source_root)),
                                "line": box.line_number,
                                "class_id": box.class_id,
                            }
                        )
                    seen_boxes.add(signature)
                    if box.line_number in invalid_lines:
                        continue
                    box_rows.append(
                        {
                            "image": relative_path,
                            "split": split.name,
                            "line": box.line_number,
                            "class_id": box.class_id,
                            "class_name": names[box.class_id]
                            if 0 <= box.class_id < len(names)
                            else "UNKNOWN",
                            "x_center": box.x_center,
                            "y_center": box.y_center,
                            "width": box.width,
                            "height": box.height,
                            "area": box.width * box.height,
                            "width_pixels": (
                                box.width * row["width"] if row["width"] is not None else None
                            ),
                            "height_pixels": (
                                box.height * row["height"] if row["height"] is not None else None
                            ),
                        }
                    )
                    box_widths.append(box.width)
                    box_heights.append(box.height)
                    box_areas.append(box.width * box.height)
                    class_instances[box.class_id] += 1
                    split_class_instances[split.name][box.class_id] += 1

            classes_in_image = {
                box.class_id
                for box in parsed.boxes
                if label_path.is_file() and box.line_number not in _line_numbers_with_errors(parsed.errors)
            } if label_path.is_file() else set()
            row["class_ids"] = ",".join(str(class_id) for class_id in sorted(classes_in_image))
            row["multi_class"] = len(classes_in_image) > 1
            for class_id in classes_in_image:
                class_images[class_id] += 1
                split_class_images[split.name][class_id] += 1
            for class_id in classes_in_image:
                for other_class_id in classes_in_image:
                    cooccurrence[(class_id, other_class_id)] += 1
            objects_per_image[row["valid_box_count"]] += 1
            image_rows.append(row)

    duplicate_stems = [
        {"stem": stem, "occurrences": paths}
        for stem, paths in sorted(image_stems.items())
        if len(paths) > 1
    ]
    exact_duplicate_groups = _duplicate_hash_groups(image_rows, "sha256")
    exact_duplicate_pairs = []
    for group in exact_duplicate_groups:
        for first_index in range(len(group)):
            for second_index in range(first_index + 1, len(group)):
                first, second = group[first_index], group[second_index]
                exact_duplicate_pairs.append(
                    {
                        "path_a": first["path"],
                        "path_b": second["path"],
                        "split_a": first["split"],
                        "split_b": second["split"],
                        "cross_split": first["split"] != second["split"],
                        "sha256": first["sha256"],
                    }
                )
    near_duplicate_pairs = _near_duplicate_pairs(image_rows, near_duplicate_threshold)
    duplicate_label_groups = [
        paths for paths in annotation_hashes.values() if len(paths) > 1
    ]

    for split_name, class_counter in split_class_instances.items():
        split_counts[split_name]["valid_boxes"] = sum(class_counter.values())
        split_counts[split_name]["images_with_objects"] = sum(
            1
            for row in image_rows
            if row["split"] == split_name and row["valid_box_count"] > 0
        )
        split_counts[split_name]["multi_class_images"] = sum(
            1 for row in image_rows if row["split"] == split_name and row["multi_class"]
        )

    class_distribution = [
        {
            "class_id": class_id,
            "class_name": class_name,
            "instances": class_instances[class_id],
            "images": class_images[class_id],
            "instance_share": (
                class_instances[class_id] / max(1, sum(class_instances.values()))
            ),
        }
        for class_id, class_name in enumerate(names)
    ]
    sizes = [row["image_bytes"] for row in image_rows]
    width_values = [row["width"] for row in image_rows if row["width"] is not None]
    height_values = [row["height"] for row in image_rows if row["height"] is not None]
    aspect_values = [row["aspect_ratio"] for row in image_rows if row["aspect_ratio"] is not None]

    return {
        "source_root": str(source_root),
        "near_duplicate_threshold": near_duplicate_threshold,
        "dataset_yaml": str((source_root / "data.yaml").relative_to(source_root)),
        "source_yaml_split_paths": yaml_split_paths,
        "class_mapping": [
            {"class_id": class_id, "class_name": name}
            for class_id, name in enumerate(names)
        ],
        "source_license": (
            config.get("roboflow", {}).get("license")
            if isinstance(config.get("roboflow"), dict)
            else None
        ),
        "counts": {
            "source_files": sum(extension_counts.values()),
            "images": len(image_rows),
            "decoded_images": sum(row["image_error"] == "" for row in image_rows),
            "corrupt_images": sum(bool(row["image_error"]) for row in image_rows),
            "labels": sum(item["labels"] for item in split_counts.values()),
            "valid_boxes": len(box_rows),
            "invalid_annotation_lines": sum(
                1 for error in errors if error["code"] == "invalid_annotation"
            ),
            "missing_labels": sum(item["missing_labels"] for item in split_counts.values()),
            "empty_labels": sum(item["empty_labels"] for item in split_counts.values()),
            "orphan_labels": len(orphan_labels),
            "duplicate_image_stems": len(duplicate_stems),
            "exact_duplicate_image_pairs": len(exact_duplicate_pairs),
            "cross_split_exact_duplicate_pairs": sum(
                pair["cross_split"] for pair in exact_duplicate_pairs
            ),
            "near_duplicate_pairs": len(near_duplicate_pairs),
            "cross_split_near_duplicate_pairs": sum(
                pair["cross_split"] for pair in near_duplicate_pairs
            ),
            "duplicate_annotation_rows": len(duplicate_annotation_rows),
            "duplicate_label_file_groups": len(duplicate_label_groups),
            "multi_class_images": sum(row["multi_class"] for row in image_rows),
        },
        "split_counts": split_counts,
        "file_extension_counts": dict(sorted(extension_counts.items())),
        "image_format_counts": dict(sorted(actual_image_formats.items())),
        "image_dimensions": {
            "unique_dimensions": len(dimensions),
            "most_common": [
                {"dimensions": value, "images": count}
                for value, count in dimensions.most_common(20)
            ],
        },
        "image_statistics": {
            "file_size_bytes": _numeric_summary(sizes),
            "width_pixels": _numeric_summary(width_values),
            "height_pixels": _numeric_summary(height_values),
            "aspect_ratio": _numeric_summary(aspect_values),
        },
        "box_statistics": {
            "width_normalized": _numeric_summary(box_widths),
            "height_normalized": _numeric_summary(box_heights),
            "area_normalized": _numeric_summary(box_areas),
            "objects_per_image": {
                str(count): amount for count, amount in sorted(objects_per_image.items())
            },
        },
        "class_distribution": class_distribution,
        "split_class_distribution": {
            split_name: {
                str(class_id): {
                    "class_name": names[class_id] if 0 <= class_id < len(names) else "UNKNOWN",
                    "instances": split_class_instances[split_name][class_id],
                    "images": split_class_images[split_name][class_id],
                }
                for class_id in range(len(names))
            }
            for split_name in split_class_instances
        },
        "class_cooccurrence": [
            {
                "class_a_id": class_a,
                "class_a": names[class_a],
                "class_b_id": class_b,
                "class_b": names[class_b],
                "images": count,
            }
            for (class_a, class_b), count in sorted(cooccurrence.items())
            if class_a < class_b
        ],
        "multi_class_images": [
            {
                "path": row["path"],
                "split": row["split"],
                "class_ids": row["class_ids"],
            }
            for row in image_rows
            if row["multi_class"]
        ],
        "errors": errors,
        "warnings": warnings,
        "orphan_labels": orphan_labels,
        "duplicate_stems": duplicate_stems,
        "duplicate_annotation_rows": duplicate_annotation_rows,
        "exact_duplicate_pairs": exact_duplicate_pairs,
        "near_duplicate_pairs": near_duplicate_pairs,
        "duplicate_label_file_groups": duplicate_label_groups,
        "image_rows": image_rows,
        "box_rows": box_rows,
    }


def _numeric_summary(values: list[float | int]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = (
        float(ordered[middle])
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2
    )
    return {
        "count": len(ordered),
        "min": ordered[0],
        "median": median,
        "mean": sum(ordered) / len(ordered),
        "max": ordered[-1],
    }
