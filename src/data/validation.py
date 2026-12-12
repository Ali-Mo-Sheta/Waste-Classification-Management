from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import imagehash
import yaml
from PIL import Image, UnidentifiedImageError

from src.data.audit import _near_duplicate_pairs
from src.data.dataset import find_images
from src.data.preparation import _source_integrity
from src.utils.files import sha256_file
from src.validation.annotations import parse_yolo_label


def _read_class_names(config: dict[str, Any]) -> list[str]:
    names = config.get("names")
    if isinstance(names, list):
        result = [str(name) for name in names]
    elif isinstance(names, dict):
        try:
            result = [str(names[key]) for key in sorted(names, key=lambda key: int(key))]
        except (TypeError, ValueError) as exc:
            raise ValueError("Dataset YAML class mapping keys must be integer IDs") from exc
    else:
        raise ValueError("Dataset YAML must define names as a list or ID mapping")
    if not result or len(set(result)) != len(result):
        raise ValueError("Dataset YAML names must be non-empty and unique")
    if config.get("nc") != len(result):
        raise ValueError(f"Dataset YAML nc does not match names length ({len(result)})")
    return result


def validate_processed_dataset(
    processed_dir: Path,
    project_config_path: Path,
    source_dir: Path | None = None,
    metadata_dir: Path | None = None,
    near_duplicate_threshold: int = 4,
) -> dict[str, Any]:
    processed_dir = processed_dir.resolve()
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    split_results: dict[str, Any] = {}
    image_rows: list[dict[str, Any]] = []
    total_images = 0
    total_boxes = 0
    class_names: list[str] = []
    dataset_config: dict[str, Any] = {}
    project_config: dict[str, Any] = {}
    data_yaml_path = processed_dir / "data.yaml"

    try:
        loaded_data = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
        if not isinstance(loaded_data, dict):
            raise ValueError("Processed data.yaml must contain a mapping")
        dataset_config = loaded_data
        class_names = _read_class_names(dataset_config)
    except (OSError, UnicodeDecodeError, yaml.YAMLError, ValueError) as exc:
        errors.append({"code": "invalid_dataset_config", "message": str(exc)})

    try:
        loaded_project = yaml.safe_load(project_config_path.read_text(encoding="utf-8"))
        if not isinstance(loaded_project, dict):
            raise ValueError("Project config must contain a mapping")
        project_config = loaded_project
        project_classes = project_config.get("classes")
        if class_names and project_classes != class_names:
            errors.append(
                {
                    "code": "class_mapping_mismatch",
                    "message": "Project config classes do not match processed data.yaml names",
                }
            )
    except (OSError, UnicodeDecodeError, yaml.YAMLError, ValueError) as exc:
        errors.append({"code": "invalid_project_config", "message": str(exc)})

    manifest_path = processed_dir / "dataset_manifest.json"
    manifest: list[dict[str, Any]] = []
    try:
        loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(loaded_manifest, list):
            raise ValueError("Dataset manifest must be a list")
        manifest = loaded_manifest
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        errors.append({"code": "invalid_dataset_manifest", "message": str(exc)})

    expected_manifest_paths = {
        row.get("image"): row for row in manifest if isinstance(row, dict)
    }
    manifest_path_occurrences = Counter(
        row.get("image") for row in manifest if isinstance(row, dict)
    )
    for path, count in manifest_path_occurrences.items():
        if count != 1:
            errors.append(
                {"code": "duplicate_manifest_path", "message": f"{path}: appears {count} times"}
            )

    for split in ("train", "val", "test"):
        declared_path = dataset_config.get(split)
        if not isinstance(declared_path, str):
            errors.append(
                {"code": "missing_split_path", "message": f"data.yaml has no {split!r} path"}
            )
            split_results[split] = {
                "images": 0,
                "labels": 0,
                "boxes": 0,
                "classes": {},
                "errors": ["missing split path"],
            }
            continue
        base = processed_dir
        if isinstance(dataset_config.get("path"), str):
            configured_base = Path(dataset_config["path"])
            base = (
                configured_base.resolve()
                if configured_base.is_absolute()
                else (processed_dir / configured_base).resolve()
            )
        image_dir = (base / declared_path).resolve()
        path_inside_root = image_dir.is_relative_to(processed_dir)
        if not path_inside_root:
            errors.append(
                {
                    "code": "split_path_outside_processed_root",
                    "message": f"{split} resolves outside the processed root: {image_dir}",
                }
            )
        if not image_dir.is_dir():
            errors.append(
                {"code": "missing_split_directory", "message": f"{split}: {image_dir}"}
            )
        images = find_images(image_dir) if path_inside_root else []
        label_dir = (image_dir.parent / "labels").resolve()
        if not label_dir.is_relative_to(processed_dir):
            errors.append(
                {
                    "code": "label_path_outside_processed_root",
                    "message": f"{split} labels resolve outside the processed root: {label_dir}",
                }
            )
        image_stems: dict[str, list[Path]] = defaultdict(list)
        split_class_instances: Counter[int] = Counter()
        split_class_images: Counter[int] = Counter()
        split_error_codes: Counter[str] = Counter()
        split_box_count = 0
        for image_path in images:
            total_images += 1
            relative_image = str(image_path.relative_to(processed_dir))
            label_path = label_dir / f"{image_path.stem}.txt"
            image_stems[image_path.stem].append(image_path)
            row_errors = []
            try:
                with Image.open(image_path) as image:
                    image.load()
                    width, height = image.size
                    if width <= 0 or height <= 0:
                        raise ValueError(f"Invalid image dimensions: {width}x{height}")
                    perceptual_hash = imagehash.phash(image)
            except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
                message = f"{relative_image}: {type(exc).__name__}: {exc}"
                errors.append({"code": "unreadable_image", "message": message})
                split_error_codes["unreadable_image"] += 1
                row_errors.append(message)
                width = height = 0
                perceptual_hash = None

            if not label_path.is_file():
                message = f"{relative_image}: missing label {label_path.relative_to(processed_dir)}"
                errors.append({"code": "missing_label", "message": message})
                split_error_codes["missing_label"] += 1
                row_errors.append(message)
                annotation = None
            else:
                annotation = parse_yolo_label(
                    label_path, len(class_names) if class_names else None
                )
                for error in annotation.errors:
                    message = f"{relative_image}: {error}"
                    errors.append({"code": "invalid_annotation", "message": message})
                    split_error_codes["invalid_annotation"] += 1
                    row_errors.append(message)
                if annotation.errors:
                    annotation = None

            row_class_counts: Counter[int] = Counter()
            if annotation is not None:
                signatures = set()
                for box in annotation.boxes:
                    signature = (
                        box.class_id,
                        box.x_center,
                        box.y_center,
                        box.width,
                        box.height,
                    )
                    if signature in signatures:
                        message = f"{relative_image}: duplicate annotation row at line {box.line_number}"
                        errors.append(
                            {"code": "duplicate_annotation", "message": message}
                        )
                        split_error_codes["duplicate_annotation"] += 1
                        row_errors.append(message)
                    signatures.add(signature)
                    row_class_counts[box.class_id] += 1
                split_box_count += len(annotation.boxes)
                total_boxes += len(annotation.boxes)
                split_class_instances.update(row_class_counts)
                split_class_images.update(row_class_counts.keys())

            image_rows.append(
                {
                    "path": relative_image,
                    "split": split,
                    "sha256": sha256_file(image_path),
                    "phash": str(perceptual_hash) if perceptual_hash is not None else None,
                    "phash_int": int(str(perceptual_hash), 16)
                    if perceptual_hash is not None
                    else None,
                    "label": str(label_path.relative_to(processed_dir)),
                    "label_sha256": sha256_file(label_path) if label_path.is_file() else None,
                    "box_count": len(annotation.boxes) if annotation is not None else 0,
                    "valid_box_count": len(annotation.boxes) if annotation is not None else 0,
                    "class_ids": ",".join(str(key) for key in sorted(row_class_counts)),
                    "width": width,
                    "height": height,
                    "errors": " | ".join(row_errors),
                }
            )
            manifest_row = expected_manifest_paths.get(relative_image)
            if manifest_row is None:
                errors.append(
                    {
                        "code": "unmanifested_processed_image",
                        "message": relative_image,
                    }
                )
            else:
                if manifest_row.get("split") != split:
                    errors.append(
                        {
                            "code": "manifest_split_mismatch",
                            "message": f"{relative_image}: actual {split}, manifest {manifest_row.get('split')}",
                        }
                    )
                if manifest_row.get("image_sha256") != image_rows[-1]["sha256"]:
                    errors.append(
                        {"code": "manifest_image_hash_mismatch", "message": relative_image}
                    )
                if label_path.is_file() and manifest_row.get("label_sha256") != sha256_file(label_path):
                    errors.append(
                        {
                            "code": "manifest_label_hash_mismatch",
                            "message": str(label_path.relative_to(processed_dir)),
                        }
                    )
                if manifest_row.get("box_count") != image_rows[-1]["box_count"]:
                    errors.append(
                        {"code": "manifest_box_count_mismatch", "message": relative_image}
                    )
                if source_dir is not None:
                    source_image = source_dir.resolve() / str(
                        manifest_row.get("source_path", "")
                    )
                    if (
                        not source_image.is_file()
                        or sha256_file(source_image) != image_rows[-1]["sha256"]
                    ):
                        errors.append(
                            {
                                "code": "processed_source_image_hash_mismatch",
                                "message": f"{relative_image} does not match its original source image",
                            }
                        )

        for stem, paths in image_stems.items():
            if len(paths) > 1:
                errors.append(
                    {
                        "code": "duplicate_image_stem",
                        "message": f"{split}/{stem}: multiple images share a stem",
                    }
                )
        image_stem_set = set(image_stems)
        labels = sorted(
            path
            for path in label_dir.rglob("*")
            if path.is_file() and path.suffix.lower() == ".txt"
        ) if label_dir.is_dir() and label_dir.is_relative_to(processed_dir) else []
        orphan_labels = [
            str(path.relative_to(processed_dir))
            for path in labels
            if path.stem not in image_stem_set
        ]
        for orphan in orphan_labels:
            errors.append({"code": "orphan_label", "message": orphan})
            split_error_codes["orphan_label"] += 1
        expected_label_count = len(images)
        if len(labels) != expected_label_count:
            errors.append(
                {
                    "code": "image_label_count_mismatch",
                    "message": f"{split}: {len(images)} images vs {len(labels)} label files",
                }
            )
        missing_classes = [
            class_id
            for class_id in range(len(class_names))
            if split_class_instances[class_id] == 0
        ]
        if missing_classes:
            errors.append(
                {
                    "code": "class_missing_from_split",
                    "message": f"{split}: class IDs {missing_classes} have no instances",
                }
            )
        split_results[split] = {
            "images": len(images),
            "labels": len(labels),
            "boxes": split_box_count,
            "images_per_class": {
                str(class_id): split_class_images[class_id]
                for class_id in range(len(class_names))
            },
            "instances_per_class": {
                str(class_id): split_class_instances[class_id]
                for class_id in range(len(class_names))
            },
            "orphan_labels": orphan_labels,
            "errors": dict(split_error_codes),
        }

    actual_image_paths = {row["path"] for row in image_rows}
    for manifest_path_value in sorted(set(expected_manifest_paths) - actual_image_paths):
        errors.append(
            {"code": "missing_manifest_image", "message": str(manifest_path_value)}
        )
    if len(manifest) != total_images:
        errors.append(
            {
                "code": "manifest_image_count_mismatch",
                "message": f"manifest={len(manifest)} actual={total_images}",
            }
        )

    exact_hashes: dict[str, set[str]] = defaultdict(set)
    for row in image_rows:
        exact_hashes[row["sha256"]].add(row["split"])
    cross_split_exact_duplicates = [
        {"sha256": digest, "splits": sorted(splits)}
        for digest, splits in exact_hashes.items()
        if len(splits) > 1
    ]
    for duplicate in cross_split_exact_duplicates:
        errors.append(
            {
                "code": "exact_cross_split_duplicate",
                "message": f"{duplicate['sha256']} appears in {duplicate['splits']}",
            }
        )
    near_duplicate_pairs = _near_duplicate_pairs(image_rows, near_duplicate_threshold)
    cross_split_near_duplicates = [
        pair for pair in near_duplicate_pairs if pair["cross_split"]
    ]
    for pair in cross_split_near_duplicates:
        errors.append(
            {
                "code": "near_duplicate_cross_split",
                "message": f"{pair['path_a']} / {pair['path_b']} (pHash distance {pair['phash_distance']})",
            }
        )

    processed_box_total = sum(
        details["boxes"] for details in split_results.values()
    )
    manifest_box_total = sum(
        int(row.get("box_count", 0))
        for row in manifest
        if isinstance(row, dict)
    )
    if manifest_box_total != processed_box_total:
        errors.append(
            {
                "code": "manifest_dataset_box_count_mismatch",
                "message": f"manifest={manifest_box_total} actual={processed_box_total}",
            }
        )

    source_integrity = None
    if source_dir is not None and metadata_dir is not None:
        source_integrity = _source_integrity(source_dir.resolve(), metadata_dir)
        if not source_integrity["passed"]:
            errors.append(
                {
                    "code": "source_integrity_mismatch",
                    "message": "Extracted source differs from its pre-preparation SHA-256 baseline",
                }
            )

    report = {
        "processed_dir": str(processed_dir),
        "dataset_yaml": str(data_yaml_path),
        "class_mapping": [
            {"class_id": index, "class_name": name}
            for index, name in enumerate(class_names)
        ],
        "total_images": total_images,
        "total_labels": sum(result["labels"] for result in split_results.values()),
        "total_boxes": processed_box_total,
        "manifest_boxes": manifest_box_total,
        "splits": split_results,
        "exact_cross_split_duplicates": cross_split_exact_duplicates,
        "near_duplicate_threshold": near_duplicate_threshold,
        "near_duplicate_candidate_pairs": len(near_duplicate_pairs),
        "cross_split_near_duplicate_pairs": cross_split_near_duplicates,
        "source_integrity": source_integrity,
        "dataset_config_valid": not any(
            error["code"] in {"invalid_dataset_config", "invalid_project_config", "class_mapping_mismatch", "missing_split_path", "missing_split_directory", "split_path_outside_processed_root"}
            for error in errors
        ),
        "passed": not errors,
        "training_readiness": "not_ready",
        "errors": errors,
        "warnings": warnings,
    }
    if not errors:
        preparation_path = processed_dir / "preprocessing_report.json"
        try:
            preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
            conflicts = int(preparation.get("near_duplicate_label_conflict_count", 0))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            conflicts = 1
        report["training_readiness"] = (
            "requires_manual_annotation_conflict_review"
            if conflicts
            else "structurally_ready_for_future_training_review"
        )
    return report
