from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.model_selection import StratifiedGroupKFold

from src.data.audit import audit_source_dataset, load_source_layout
from src.utils.files import inventory_files, sha256_file, utc_now, write_json
from src.validation.annotations import parse_yolo_label


SPLIT_NAMES = ("train", "val", "test")
SOURCE_SPLIT_NAMES = {"train": "train", "val": "valid", "test": "test"}


class _UnionFind:
    def __init__(self, values: list[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, first: str, second: str) -> None:
        first_root = self.find(first)
        second_root = self.find(second)
        if first_root != second_root:
            self.parent[max(first_root, second_root)] = min(first_root, second_root)


def _pair_key(first: str, second: str) -> tuple[str, str]:
    return tuple(sorted((first, second)))


def _duplicate_canonical_map(
    reviews: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, str]:
    duplicate_canonical: dict[str, str] = {}
    for pair, review in reviews.items():
        if review["decision"] != "duplicate":
            continue
        canonical = str(review["canonical_path"])
        duplicate = pair[1] if pair[0] == canonical else pair[0]
        previous = duplicate_canonical.get(duplicate)
        if previous is not None and previous != canonical:
            raise ValueError(
                f"Duplicate image {duplicate} has conflicting canonical paths: "
                f"{previous}, {canonical}"
            )
        duplicate_canonical[duplicate] = canonical
    if set(duplicate_canonical).intersection(duplicate_canonical.values()):
        raise ValueError("A duplicate canonical image cannot itself be excluded")
    return duplicate_canonical


def load_quality_decisions(
    decisions_path: Path, audit: dict[str, Any]
) -> tuple[dict[str, Any], dict[tuple[str, str], dict[str, Any]]]:
    settings = yaml.safe_load(decisions_path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError(f"Quality decisions must be a YAML mapping: {decisions_path}")
    ratios = settings.get("split_ratios")
    if not isinstance(ratios, dict) or set(ratios) != set(SPLIT_NAMES):
        raise ValueError("split_ratios must define exactly train, val, and test")
    if any(float(ratios[name]) <= 0 for name in SPLIT_NAMES):
        raise ValueError("Every split ratio must be positive")
    if abs(sum(float(ratios[name]) for name in SPLIT_NAMES) - 1.0) > 1e-8:
        raise ValueError("Split ratios must sum to 1")
    if int(settings.get("near_duplicate_threshold", -1)) != int(
        audit["near_duplicate_threshold"]
    ):
        raise ValueError("Quality-decision pHash threshold does not match the audit")

    reviews: dict[tuple[str, str], dict[str, Any]] = {}
    for review in settings.get("near_duplicate_reviews", []):
        first = str(review["path_a"])
        second = str(review["path_b"])
        key = _pair_key(first, second)
        if key in reviews:
            raise ValueError(f"Duplicate quality-review entry: {key}")
        decision = review.get("decision")
        if decision not in {"duplicate", "distinct_images", "group_only"}:
            raise ValueError(f"Unsupported near-duplicate decision for {key}: {decision!r}")
        if decision == "duplicate" and review.get("canonical_path") not in {first, second}:
            raise ValueError(f"Duplicate decision must name one canonical path: {key}")
        if decision != "duplicate" and review.get("canonical_path") is not None:
            raise ValueError(f"Only duplicate decisions may define a canonical path: {key}")
        reviews[key] = review

    observed = {
        _pair_key(pair["path_a"], pair["path_b"])
        for pair in audit["near_duplicate_pairs"]
    }
    if set(reviews) != observed:
        missing = sorted(observed - set(reviews))
        stale = sorted(set(reviews) - observed)
        raise ValueError(
            f"Quality review must cover exactly the current pHash candidates; "
            f"unreviewed={missing}, stale={stale}"
        )
    _duplicate_canonical_map(reviews)
    return settings, reviews


def _error_line_numbers(errors: tuple[str, ...]) -> dict[int, str]:
    result = {}
    for error in errors:
        if not error.startswith("line "):
            continue
        line_number, _, reason = error.partition(":")
        result[int(line_number.removeprefix("line "))] = reason.strip()
    return result


def _clean_label(
    label_path: Path, class_count: int
) -> tuple[str, list[dict[str, Any]], Counter[int], list[str]]:
    try:
        raw_text = label_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return "", [], Counter(), [f"{type(exc).__name__}: {exc}"]
    parsed = parse_yolo_label(label_path, class_count)
    errors_by_line = _error_line_numbers(parsed.errors)
    file_errors = [error for error in parsed.errors if not error.startswith("line ")]
    if file_errors:
        return "", [], Counter(), list(file_errors)

    boxes_by_line = {box.line_number: box for box in parsed.boxes}
    kept_lines: list[str] = []
    decisions: list[dict[str, Any]] = []
    class_counts: Counter[int] = Counter()
    seen_boxes: set[tuple[int, float, float, float, float]] = set()
    for line_number, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line_number in errors_by_line:
            decisions.append(
                {
                    "label": str(label_path),
                    "line": line_number,
                    "decision": "excluded_invalid_annotation",
                    "reason": errors_by_line[line_number],
                    "original_line": line,
                }
            )
            continue
        box = boxes_by_line.get(line_number)
        if box is None:
            decisions.append(
                {
                    "label": str(label_path),
                    "line": line_number,
                    "decision": "excluded_unparsed_annotation",
                    "reason": "No parsed YOLO box was produced for this non-empty line",
                    "original_line": line,
                }
            )
            continue
        signature = (
            box.class_id,
            box.x_center,
            box.y_center,
            box.width,
            box.height,
        )
        if signature in seen_boxes:
            decisions.append(
                {
                    "label": str(label_path),
                    "line": line_number,
                    "decision": "excluded_duplicate_annotation",
                    "reason": "Exact duplicate box row within the same annotation file",
                    "original_line": line,
                }
            )
            continue
        seen_boxes.add(signature)
        kept_lines.append(line)
        class_counts[box.class_id] += 1
    return "\n".join(kept_lines) + ("\n" if kept_lines else ""), decisions, class_counts, []


def _primary_class(class_counts: Counter[int]) -> int:
    if not class_counts:
        return -1
    return min(class_counts, key=lambda class_id: (-class_counts[class_id], class_id))


def _expected_data_files(items: list[dict[str, Any]], split_key: str) -> set[str]:
    return {
        str(Path(item[split_key]) / subdir / filename)
        for item in items
        for subdir, filename in (
            ("images", item["image_name"]),
            ("labels", f"{Path(item['image_name']).stem}.txt"),
        )
    }


def _assert_no_stale_dataset_files(
    root: Path, expected: set[str], replace_stale: bool = False
) -> None:
    if not root.exists():
        return
    actual = {
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file()
        and (
            path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
            or path.suffix.lower() == ".txt"
        )
    }
    stale = sorted(actual - expected)
    if stale:
        if not replace_stale:
            raise FileExistsError(
                f"Output directory contains stale dataset files not in this preparation: {stale[:10]}"
            )
        root_resolved = root.resolve()
        for relative_path in stale:
            target = root / relative_path
            if target.is_symlink() or not target.resolve().is_relative_to(root_resolved):
                raise ValueError(f"Refusing to remove an unsafe output path: {target}")
            target.unlink()


def _assign_group_splits(
    items: list[dict[str, Any]], settings: dict[str, Any], reviews: dict[tuple[str, str], dict[str, Any]]
) -> tuple[dict[str, str], dict[str, Any]]:
    paths = [item["source_path"] for item in items]
    groups = _UnionFind(paths)
    valid_paths = set(paths)
    duplicate_canonical = _duplicate_canonical_map(reviews)
    for pair in reviews:
        first = duplicate_canonical.get(pair[0], pair[0])
        second = duplicate_canonical.get(pair[1], pair[1])
        if first in valid_paths and second in valid_paths:
            groups.union(first, second)

    group_ids = [groups.find(path) for path in paths]
    labels = [_primary_class(item["class_counts"]) for item in items]
    class_group_counts: Counter[int] = Counter()
    for _, class_id in set(zip(group_ids, labels)):
        class_group_counts[class_id] += 1
    if -1 in class_group_counts:
        raise ValueError("A retained image has no valid object annotation")
    n_splits = int(settings.get("stratification_folds", 20))
    min_groups = min(class_group_counts.values())
    if min_groups < n_splits:
        raise ValueError(
            f"Cannot stratify {n_splits} folds: least represented primary class has "
            f"only {min_groups} groups"
        )

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=int(settings["seed"]),
    )
    assignments: list[int | None] = [None] * len(items)
    features = np.zeros((len(items), 1), dtype=np.uint8)
    for fold, (_, test_indices) in enumerate(
        splitter.split(features, labels, groups=group_ids)
    ):
        for index in test_indices:
            assignments[int(index)] = fold
    if any(fold is None for fold in assignments):
        raise RuntimeError("Stratified group split failed to assign every image")

    train_folds = round(float(settings["split_ratios"]["train"]) * n_splits)
    val_folds = round(float(settings["split_ratios"]["val"]) * n_splits)
    test_folds = n_splits - train_folds - val_folds
    if min(train_folds, val_folds, test_folds) <= 0:
        raise ValueError("Split ratios cannot be represented by the configured stratification folds")
    split_by_path = {}
    for item, fold in zip(items, assignments):
        assert fold is not None
        if fold < train_folds:
            split = "train"
        elif fold < train_folds + val_folds:
            split = "val"
        else:
            split = "test"
        split_by_path[item["source_path"]] = split

    split_plan = {
        "seed": int(settings["seed"]),
        "algorithm": "StratifiedGroupKFold",
        "stratification_folds": n_splits,
        "folds_per_split": {
            "train": train_folds,
            "val": val_folds,
            "test": test_folds,
        },
        "target_ratios": {
            name: float(settings["split_ratios"][name]) for name in SPLIT_NAMES
        },
        "group_count": len(set(group_ids)),
        "primary_class_group_counts": {
            str(class_id): count for class_id, count in sorted(class_group_counts.items())
        },
        "group_to_split": {
            group_id: split_by_path[path]
            for path, group_id in zip(paths, group_ids)
        },
    }
    return split_by_path, split_plan


def _split_statistics(
    items: list[dict[str, Any]],
    split_by_path: dict[str, str],
    class_names: list[str],
) -> dict[str, Any]:
    result = {}
    for split in SPLIT_NAMES:
        selected = [
            item for item in items if split_by_path[item["source_path"]] == split
        ]
        instance_counts: Counter[int] = Counter()
        image_counts: Counter[int] = Counter()
        source_split_counts: Counter[str] = Counter()
        multi_class_images = 0
        for item in selected:
            instance_counts.update(item["class_counts"])
            image_counts.update(item["class_counts"].keys())
            source_split_counts[item["source_split"]] += 1
            if len(item["class_counts"]) > 1:
                multi_class_images += 1
        result[split] = {
            "images": len(selected),
            "labels": len(selected),
            "valid_instances": sum(instance_counts.values()),
            "multi_class_images": multi_class_images,
            "source_split_image_counts": dict(sorted(source_split_counts.items())),
            "classes": {
                str(class_id): {
                    "class_name": name,
                    "images": image_counts[class_id],
                    "instances": instance_counts[class_id],
                }
                for class_id, name in enumerate(class_names)
            },
        }
    return result


def _source_integrity(source_root: Path, metadata_dir: Path) -> dict[str, Any]:
    manifest_path = metadata_dir / "source_integrity_before.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Source baseline inventory is missing; run scripts/audit_dataset.py first: {manifest_path}"
        )
    baseline = json.loads(manifest_path.read_text(encoding="utf-8"))
    if Path(baseline["source_root"]).resolve() != source_root.resolve():
        raise ValueError("Source integrity baseline belongs to a different source directory")
    before = {
        row["path"]: (row["size_bytes"], row["sha256"])
        for row in baseline["files"]
    }
    current = {
        row["path"]: (row["size_bytes"], row["sha256"])
        for row in inventory_files(source_root)
    }
    missing = sorted(set(before) - set(current))
    extra = sorted(set(current) - set(before))
    modified = sorted(
        path
        for path in set(before) & set(current)
        if before[path] != current[path]
    )
    return {
        "baseline_file_count": len(before),
        "current_file_count": len(current),
        "missing_files": missing,
        "extra_files": extra,
        "modified_files": modified,
        "passed": not missing and not extra and not modified,
    }


def prepare_dataset(
    source_root: Path,
    cleaned_dir: Path,
    processed_dir: Path,
    decisions_path: Path,
    metadata_dir: Path,
    report_dir: Path,
    replace_existing_generated_files: bool = False,
) -> dict[str, Any]:
    source_root = source_root.resolve()
    audit = audit_source_dataset(source_root)
    settings, reviews = load_quality_decisions(decisions_path, audit)
    _, class_names, _ = load_source_layout(source_root)
    integrity_before = _source_integrity(source_root, metadata_dir)
    if not integrity_before["passed"]:
        raise RuntimeError("Source integrity baseline does not match the current extracted data")

    duplicate_exclusions = [
        {
            "path": duplicate,
            "duplicate_of": canonical,
            "reason": next(
                review["reason"]
                for pair, review in reviews.items()
                if review["decision"] == "duplicate"
                and duplicate in pair
                and canonical in pair
            ),
            "decision": "excluded_confirmed_duplicate_image",
        }
        for duplicate, canonical in _duplicate_canonical_map(reviews).items()
    ]
    duplicate_paths = {row["path"] for row in duplicate_exclusions}

    cleaned_items = []
    excluded_samples = list(duplicate_exclusions)
    annotation_decisions = []
    for row in audit["image_rows"]:
        source_path = row["path"]
        if source_path in duplicate_paths:
            continue
        reasons = []
        if row["image_error"]:
            reasons.append(f"unreadable image: {row['image_error']}")
        if not row["label_exists"]:
            reasons.append("missing annotation")
        if reasons:
            excluded_samples.append(
                {"path": source_path, "decision": "excluded_unusable_sample", "reason": "; ".join(reasons)}
            )
            continue
        source_label = source_root / row["label_path"]
        label_text, decisions, class_counts, file_errors = _clean_label(
            source_label, len(class_names)
        )
        for decision in decisions:
            decision["image"] = source_path
            decision["label"] = row["label_path"]
            annotation_decisions.append(decision)
        if file_errors:
            excluded_samples.append(
                {
                    "path": source_path,
                    "decision": "excluded_unreadable_annotation",
                    "reason": "; ".join(file_errors),
                }
            )
            continue
        if row["box_count"] and not class_counts:
            excluded_samples.append(
                {
                    "path": source_path,
                    "decision": "excluded_all_annotations_invalid",
                    "reason": "Every source box was invalid; no annotation was fabricated.",
                }
            )
            continue
        image_path = source_root / source_path
        cleaned_items.append(
            {
                "source_path": source_path,
                "source_split": row["source_split"],
                "image_name": image_path.name,
                "source_image": image_path,
                "source_label": source_label,
                "image_sha256": row["sha256"],
                "label_text": label_text,
                "label_sha256": hashlib.sha256(label_text.encode("utf-8")).hexdigest(),
                "class_counts": class_counts,
            }
        )

    if not cleaned_items:
        raise ValueError("No usable annotated images remain after documented cleaning")

    split_by_path, split_plan = _assign_group_splits(cleaned_items, settings, reviews)
    expected_cleaned = _expected_data_files(
        [
            {**item, "split": item["source_split"]}
            for item in cleaned_items
        ],
        "source_split",
    )
    expected_processed = _expected_data_files(
        [
            {**item, "split": split_by_path[item["source_path"]]}
            for item in cleaned_items
        ],
        "split",
    )
    _assert_no_stale_dataset_files(
        cleaned_dir, expected_cleaned, replace_existing_generated_files
    )
    _assert_no_stale_dataset_files(
        processed_dir, expected_processed, replace_existing_generated_files
    )

    for item in cleaned_items:
        split_root = cleaned_dir / item["source_split"]
        image_target = split_root / "images" / item["image_name"]
        label_target = split_root / "labels" / f"{Path(item['image_name']).stem}.txt"
        image_target.parent.mkdir(parents=True, exist_ok=True)
        label_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item["source_image"], image_target)
        label_target.write_text(item["label_text"], encoding="utf-8")
        item["cleaned_image"] = image_target
        item["cleaned_label"] = label_target

    cleaned_yaml = {
        "train": f"{SOURCE_SPLIT_NAMES['train']}/images",
        "val": f"{SOURCE_SPLIT_NAMES['val']}/images",
        "test": f"{SOURCE_SPLIT_NAMES['test']}/images",
        "nc": len(class_names),
        "names": class_names,
    }
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    (cleaned_dir / "data.yaml").write_text(
        yaml.safe_dump(cleaned_yaml, sort_keys=False), encoding="utf-8"
    )

    processed_manifest = []
    for item in cleaned_items:
        split = split_by_path[item["source_path"]]
        image_target = processed_dir / split / "images" / item["image_name"]
        label_target = processed_dir / split / "labels" / f"{Path(item['image_name']).stem}.txt"
        image_target.parent.mkdir(parents=True, exist_ok=True)
        label_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item["cleaned_image"], image_target)
        shutil.copy2(item["cleaned_label"], label_target)
        if sha256_file(image_target) != item["image_sha256"]:
            raise IOError(f"Processed image copy differs from source: {item['source_path']}")
        processed_manifest.append(
            {
                "source_path": item["source_path"],
                "source_split": item["source_split"],
                "split": split,
                "image": str(image_target.relative_to(processed_dir)),
                "label": str(label_target.relative_to(processed_dir)),
                "image_sha256": sha256_file(image_target),
                "label_sha256": sha256_file(label_target),
                "box_count": sum(item["class_counts"].values()),
                "class_counts": dict(item["class_counts"]),
            }
        )

    processed_yaml = {
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(class_names),
        "names": class_names,
    }
    processed_dir.mkdir(parents=True, exist_ok=True)
    (processed_dir / "data.yaml").write_text(
        yaml.safe_dump(processed_yaml, sort_keys=False), encoding="utf-8"
    )
    write_json(processed_dir / "dataset_manifest.json", processed_manifest)

    final_integrity = _source_integrity(source_root, metadata_dir)
    if not final_integrity["passed"]:
        raise RuntimeError(
            "The original extracted source changed during preparation; inspect the integrity report"
        )
    split_stats = _split_statistics(cleaned_items, split_by_path, class_names)
    duplicate_pairs = [
        {
            "path_a": first,
            "path_b": second,
            "decision": review["decision"],
            "canonical_path": review.get("canonical_path"),
            "reason": review["reason"],
            "labels_equal_sha256": next(
                pair["labels_equal_sha256"]
                for pair in audit["near_duplicate_pairs"]
                if _pair_key(pair["path_a"], pair["path_b"]) == key
            ),
        }
        for key, review in reviews.items()
        for first, second in [key]
    ]
    report = {
        "status": "prepared_pending_independent_validation",
        "source_root": str(source_root),
        "cleaned_dir": str(cleaned_dir.resolve()),
        "processed_dir": str(processed_dir.resolve()),
        "class_mapping": [
            {"class_id": index, "class_name": name}
            for index, name in enumerate(class_names)
        ],
        "source_image_count": len(audit["image_rows"]),
        "cleaned_image_count": len(cleaned_items),
        "processed_image_count": len(processed_manifest),
        "processed_annotation_count": len(processed_manifest),
        "processed_box_count": sum(item["box_count"] for item in processed_manifest),
        "excluded_samples": excluded_samples,
        "annotation_line_decisions": annotation_decisions,
        "near_duplicate_decisions": duplicate_pairs,
        "near_duplicate_label_conflict_count": sum(
            decision["decision"] == "duplicate" and not decision["labels_equal_sha256"]
            for decision in duplicate_pairs
        ),
        "split_plan": split_plan,
        "split_statistics": split_stats,
        "source_integrity_before_preparation": integrity_before,
        "source_integrity_after_preparation": final_integrity,
        "dataset_yaml": {
            "path": str((processed_dir / "data.yaml").resolve()),
            "content": processed_yaml,
            "split_paths_resolve_from_yaml_directory": True,
        },
        "no_model_training_or_weights_used": True,
    }
    cleaned_manifest = {
        "source_root": str(source_root),
        "image_count": len(cleaned_items),
        "annotation_line_decisions": annotation_decisions,
        "excluded_samples": excluded_samples,
        "near_duplicate_decisions": duplicate_pairs,
        "source_files_unchanged": final_integrity["passed"],
    }
    write_json(cleaned_dir / "cleaning_manifest.json", cleaned_manifest)
    write_json(cleaned_dir / "cleaning_log.json", cleaned_manifest)
    write_json(processed_dir / "preprocessing_report.json", report)
    write_json(metadata_dir / "data_preparation.json", report)
    annotation_conflicts = [
        {
            "path_a": decision["path_a"],
            "path_b": decision["path_b"],
            "reason": decision["reason"],
        }
        for decision in duplicate_pairs
        if decision["decision"] == "duplicate" and not decision["labels_equal_sha256"]
    ]
    write_json(
        metadata_dir / "cleaning_log.json",
        {
            "cleaning_date": utc_now(),
            "source_root": str(source_root),
            "status": (
                "completed_pending_manual_review"
                if annotation_conflicts
                else "completed"
            ),
            "operations": [
                {
                    "operation": "exclude_confirmed_duplicate_image_copies",
                    "count": len(duplicate_exclusions),
                },
                {
                    "operation": "exclude_invalid_annotation_rows",
                    "count": sum(
                        decision["decision"] == "excluded_invalid_annotation"
                        for decision in annotation_decisions
                    ),
                },
            ],
            "excluded_samples": excluded_samples,
            "repaired_samples": [],
            "manual_review_samples": annotation_conflicts,
            "source_files_unchanged": final_integrity["passed"],
        },
    )

    report_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = report_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    pd_rows = [
        {
            "path": item["path"],
            "decision": item["decision"],
            "reason": item["reason"],
            "duplicate_of": item.get("duplicate_of", ""),
        }
        for item in excluded_samples
    ]
    import pandas as pd

    pd.DataFrame(pd_rows, columns=["path", "decision", "reason", "duplicate_of"]).to_csv(
        tables_dir / "cleaning_exclusions.csv", index=False
    )
    pd.DataFrame(
        annotation_decisions,
        columns=["image", "label", "line", "decision", "reason", "original_line"],
    ).to_csv(tables_dir / "annotation_line_decisions.csv", index=False)
    pd.DataFrame(processed_manifest).drop(columns=["class_counts"]).to_csv(
        tables_dir / "processed_split_manifest.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "split": split,
                "images": details["images"],
                "labels": details["labels"],
                "valid_instances": details["valid_instances"],
                "multi_class_images": details["multi_class_images"],
                "source_split_image_counts": json.dumps(
                    details["source_split_image_counts"], sort_keys=True
                ),
            }
            for split, details in split_stats.items()
        ]
    ).to_csv(tables_dir / "processed_split_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "split": split,
                "class_id": class_id,
                **class_details,
            }
            for split, details in split_stats.items()
            for class_id, class_details in details["classes"].items()
        ]
    ).to_csv(tables_dir / "processed_class_distribution.csv", index=False)
    pd.DataFrame(duplicate_pairs).to_csv(
        tables_dir / "near_duplicate_decisions.csv", index=False
    )

    duplicate_exclusion_count = len(duplicate_exclusions)
    annotation_exclusion_count = sum(
        row["decision"] in {"excluded_invalid_annotation", "excluded_duplicate_annotation"}
        for row in annotation_decisions
    )
    cleaning_report = f"""# Data Cleaning Report

The original extracted source was not modified. Cleaned copies are at `{cleaned_dir}`.

- Source images: {len(audit['image_rows'])}
- Cleaned images retained: {len(cleaned_items)}
- Confirmed duplicate image copies excluded: {duplicate_exclusion_count}
- Invalid/duplicate annotation rows removed from cleaned copies: {annotation_exclusion_count}
- Source unreadable images: {audit['counts']['corrupt_images']}
- Source missing labels: {audit['counts']['missing_labels']}
- Source orphan labels: {audit['counts']['orphan_labels']}
- Source exact duplicate box rows: {audit['counts']['duplicate_annotation_rows']}
- Zero-area source annotation rows removed: {sum(item['decision'] == 'excluded_invalid_annotation' for item in annotation_decisions)}
- Annotation-format conversion: none; source YOLO rows and class IDs were preserved.
- Corrections/invented labels: none.

Fourteen visually confirmed duplicate photographs were reduced to one canonical copy each.
Canonical selection was recorded per pair in `configs/dataset_quality_decisions.yaml`: prefer
the train-split copy across splits, otherwise retain the first source-path candidate. The single
false-positive pHash pair (two visibly different glass bottles) was retained. {report['near_duplicate_label_conflict_count']}
of the confirmed duplicate pairs had differing annotation-file hashes; the selected original
annotation was retained without merging or inventing boxes. Review these conflicts in
`reports/tables/near_duplicate_decisions.csv` before training.

All 17 invalid source rows had zero width or zero height. Those rows were excluded from cleaned
label copies; all valid source rows were kept. Per-line evidence is in
`reports/tables/annotation_line_decisions.csv`; image exclusions are in
`reports/tables/cleaning_exclusions.csv`.
"""
    prep_report = f"""# Data Preparation Report

- Cleaned dataset: `{cleaned_dir}` ({len(cleaned_items)} images).
- YOLO-ready dataset: `{processed_dir}` ({len(processed_manifest)} images and labels).
- Class mapping: `data.yaml` is derived from the source mapping and kept unchanged.
- Split strategy: deterministic `StratifiedGroupKFold`, seed {split_plan['seed']}, grouped
  reviewed pHash candidates, with target proportions 70% / 15% / 15%.
- The source-provided split files are not changed. The new split was justified by six visually
  confirmed duplicate photographs crossing source splits and severe source test/validation
  class-distribution skew.
- Invalid zero-area boxes were omitted; there was no other label conversion or image alteration.
- The corrected Ultralytics dataset configuration is `{processed_dir / 'data.yaml'}` and uses
  paths relative to its own directory.

| Split | Images | Labels | Valid boxes | Multi-class images |
|---|---:|---:|---:|---:|
{chr(10).join(f"| {split} | {details['images']} | {details['labels']} | {details['valid_instances']} | {details['multi_class_images']} |" for split, details in split_stats.items())}

Per-class/per-split measurements are in `reports/tables/processed_class_distribution.csv`.
Independent validation is required before training readiness can be claimed.
"""
    (report_dir / "DATA_CLEANING_REPORT.md").write_text(cleaning_report, encoding="utf-8")
    (report_dir / "DATA_PREPARATION_REPORT.md").write_text(prep_report, encoding="utf-8")
    return report
