#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.audit import SOURCE_SPLIT_NAMES, audit_source_dataset, load_source_layout
from src.utils.files import inventory_files, sha256_file, write_json


def verify_archive_extraction(archive: Path, source_root: Path) -> dict[str, Any]:
    with zipfile.ZipFile(archive) as handle:
        members = {
            info.filename: info.file_size
            for info in handle.infolist()
            if not info.is_dir()
        }
    top_level_names = {
        Path(name).parts[0] for name in members if Path(name).parts
    }
    extraction_root = source_root
    if (
        len(top_level_names) == 1
        and (source_root.parent / next(iter(top_level_names))).resolve() == source_root
    ):
        extraction_root = source_root.parent
    extracted = {
        str(path.relative_to(extraction_root)).replace("\\", "/"): path.stat().st_size
        for path in extraction_root.rglob("*")
        if path.is_file()
    }
    missing = sorted(set(members) - set(extracted))
    extra = sorted(set(extracted) - set(members))
    size_mismatches = sorted(
        name for name in set(members) & set(extracted) if members[name] != extracted[name]
    )
    return {
        "archive": str(archive.resolve()),
        "extraction_root": str(extraction_root.resolve()),
        "archive_sha256": sha256_file(archive),
        "archive_member_count": len(members),
        "extracted_file_count": len(extracted),
        "missing_files": missing,
        "extra_files": extra,
        "size_mismatches": size_mismatches,
        "passed": not missing and not extra and not size_mismatches,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    pd.DataFrame(rows).to_csv(path, index=False)


def _report_path(path: str) -> str:
    value = Path(path)
    if value.is_absolute():
        try:
            return value.resolve().relative_to(Path.cwd()).as_posix()
        except ValueError:
            return value.resolve().as_posix()
    return value.as_posix()


def _render_annotated_samples(
    source_root: Path,
    audit: dict[str, Any],
    class_names: list[str],
    sample_dir: Path,
) -> list[dict[str, Any]]:
    sample_dir.mkdir(parents=True, exist_ok=True)
    selected: dict[str, dict[str, Any]] = {}
    for row in audit["image_rows"]:
        if row["image_error"] or row["label_errors"]:
            continue
        for class_id in row["class_ids"].split(","):
            if class_id:
                selected.setdefault(class_id, row)
    saved = []
    for class_id_string, row in selected.items():
        class_id = int(class_id_string)
        image_path = source_root / row["path"]
        label_path = source_root / row["label_path"]
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size
        for line in label_path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) != 5:
                continue
            box_class, x_center, y_center, box_width, box_height = fields
            if int(box_class) != class_id:
                continue
            x_center, y_center, box_width, box_height = map(
                float, (x_center, y_center, box_width, box_height)
            )
            left = (x_center - box_width / 2) * width
            top = (y_center - box_height / 2) * height
            right = (x_center + box_width / 2) * width
            bottom = (y_center + box_height / 2) * height
            draw.rectangle((left, top, right, bottom), outline="red", width=2)
            draw.text((left, max(0, top - 12)), class_names[class_id], fill="red")
        output = sample_dir / f"class_{class_id}_{class_names[class_id].lower()}.jpg"
        image.save(output, quality=90)
        saved.append(
            {
                "class_id": class_id,
                "class_name": class_names[class_id],
                "source": row["path"],
                "output": str(output),
            }
        )
    return saved


def _render_suspicious_samples(
    source_root: Path,
    audit: dict[str, Any],
    class_names: list[str],
    sample_dir: Path,
) -> list[dict[str, Any]]:
    sample_dir.mkdir(parents=True, exist_ok=True)
    selected = [
        row
        for row in audit["image_rows"]
        if row["label_errors"] and not row["image_error"]
    ][:12]
    saved = []
    for index, row in enumerate(selected, start=1):
        image_path = source_root / row["path"]
        label_path = source_root / row["label_path"]
        try:
            with Image.open(image_path) as source_image:
                image = source_image.convert("RGB")
            lines = label_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        draw = ImageDraw.Draw(image)
        width, height = image.size
        invalid_lines = {
            int(match.group(1))
            for error in row["label_errors"].split(" | ")
            if (match := re.match(r"line (\d+):", error))
        }
        for line_number, raw in enumerate(lines, start=1):
            fields = raw.split()
            if len(fields) != 5:
                continue
            try:
                class_id = int(fields[0])
                x_center, y_center, box_width, box_height = map(float, fields[1:])
            except ValueError:
                continue
            if not all(map(math.isfinite, (x_center, y_center, box_width, box_height))):
                continue
            left = (x_center - box_width / 2) * width
            top = (y_center - box_height / 2) * height
            right = (x_center + box_width / 2) * width
            bottom = (y_center + box_height / 2) * height
            if line_number in invalid_lines:
                x = min(max(x_center * width, 0), width - 1)
                y = min(max(y_center * height, 0), height - 1)
                draw.line((x - 5, y - 5, x + 5, y + 5), fill="red", width=3)
                draw.line((x - 5, y + 5, x + 5, y - 5), fill="red", width=3)
                draw.text((x + 6, y + 4), f"invalid line {line_number}", fill="red")
            else:
                draw.rectangle((left, top, right, bottom), outline="lime", width=2)
                if 0 <= class_id < len(class_names):
                    draw.text((left, max(0, top - 12)), class_names[class_id], fill="lime")
        output = sample_dir / f"invalid_{index:02d}_{Path(row['image_name']).stem}.jpg"
        image.save(output, quality=90)
        saved.append({"source": row["path"], "output": str(output), "issue": row["label_errors"]})
    return saved


def _render_near_duplicate_pairs(
    source_root: Path,
    audit: dict[str, Any],
    sample_dir: Path,
) -> list[dict[str, Any]]:
    sample_dir.mkdir(parents=True, exist_ok=True)
    pairs = audit["near_duplicate_pairs"]
    saved = []
    for index, pair in enumerate(pairs, start=1):
        images = []
        for path_key in ("path_a", "path_b"):
            path = source_root / pair[path_key]
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        cell_width = max(image.width for image in images)
        cell_height = max(image.height for image in images)
        sheet = Image.new("RGB", (cell_width * 2, cell_height + 48), "white")
        draw = ImageDraw.Draw(sheet)
        for offset, suffix in enumerate(("a", "b")):
            image = images[offset]
            sheet.paste(image, (offset * cell_width, 48))
            label = f"{pair[f'split_{suffix}']} | {Path(pair[f'path_{suffix}']).name}"
            draw.text((offset * cell_width + 4, 4), label[:72], fill="black")
        output = sample_dir / f"pair_{index:02d}.jpg"
        sheet.save(output, quality=90)
        saved.append({"pair": index, **pair, "output": str(output)})
    return saved


def _make_charts(audit: dict[str, Any], report_dir: Path) -> list[str]:
    figure_dir = report_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    rows = audit["image_rows"]
    boxes = audit["box_rows"]

    dimension_rows = audit["image_dimensions"]["most_common"]
    if dimension_rows:
        fig, ax = plt.subplots(figsize=(11, 6))
        labels = [item["dimensions"] for item in dimension_rows[:15]]
        counts = [item["images"] for item in dimension_rows[:15]]
        ax.bar(labels, counts, color="#3b82f6")
        ax.set(title="Most common image dimensions", xlabel="Width × height (pixels)", ylabel="Images")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        path = figure_dir / "image_dimensions.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        generated.append(str(path))

    aspect = [row["aspect_ratio"] for row in rows if row["aspect_ratio"] is not None]
    if aspect:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(aspect, bins=40, color="#0f766e", edgecolor="white")
        ax.set(title="Image aspect ratio distribution", xlabel="Width / height", ylabel="Images")
        fig.tight_layout()
        path = figure_dir / "aspect_ratio_distribution.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        generated.append(str(path))

    class_rows = audit["class_distribution"]
    if class_rows:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(
            [item["class_name"] for item in class_rows],
            [item["instances"] for item in class_rows],
            color="#7c3aed",
            label="Instances",
        )
        ax.set(title="Instances by class", xlabel="Class", ylabel="Bounding-box instances")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        path = figure_dir / "class_distribution.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        generated.append(str(path))

    if boxes:
        frame = pd.DataFrame(boxes)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].hist(frame["width"], bins=35, color="#2563eb")
        axes[0].set(title="Normalized box width", xlabel="Width")
        axes[1].hist(frame["height"], bins=35, color="#059669")
        axes[1].set(title="Normalized box height", xlabel="Height")
        axes[2].hist(frame["area"], bins=35, color="#d97706")
        axes[2].set(title="Normalized box area", xlabel="Width × height")
        for ax in axes:
            ax.set_ylabel("Instances")
        fig.tight_layout()
        path = figure_dir / "bounding_box_distributions.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        generated.append(str(path))

        fig, ax = plt.subplots(figsize=(7, 6))
        sns.scatterplot(
            data=frame,
            x="width",
            y="height",
            hue="class_name",
            alpha=0.25,
            s=12,
            linewidth=0,
            ax=ax,
        )
        ax.set(title="Normalized bounding-box width and height")
        fig.tight_layout()
        path = figure_dir / "bounding_box_width_height.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        generated.append(str(path))

    counts = Counter(row["valid_box_count"] for row in rows)
    if counts:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar([str(key) for key in sorted(counts)], [counts[key] for key in sorted(counts)], color="#dc2626")
        ax.set(title="Objects per image", xlabel="Valid objects", ylabel="Images")
        fig.tight_layout()
        path = figure_dir / "objects_per_image.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        generated.append(str(path))

    class_names = [item["class_name"] for item in class_rows]
    matrix = [[0 for _ in class_names] for _ in class_names]
    for item in audit["class_cooccurrence"]:
        matrix[item["class_a_id"]][item["class_b_id"]] = item["images"]
        matrix[item["class_b_id"]][item["class_a_id"]] = item["images"]
    for item in class_rows:
        matrix[item["class_id"]][item["class_id"]] = item["images"]
    if class_names:
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            matrix,
            xticklabels=class_names,
            yticklabels=class_names,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
        )
        ax.set(title="Class co-occurrence by image")
        fig.tight_layout()
        path = figure_dir / "class_cooccurrence.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        generated.append(str(path))
    return generated


def _markdown_report(
    audit: dict[str, Any],
    generated_figures: list[str],
    samples: list[dict[str, Any]],
    suspicious_samples: list[dict[str, Any]],
    near_duplicate_samples: list[dict[str, Any]],
) -> dict[str, str]:
    counts = audit["counts"]
    classes = audit["class_distribution"]
    splits = audit["split_counts"]
    formats = ", ".join(f"{key}: {value}" for key, value in audit["image_format_counts"].items())
    extension_counts = ", ".join(
        f"{key}: {value}" for key, value in audit["file_extension_counts"].items()
    )
    class_table = "\n".join(
        f"| {item['class_id']} | {item['class_name']} | {item['images']} | {item['instances']} | {item['instance_share']:.1%} |"
        for item in classes
    )
    split_table = "\n".join(
        f"| {name} | {value['images']} | {value['labels']} | {value['valid_boxes']} | {value['missing_labels']} | {value['orphan_labels']} |"
        for name, value in splits.items()
    )
    error_table = "\n".join(
        f"| {code} | {sum(item['code'] == code for item in audit['errors'])} |"
        for code in sorted({item["code"] for item in audit["errors"]})
    ) or "| None | 0 |"
    figure_links = "\n".join(f"- `{_report_path(path)}`" for path in generated_figures)
    sample_links = "\n".join(
        f"- Class {item['class_id']} ({item['class_name']}): `{_report_path(item['output'])}` from `{item['source']}`"
        for item in samples
    ) or "- No valid annotated sample was available for rendering."
    suspicious_links = "\n".join(
        f"- `{_report_path(item['output'])}` from `{item['source']}`: {item['issue']}"
        for item in suspicious_samples
    ) or "- No invalid annotation sample images were generated."
    duplicate_links = "\n".join(
        f"- Pair {item['pair']}: `{_report_path(item['output'])}` ({item['split_a']} / {item['split_b']}, pHash distance {item['phash_distance']})"
        for item in near_duplicate_samples
    ) or "- No pHash candidates were generated."
    split_warning = "\n".join(
        f"- Source YAML `{name}` path `{item['declared']}` does not resolve from the YAML location; actual files were found in the extracted `{SOURCE_SPLIT_NAMES.get('val' if name == 'valid' else name, name)}` split directory."
        for name, item in audit["source_yaml_split_paths"].items()
        if not item["resolved_exists"]
    )
    if not split_warning:
        split_warning = "- All declared split paths resolve from the source YAML."

    audit_report = f"""# Real Dataset Audit

## Dataset and method

- Dataset: `viswaprakash1990/garbage-detection`
- Source root: `{audit['source_root']}`
- Annotation format: YOLO object-detection text rows (`class_id x_center y_center width height`), confirmed by inspecting files.
- Source class mapping: `data.yaml`, `nc={len(classes)}`, Roboflow-declared license: `{audit['source_license']}`.
- Source split folders: `train`, `valid`, and `test`; source files are preserved as supplied.
- The processed output is re-split deterministically 70/15/15 with grouped stratification. The
  reviewed pHash candidate links are kept within a single split, and source class balance is
  considered during assignment.
- Source split path notes:
{split_warning}

## Measured inventory

- Extracted files: {counts['source_files']}
- Images: {counts['images']} ({counts['decoded_images']} fully decoded; {counts['corrupt_images']} unreadable)
- Pillow-decoded formats: {formats}
- File extensions: {extension_counts}
- Annotation files: {counts['labels']}
- Valid bounding-box instances: {counts['valid_boxes']}
- Missing annotations: {counts['missing_labels']}
- Empty annotation files: {counts['empty_labels']}
- Orphan annotation files: {counts['orphan_labels']}
- Duplicate image stems: {counts['duplicate_image_stems']}
- Exact duplicate image pairs: {counts['exact_duplicate_image_pairs']} (cross-split: {counts['cross_split_exact_duplicate_pairs']})
- Perceptual near-duplicate candidates (pHash Hamming distance <= {audit['near_duplicate_threshold']}): {counts['near_duplicate_pairs']} (cross-split: {counts['cross_split_near_duplicate_pairs']}; see `configs/dataset_quality_decisions.yaml` for pair decisions; pHash alone does not trigger deletion)
- Duplicate bounding-box rows in labels: {counts['duplicate_annotation_rows']}
- Duplicate annotation-content groups across files: {counts['duplicate_label_file_groups']} (reported for review; not automatically removed)

## Class mapping and distribution

| ID | Name | Images containing class | Valid instances | Instance share |
|---:|---|---:|---:|---:|
{class_table}

## Source split counts

| Split | Images | Label files | Valid boxes | Missing labels | Orphan labels |
|---|---:|---:|---:|---:|---:|
{split_table}

## Issues

| Finding | Count |
|---|---:|
{error_table}

Warnings: {len(audit['warnings'])}. See `reports/tables/source_warnings.csv` and `reports/tables/invalid_annotations.csv` for details.

## EDA outputs

{figure_links}

Annotated source samples:
{sample_links}

Suspicious annotation samples:
{suspicious_links}

Perceptual-duplicate comparison sheets:
{duplicate_links}

No source file was modified during this audit. Full per-image and per-box measurements are in `reports/tables/`.
"""

    eda_report = f"""# Real Dataset EDA

All values below were measured from the extracted source dataset; no synthetic samples were used.

- Images: {counts['images']}; decoded images: {counts['decoded_images']}; corrupt/unreadable: {counts['corrupt_images']}.
- Formats: {formats}.
- Image file size (bytes): {audit['image_statistics']['file_size_bytes']}.
- Width distribution (pixels): {audit['image_statistics']['width_pixels']}.
- Height distribution (pixels): {audit['image_statistics']['height_pixels']}.
- Aspect ratio (width/height): {audit['image_statistics']['aspect_ratio']}.
- Bounding boxes: {counts['valid_boxes']} valid instances.
- Normalized box width: {audit['box_statistics']['width_normalized']}.
- Normalized box height: {audit['box_statistics']['height_normalized']}.
- Normalized box area: {audit['box_statistics']['area_normalized']}.
- Objects per image frequency: `reports/tables/objects_per_image.csv`.
- Multi-class images: {counts['multi_class_images']}.

## Class counts

{class_table}

## Charts and tables

See `reports/figures/` for distributions and `reports/tables/` for image-level, box-level,
class, split, co-occurrence, and suspicious-sample CSVs. Sample visualization files are under
`reports/samples/annotated/`.
"""
    return {
        "REAL_DATASET_AUDIT.md": audit_report,
        "EDA_REPORT.md": eda_report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit an extracted YOLO dataset and generate real EDA")
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--near-duplicate-threshold", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.near_duplicate_threshold <= 64:
        parser.error("--near-duplicate-threshold must be between 0 and 64")

    source_root = args.source_dir.resolve()
    audit = audit_source_dataset(source_root, args.near_duplicate_threshold)
    _, class_names, _ = load_source_layout(source_root)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    table_dir = args.report_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir = args.metadata_dir
    metadata_dir.mkdir(parents=True, exist_ok=True)

    inventory = inventory_files(source_root)
    manifest_path = metadata_dir / "source_integrity_before.json"
    if not manifest_path.exists():
        write_json(
            manifest_path,
            {
                "source_root": str(source_root),
                "files": inventory,
            },
        )
    baseline = json.loads(manifest_path.read_text(encoding="utf-8"))
    baseline_files = {item["path"]: (item["size_bytes"], item["sha256"]) for item in baseline["files"]}
    current_files = {item["path"]: (item["size_bytes"], item["sha256"]) for item in inventory}
    integrity = {
        "baseline_file_count": len(baseline_files),
        "current_file_count": len(current_files),
        "missing_files": sorted(set(baseline_files) - set(current_files)),
        "extra_files": sorted(set(current_files) - set(baseline_files)),
        "modified_files": sorted(
            path
            for path in set(baseline_files) & set(current_files)
            if baseline_files[path] != current_files[path]
        ),
    }
    integrity["passed"] = not any(
        (integrity["missing_files"], integrity["extra_files"], integrity["modified_files"])
    )
    audit["source_integrity"] = integrity

    archive_result = None
    if args.archive:
        archive_result = verify_archive_extraction(args.archive.resolve(), source_root)
        audit["archive_extraction_verification"] = archive_result
        acquisition_path = metadata_dir / "dataset_acquisition.json"
        if acquisition_path.is_file():
            acquisition = json.loads(acquisition_path.read_text(encoding="utf-8"))
            expected_hash = acquisition.get("archive", {}).get("sha256")
            archive_result["matches_acquisition_record"] = (
                expected_hash is None or expected_hash == archive_result["archive_sha256"]
            )
            if not archive_result["matches_acquisition_record"]:
                archive_result["passed"] = False
                audit["warnings"].append(
                    {
                        "code": "archive_hash_mismatch",
                        "message": "Current source archive SHA-256 does not match acquisition metadata",
                    }
                )

    warnings = [
        {"code": "source_warning", "message": item["message"]}
        for item in audit["warnings"]
    ]
    error_rows = audit["errors"]
    _write_csv(table_dir / "source_image_inventory.csv", audit["image_rows"])
    _write_csv(table_dir / "bounding_boxes.csv", audit["box_rows"])
    _write_csv(table_dir / "invalid_annotations.csv", error_rows)
    _write_csv(table_dir / "orphan_labels.csv", audit["orphan_labels"])
    _write_csv(table_dir / "duplicate_stems.csv", audit["duplicate_stems"])
    _write_csv(table_dir / "duplicate_annotation_rows.csv", audit["duplicate_annotation_rows"])
    _write_csv(table_dir / "exact_image_duplicates.csv", audit["exact_duplicate_pairs"])
    _write_csv(table_dir / "near_duplicate_candidates.csv", audit["near_duplicate_pairs"])
    _write_csv(table_dir / "duplicate_annotation_files.csv", [
        {"duplicate_group": group_index, "label_path": path}
        for group_index, group in enumerate(audit["duplicate_label_file_groups"], start=1)
        for path in group
    ])
    _write_csv(table_dir / "class_distribution.csv", audit["class_distribution"])
    _write_csv(
        table_dir / "split_class_distribution.csv",
        [
            {
                "split": split,
                "class_id": class_id,
                **details,
            }
            for split, classes in audit["split_class_distribution"].items()
            for class_id, details in classes.items()
        ],
    )
    _write_csv(table_dir / "class_cooccurrence.csv", audit["class_cooccurrence"])
    _write_csv(table_dir / "source_warnings.csv", warnings)
    _write_csv(
        table_dir / "objects_per_image.csv",
        [
            {"objects": int(object_count), "images": image_count}
            for object_count, image_count in audit["box_statistics"]["objects_per_image"].items()
        ],
    )
    suspicious_rows = [
        row
        for row in audit["image_rows"]
        if row["image_error"] or row["label_errors"] or row["duplicate_annotation_rows"]
    ]
    _write_csv(table_dir / "suspicious_samples.csv", suspicious_rows)
    dimensions = [
        {"dimensions": value, "images": count}
        for value, count in Counter(
            f"{row['width']}x{row['height']}"
            for row in audit["image_rows"]
            if row["width"] is not None and row["height"] is not None
        ).most_common()
    ]
    _write_csv(table_dir / "image_dimensions.csv", dimensions)

    figures = _make_charts(audit, args.report_dir)
    samples = _render_annotated_samples(
        source_root, audit, class_names, args.report_dir / "samples" / "annotated"
    )
    suspicious_samples = _render_suspicious_samples(
        source_root, audit, class_names, args.report_dir / "samples" / "suspicious"
    )
    near_duplicate_samples = _render_near_duplicate_pairs(
        source_root, audit, args.report_dir / "samples" / "near_duplicates"
    )
    audit["near_duplicate_threshold"] = args.near_duplicate_threshold
    audit["generated_figures"] = figures
    audit["annotated_samples"] = samples
    audit["suspicious_samples"] = suspicious_samples
    audit["near_duplicate_samples"] = near_duplicate_samples

    # Keep the JSON summary compact; full row-level records are persisted to CSV.
    summary = {
        key: value
        for key, value in audit.items()
        if key
        not in {
            "image_rows",
            "box_rows",
            "errors",
            "orphan_labels",
            "duplicate_stems",
            "duplicate_annotation_rows",
            "exact_duplicate_pairs",
            "near_duplicate_pairs",
            "duplicate_label_file_groups",
            "multi_class_images",
            "suspicious_samples",
            "near_duplicate_samples",
        }
    }
    summary["errors"] = error_rows
    write_json(metadata_dir / "dataset_audit.json", summary)

    docs = _markdown_report(
        audit, figures, samples, suspicious_samples, near_duplicate_samples
    )
    for filename, content in docs.items():
        (args.report_dir / filename).write_text(content, encoding="utf-8")

    print(
        json.dumps(
            {
                "images": audit["counts"]["images"],
                "valid_boxes": audit["counts"]["valid_boxes"],
                "corrupt_images": audit["counts"]["corrupt_images"],
                "missing_labels": audit["counts"]["missing_labels"],
                "orphan_labels": audit["counts"]["orphan_labels"],
                "invalid_annotation_lines": audit["counts"]["invalid_annotation_lines"],
                "exact_duplicate_pairs": audit["counts"]["exact_duplicate_image_pairs"],
                "near_duplicate_pairs": audit["counts"]["near_duplicate_pairs"],
                "source_integrity_passed": integrity["passed"],
                "archive_extraction_passed": (
                    archive_result["passed"] if archive_result else None
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
