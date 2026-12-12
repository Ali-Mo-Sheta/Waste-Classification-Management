#!/usr/bin/env python3
"""Generate source-preserving visual evidence for duplicate-image label conflicts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import imagehash
import yaml
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


EXPECTED_CONFLICTS = 17
IOU_MATCH_THRESHOLD = 0.5
EXACT_COORDINATE_TOLERANCE = 1e-8
COLORS = {
    "shared": (28, 155, 74),
    "a": (240, 115, 35),
    "b": (30, 115, 220),
    "a_unmatched": (195, 40, 40),
    "b_unmatched": (140, 50, 165),
    "background": (250, 250, 250),
    "text": (20, 20, 20),
}
RECOMMENDATIONS = {
    "AC-01": ("prefer_a", "A and B cover the same bottle. Their top edges are nearly identical, while A's lower edge ends closer to the visible bottle boundary; the difference is only a few pixels."),
    "AC-02": ("human_review", "Both boxes cover the same broad crumpled-paper region and differ only modestly in placement. The rendered comparison does not show a defensible clear winner."),
    "AC-03": ("human_review", "Three of six boxes match exactly; the remaining three have small edge shifts around bags. The bag boundaries are irregular and the overlay does not establish which extent is intended."),
    "AC-04": ("human_review", "The pair differs across a dense 81-versus-77 fruit annotation set. Numerous overlapping boxes make object-by-object correspondence uncertain; review the original labels and full-resolution images."),
    "AC-05": ("human_review", "Both single boxes surround the same avocado and differ slightly in position and size. The small silhouette-edge differences are not decisive at the available image resolution."),
    "AC-06": ("human_review", "The broccoli pair has 12 versus 15 boxes with overlapping, differently grouped regions. Object-level coverage cannot be reliably reconciled from these overlays alone."),
    "AC-07": ("human_review", "Both files contain three large CARDBOARD boxes over the same box arrangement, with small boundary shifts. The apparent overlaps make the intended individual-object boundaries ambiguous."),
    "AC-08": ("human_review", "Both single GLASS boxes cover the same jar. The size difference is small and the thin, reflective jar edge does not establish which box better follows the intended boundary."),
    "AC-09": ("prefer_a", "Both versions identify the same two METAL cans. A's boxes are slightly tighter around the visible can silhouettes, while B extends farther into background; this remains a recommendation, not approval."),
    "AC-10": ("human_review", "Both files contain five METAL boxes over a three-can composition. Several boxes overlap, and the overlay does not make the intended object grouping clear enough to select one annotation set."),
    "AC-11": ("human_review", "Both files contain six METAL boxes over the same six-can arrangement, but every box shifts slightly. No consistent visual advantage is clear across the full set."),
    "AC-12": ("prefer_b", "The image shows a detached lid above an open can body. B labels those two separated visible objects; A contains those regions plus an additional large box enclosing both, which duplicates their coverage."),
    "AC-13": ("prefer_a", "Both files identify the two visible METAL cans. A's boxes end closer to the visible can boundaries; B extends farther beyond the objects. The source pair includes a color-edited image, so confirm before approval."),
    "AC-14": ("prefer_a", "Both single PAPER boxes surround the same crumpled-paper item. A's smaller box follows the visible paper more closely; B extends farther into the surrounding white background."),
    "AC-15": ("prefer_a", "Both single PAPER boxes cover the same brochure. A includes more of the visible upper edge while their lower edges are essentially aligned; the visual evidence slightly favors A."),
    "AC-16": ("human_review", "Both files have two PAPER boxes for the two foam cups, with small shifts on both instances. The isolated cup edges on white backgrounds do not clearly favor either annotation."),
    "AC-17": ("human_review", "Both files contain a bottle box and a separate cap box. The two versions differ by only a few pixels, and the white bottle edge is low-contrast, so human review is needed."),
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _label_path(image_path: str) -> str:
    image = PurePosixPath(image_path)
    return str(image.parent.parent / "labels" / f"{image.stem}.txt")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_boxes(path: Path, class_names: list[str]) -> list[dict[str, Any]]:
    boxes = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = raw_line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"{path}:{line_number}: expected 5 YOLO fields")
        class_id = int(fields[0])
        values = tuple(float(value) for value in fields[1:])
        if not 0 <= class_id < len(class_names):
            raise ValueError(f"{path}:{line_number}: unknown class id {class_id}")
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{path}:{line_number}: non-finite box coordinate")
        width, height = values[2:]
        if width <= 0 or height <= 0:
            raise ValueError(f"{path}:{line_number}: non-positive box dimensions")
        if any(value < 0 or value > 1 for value in values):
            raise ValueError(f"{path}:{line_number}: coordinate outside normalized bounds")
        boxes.append(
            {
                "class_id": class_id,
                "class_name": class_names[class_id],
                "xywh": values,
                "line": line_number,
            }
        )
    return boxes


def _xyxy(box: dict[str, Any]) -> tuple[float, float, float, float]:
    x_center, y_center, width, height = box["xywh"]
    return (
        x_center - width / 2,
        y_center - height / 2,
        x_center + width / 2,
        y_center + height / 2,
    )


def _iou(first: dict[str, Any], second: dict[str, Any]) -> float:
    ax1, ay1, ax2, ay2 = _xyxy(first)
    bx1, by1, bx2, by2 = _xyxy(second)
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union if union else 0.0


def _same_box(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return first["class_id"] == second["class_id"] and all(
        abs(left - right) <= EXACT_COORDINATE_TOLERANCE
        for left, right in zip(first["xywh"], second["xywh"], strict=True)
    )


def _match_boxes(
    boxes_a: list[dict[str, Any]], boxes_b: list[dict[str, Any]]
) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    possibilities = [
        (_iou(box_a, box_b), index_a, index_b)
        for index_a, box_a in enumerate(boxes_a)
        for index_b, box_b in enumerate(boxes_b)
        if box_a["class_id"] == box_b["class_id"]
        and _iou(box_a, box_b) >= IOU_MATCH_THRESHOLD
    ]
    matched_a: set[int] = set()
    matched_b: set[int] = set()
    matches = []
    for _, index_a, index_b in sorted(possibilities, reverse=True):
        if index_a not in matched_a and index_b not in matched_b:
            matched_a.add(index_a)
            matched_b.add(index_b)
            matches.append((index_a, index_b))
    return matches, set(range(len(boxes_a))) - matched_a, set(range(len(boxes_b))) - matched_b


def _font(size: int = 14) -> ImageFont.ImageFont:
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    )
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _draw_boxes(
    image: Image.Image,
    boxes: list[dict[str, Any]],
    other_boxes: list[dict[str, Any]],
    side: str,
    matches: list[tuple[int, int]],
    unmatched: set[int],
) -> Image.Image:
    result = image.convert("RGB").copy()
    draw = ImageDraw.Draw(result)
    font = _font(max(10, min(14, result.width // 30)))
    width, height = result.size
    matched_indices = {
        pair[0] if side == "a" else pair[1]
        for pair in matches
    }
    counterpart_indices = {
        index_a: index_b for index_a, index_b in matches
    } if side == "a" else {
        index_b: index_a for index_a, index_b in matches
    }
    for index, box in enumerate(boxes):
        if index in matched_indices and _same_box(
            box, other_boxes[counterpart_indices[index]]
        ):
            color = COLORS["shared"]
        elif index in unmatched:
            color = COLORS[f"{side}_unmatched"]
        else:
            color = COLORS[side]
        left, top, right, bottom = _xyxy(box)
        pixel_box = (left * width, top * height, right * width, bottom * height)
        draw.rectangle(pixel_box, outline=color, width=max(2, width // 180))
        if len(boxes) > 20:
            label = None
        elif len(boxes) > 8:
            label = f"{side.upper()} L{box['line']}"
        else:
            label = f"{box['class_id']} {box['class_name']} | {side.upper()} L{box['line']}"
        if label:
            label_y = max(0, int(pixel_box[1]) - 17)
            draw.rectangle(
                (int(pixel_box[0]), label_y, int(pixel_box[0]) + int(draw.textlength(label, font=font)) + 6, label_y + 16),
                fill=(255, 255, 255),
            )
            draw.text((int(pixel_box[0]) + 3, label_y), label, fill=color, font=font)
    return result


def _difference_summary(
    boxes_a: list[dict[str, Any]], boxes_b: list[dict[str, Any]]
) -> dict[str, Any]:
    matches, unmatched_a, unmatched_b = _match_boxes(boxes_a, boxes_b)
    exact_matches = sum(_same_box(boxes_a[a], boxes_b[b]) for a, b in matches)
    coordinate_edits = len(matches) - exact_matches
    classes_a = Counter(box["class_id"] for box in boxes_a)
    classes_b = Counter(box["class_id"] for box in boxes_b)
    return {
        "matches": matches,
        "unmatched_a": unmatched_a,
        "unmatched_b": unmatched_b,
        "exact_matches": exact_matches,
        "coordinate_edits": coordinate_edits,
        "only_a": len(unmatched_a),
        "only_b": len(unmatched_b),
        "class_counts_a": dict(sorted(classes_a.items())),
        "class_counts_b": dict(sorted(classes_b.items())),
        "class_count_deltas": {
            str(class_id): classes_a[class_id] - classes_b[class_id]
            for class_id in sorted(set(classes_a) | set(classes_b))
            if classes_a[class_id] != classes_b[class_id]
        },
    }


def _comparison_image(
    source_root: Path,
    case: dict[str, Any],
    boxes_a: list[dict[str, Any]],
    boxes_b: list[dict[str, Any]],
    differences: dict[str, Any],
    output: Path,
) -> None:
    images = []
    for image_path in (case["path_a"], case["path_b"]):
        with Image.open(source_root / image_path) as source_image:
            images.append(source_image.convert("RGB"))
    rendered = [
        _draw_boxes(
            images[0],
            boxes_a,
            boxes_b,
            "a",
            differences["matches"],
            differences["unmatched_a"],
        ),
        _draw_boxes(
            images[1],
            boxes_b,
            boxes_a,
            "b",
            differences["matches"],
            differences["unmatched_b"],
        ),
    ]
    cell_width = max(image.width for image in rendered)
    cell_height = max(image.height for image in rendered)
    header_height = 66
    canvas = Image.new("RGB", (cell_width * 2, cell_height + header_height), COLORS["background"])
    draw = ImageDraw.Draw(canvas)
    details_font = _font(12)
    for index, side in enumerate(("a", "b")):
        x = index * cell_width
        path_name = Path(case[f"path_{side}"]).name
        if len(path_name) > 42:
            path_name = f"{path_name[:19]}...{path_name[-20:]}"
        side_boxes = boxes_a if side == "a" else boxes_b
        box_count = len(side_boxes)
        classes = ", ".join(
            f"{class_id} {class_name}"
            for class_id, class_name in sorted(
                {(box["class_id"], box["class_name"]) for box in side_boxes}
            )
        )
        draw.text(
            (x + 8, 5),
            f"{side.upper()} | {path_name}",
            fill=COLORS["text"],
            font=details_font,
        )
        draw.text(
            (x + 8, 25),
            f"{box_count} boxes | {classes}",
            fill=COLORS["text"],
            font=details_font,
        )
        canvas.paste(rendered[index], (x, header_height))
    draw.text(
        (8, 46),
        "Green exact | orange/blue coordinate difference (A/B) | red/purple unmatched (A/B)",
        fill=COLORS["text"],
        font=details_font,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=92)


def _contact_sheets(comparisons: list[Path], output_dir: Path, cases_per_page: int = 4) -> list[Path]:
    page_paths = []
    for page_start in range(0, len(comparisons), cases_per_page):
        page_cases = comparisons[page_start : page_start + cases_per_page]
        thumbnail_width = 720
        thumbnail_height = 400
        row_height = thumbnail_height + 32
        sheet = Image.new(
            "RGB",
            (thumbnail_width, row_height * len(page_cases)),
            COLORS["background"],
        )
        draw = ImageDraw.Draw(sheet)
        for row_index, comparison_path in enumerate(page_cases):
            with Image.open(comparison_path) as image:
                preview = image.convert("RGB")
                preview.thumbnail((thumbnail_width, thumbnail_height))
            y = row_index * row_height
            draw.text((5, y + 2), comparison_path.stem, fill=COLORS["text"], font=_font(14))
            sheet.paste(preview, (0, y + 24))
        page_path = output_dir / f"contact_sheet_{page_start // cases_per_page + 1:02d}.jpg"
        page_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(page_path, quality=90)
        page_paths.append(page_path)
    return page_paths


def _class_display(class_counts: dict[int, int], class_names: list[str]) -> str:
    return "; ".join(
        f"{class_id} {class_names[class_id]}: {count}"
        for class_id, count in sorted(class_counts.items())
    ) or "(none)"


def _case_description(
    differences: dict[str, Any], class_names: list[str]
) -> str:
    class_a = _class_display(differences["class_counts_a"], class_names)
    class_b = _class_display(differences["class_counts_b"], class_names)
    if differences["coordinate_edits"] and not differences["only_a"] and not differences["only_b"]:
        nature = f"{differences['coordinate_edits']} same-class box(es) differ in coordinates; no class-count change."
    else:
        nature = (
            f"{differences['coordinate_edits']} same-class box(es) are geometrically matched but have "
            f"different coordinates; {differences['only_a']} unmatched A box(es), "
            f"{differences['only_b']} unmatched B box(es)."
        )
    return f"{nature} Class counts A: {class_a}. Class counts B: {class_b}."


def generate(repository_root: Path, source_root: Path, output_dir: Path) -> None:
    repository_root = repository_root.resolve()
    source_root = source_root.resolve()
    output_dir = output_dir.resolve()
    decisions = _read_csv(repository_root / "reports/tables/near_duplicate_decisions.csv")
    candidates = _read_csv(repository_root / "reports/tables/near_duplicate_candidates.csv")
    candidate_index = {
        frozenset((row["path_a"], row["path_b"])): row for row in candidates
    }
    source_yaml = yaml.safe_load((source_root / "data.yaml").read_text(encoding="utf-8"))
    class_names = source_yaml["names"]
    conflicts = [
        row
        for row in decisions
        if row["decision"] == "duplicate"
        and row["labels_equal_sha256"].strip().lower() == "false"
    ]
    if len(conflicts) != EXPECTED_CONFLICTS:
        raise ValueError(f"Expected {EXPECTED_CONFLICTS} conflicts, found {len(conflicts)}")

    original_dir = output_dir / "source_images"
    comparison_dir = output_dir / "comparisons"
    contact_dir = output_dir / "contact_sheets"
    original_dir.mkdir(parents=True, exist_ok=True)
    csv_rows = []
    markdown_cases = []
    decision_cases = []
    comparison_paths = []
    source_hashes_before: dict[Path, str] = {}

    for index, case in enumerate(conflicts, 1):
        conflict_id = f"AC-{index:02d}"
        path_a, path_b = case["path_a"], case["path_b"]
        image_a, image_b = source_root / path_a, source_root / path_b
        label_a, label_b = source_root / _label_path(path_a), source_root / _label_path(path_b)
        for path in (image_a, image_b, label_a, label_b):
            source_hashes_before[path] = _sha256(path)
        boxes_a, boxes_b = _read_boxes(label_a, class_names), _read_boxes(label_b, class_names)
        differences = _difference_summary(boxes_a, boxes_b)
        pair = candidate_index[frozenset((path_a, path_b))]
        image_hash_a, image_hash_b = source_hashes_before[image_a], source_hashes_before[image_b]
        label_hash_a, label_hash_b = source_hashes_before[label_a], source_hashes_before[label_b]
        with Image.open(image_a) as image:
            image_size_a = image.size
            phash_a = str(imagehash.phash(image))
        with Image.open(image_b) as image:
            image_size_b = image.size
            phash_b = str(imagehash.phash(image))
        phash_distance = (int(phash_a, 16) ^ int(phash_b, 16)).bit_count()
        original_names = []
        for side, source_path in (("a", image_a), ("b", image_b)):
            original_name = f"{conflict_id}_{side}_{source_path.name}"
            shutil.copy2(source_path, original_dir / original_name)
            original_names.append(f"source_images/{original_name}")
        comparison_path = comparison_dir / f"{conflict_id}_comparison.jpg"
        _comparison_image(source_root, case, boxes_a, boxes_b, differences, comparison_path)
        comparison_paths.append(comparison_path)
        description = _case_description(differences, class_names)
        recommendation, rationale = RECOMMENDATIONS[conflict_id]
        csv_rows.append(
            {
                "conflict_id": conflict_id,
                "source_image_a": path_a,
                "source_label_a": _label_path(path_a),
                "source_image_b": path_b,
                "source_label_b": _label_path(path_b),
                "image_sha256_a": image_hash_a,
                "image_sha256_b": image_hash_b,
                "image_sha256_equal": image_hash_a == image_hash_b,
                "phash_a": phash_a,
                "phash_b": phash_b,
                "phash_hamming_distance": phash_distance,
                "recorded_phash_distance": pair.get("phash_distance", ""),
                "annotation_sha256_a": label_hash_a,
                "annotation_sha256_b": label_hash_b,
                "annotation_sha256_equal": label_hash_a == label_hash_b,
                "image_dimensions_a": f"{image_size_a[0]}x{image_size_a[1]}",
                "image_dimensions_b": f"{image_size_b[0]}x{image_size_b[1]}",
                "boxes_a": len(boxes_a),
                "boxes_b": len(boxes_b),
                "class_counts_a": _class_display(differences["class_counts_a"], class_names),
                "class_counts_b": _class_display(differences["class_counts_b"], class_names),
                "exact_box_matches": differences["exact_matches"],
                "coordinate_edits_same_class": differences["coordinate_edits"],
                "unmatched_boxes_a": differences["only_a"],
                "unmatched_boxes_b": differences["only_b"],
                "class_count_deltas_a_minus_b": json.dumps(differences["class_count_deltas"], sort_keys=True),
                "boxes_a_json": json.dumps(boxes_a, separators=(",", ":")),
                "boxes_b_json": json.dumps(boxes_b, separators=(",", ":")),
                "matched_box_lines_iou_json": json.dumps(
                    [
                        {
                            "line_a": boxes_a[index_a]["line"],
                            "line_b": boxes_b[index_b]["line"],
                            "iou": round(_iou(boxes_a[index_a], boxes_b[index_b]), 6),
                            "exact": _same_box(boxes_a[index_a], boxes_b[index_b]),
                        }
                        for index_a, index_b in differences["matches"]
                    ],
                    separators=(",", ":"),
                ),
                "difference_summary": description,
                "recommendation": recommendation,
                "recommendation_rationale": rationale,
                "comparison_image": f"comparisons/{comparison_path.name}",
                "original_image_a_copy": original_names[0],
                "original_image_b_copy": original_names[1],
            }
        )
        decision_cases.append(
            {
                "conflict_id": conflict_id,
                "source_image_a": path_a,
                "source_label_a": _label_path(path_a),
                "source_image_b": path_b,
                "source_label_b": _label_path(path_b),
                "comparison_image": f"comparisons/{comparison_path.name}",
                "recommendation": recommendation,
                "recommendation_rationale": rationale,
                "owner_decision": "pending",
                "approved_annotation_source": None,
                "decision_reason": "",
                "reviewer": "",
                "reviewed_at": "",
            }
        )
        markdown_cases.append(
            {
                "id": conflict_id,
                "path_a": path_a,
                "label_a": _label_path(path_a),
                "path_b": path_b,
                "label_b": _label_path(path_b),
                "phash_distance": phash_distance,
                "image_hash_equal": image_hash_a == image_hash_b,
                "boxes_a": len(boxes_a),
                "boxes_b": len(boxes_b),
                "class_a": _class_display(differences["class_counts_a"], class_names),
                "class_b": _class_display(differences["class_counts_b"], class_names),
                "exact": differences["exact_matches"],
                "coordinate_edits": differences["coordinate_edits"],
                "unmatched_a": differences["only_a"],
                "unmatched_b": differences["only_b"],
                "summary": description,
                "recommendation": recommendation,
                "rationale": rationale,
                "comparison": f"comparisons/{comparison_path.name}",
                "original_a": original_names[0],
                "original_b": original_names[1],
            }
        )

    for path, original_hash in source_hashes_before.items():
        if _sha256(path) != original_hash:
            raise RuntimeError(f"Source file changed during review generation: {path}")

    pages = _contact_sheets(comparison_paths, contact_dir)
    _write_csv(output_dir / "annotation_conflicts.csv", csv_rows)
    (output_dir / "owner_decisions.yaml").write_text(
        yaml.safe_dump(
            {
                "instructions": (
                    "Do not change source data. Review each comparison, then set owner_decision to "
                    "approve_recommendation, select_a, select_b, or require_reannotation. If "
                    "approving a prefer_a/prefer_b recommendation, set approved_annotation_source "
                    "to source_label_a/source_label_b accordingly. A human_review recommendation "
                    "must not be approved without selecting a label source or requiring reannotation. "
                    "Keep pending unless explicitly decided by the project owner."
                ),
                "allowed_owner_decisions": [
                    "pending",
                    "approve_recommendation",
                    "select_a",
                    "select_b",
                    "require_reannotation",
                ],
                "cases": decision_cases,
            },
            sort_keys=False,
            allow_unicode=False,
        ),
        encoding="utf-8",
    )
    lines = [
        "# Annotation Conflict Visual Review",
        "",
        "## Scope and guardrails",
        "",
        f"This package covers all {len(markdown_cases)} records in `near_duplicate_decisions.csv` "
        "with `decision=duplicate` and different annotation SHA-256 hashes. Source images and "
        "labels were read only; byte-for-byte copies of the original images and their SHA-256 "
        "values are recorded in `annotation_conflicts.csv`. No annotation was changed, merged, "
        "or selected, and the preparation/validation pipeline was not rerun.",
        "",
        "The pair-level perceptual hash is recomputed from each source image and its Hamming "
        "distance is reported. Annotation rows are parsed as YOLO `(class_id, x_center, "
        "y_center, width, height)`. Same-class boxes are paired greedily by IoU >= "
        f"{IOU_MATCH_THRESHOLD}; exact matches require coordinate equality within "
        f"{EXACT_COORDINATE_TOLERANCE:g}. A box pair below that threshold is shown as unmatched. "
        "The matching is a comparison aid, not a label-correction algorithm.",
        "",
        "## How to review",
        "",
        "- Open each comparison; orange outlines are from A, blue from B, and green are exact shared boxes.",
        "- Inspect the corresponding original image copies in `source_images/` when overlay occlusion matters.",
        "- Review normalized coordinates and class counts in `annotation_conflicts.csv`.",
        "- Record an explicit decision in `owner_decisions.yaml`. The default for every case is `pending`.",
        "- Do not rerun preparation until all 17 owner decisions have been recorded and the approved choice is applied through the project quality-decision workflow.",
        "",
        "## Contact sheets",
        "",
    ]
    lines.extend(f"- [{page.name}]({contact_dir.name}/{page.name})" for page in pages)
    lines.extend(["", "## Case findings", ""])
    for case in markdown_cases:
        lines.extend(
            [
                f"### {case['id']}",
                "",
                f"![{case['id']} annotation comparison]({case['comparison']})",
                "",
                f"- A image/label: `{case['path_a']}` / `{case['label_a']}`",
                f"- B image/label: `{case['path_b']}` / `{case['label_b']}`",
                f"- Image SHA-256 equal: `{case['image_hash_equal']}`; pHash Hamming distance: `{case['phash_distance']}`.",
                f"- Box counts: A `{case['boxes_a']}`, B `{case['boxes_b']}`; class counts: A `{case['class_a']}`, B `{case['class_b']}`.",
                f"- Exact shared boxes: `{case['exact']}`; same-class coordinate edits: `{case['coordinate_edits']}`; unmatched A/B boxes: `{case['unmatched_a']}` / `{case['unmatched_b']}`.",
                f"- Measured discrepancy: {case['summary']}",
                f"- Recommendation: **{case['recommendation']}**. {case['rationale']}",
                f"- Original image copies: [{case['id']} A]({case['original_a']}), [{case['id']} B]({case['original_b']}).",
                "",
            ]
        )
    lines.extend(
        [
            "## Decision status",
            "",
            "All 17 cases remain unresolved and pending owner review, including the cases with a preferred candidate. "
            "A recommendation is not approval. No annotation corrections have been approved. "
            "The dataset remains blocked from training-readiness status until the project owner decides these cases "
            "and the approved decisions are applied and independently validated.",
            "",
        ]
    )
    (output_dir / "ANNOTATION_CONFLICT_REVIEW.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "conflicts": len(conflicts),
                "source_files_hash_checked": len(source_hashes_before),
                "source_files_unchanged": True,
                "comparison_images": len(comparison_paths),
                "contact_sheet_pages": len(pages),
                "output_dir": str(output_dir),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate visual evidence for confirmed duplicate-image annotation conflicts"
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("data/interim/GARBAGE CLASSIFICATION"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/annotation_review"))
    args = parser.parse_args()
    repository_root = Path(__file__).resolve().parents[1]
    source_root = args.source_root
    if not source_root.is_absolute():
        source_root = repository_root / source_root
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = repository_root / output_dir
    generate(repository_root, source_root, output_dir)


if __name__ == "__main__":
    main()
