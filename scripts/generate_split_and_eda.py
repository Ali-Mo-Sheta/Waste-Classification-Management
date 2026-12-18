"""Generate a reproducible StratifiedGroupKFold 70/15/15 split manifest from data/cleaned
and compute real measured EDA statistics and figures without modifying data/cleaned.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
CLEANED_DIR = REPO_ROOT / "data" / "cleaned"
DECISIONS_PATH = REPO_ROOT / "configs" / "dataset_quality_decisions.yaml"
MANIFEST_OUT = REPO_ROOT / "data" / "metadata" / "stratified_split_manifest.json"
STATS_OUT = REPO_ROOT / "data" / "metadata" / "cleaned_dataset_stats.json"
FIG_DIR = REPO_ROOT / "reports" / "figures"

CLASS_NAMES = [
    "BIODEGRADABLE",
    "CARDBOARD",
    "GLASS",
    "METAL",
    "PAPER",
    "PLASTIC",
]
SPLITS = ["train", "valid", "test"]
SEED = 42


class UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def load_group_pairs(decisions_path: Path, valid_paths: set[str]) -> list[tuple[str, str]]:
    if not decisions_path.exists():
        return []
    data = yaml.safe_load(decisions_path.read_text(encoding="utf-8")) or {}
    pairs = []
    for entry in data.get("near_duplicate_reviews", []):
        if entry.get("decision") in {"group_only", "duplicate"}:
            pa = entry.get("path_a", "").replace("\\", "/")
            pb = entry.get("path_b", "").replace("\\", "/")
            if pa in valid_paths and pb in valid_paths:
                pairs.append((pa, pb))
    return pairs


def scan_cleaned_dataset() -> tuple[list[dict], list[dict]]:
    image_records: list[dict] = []
    box_records: list[dict] = []

    for split in SPLITS:
        img_dir = CLEANED_DIR / split / "images"
        lbl_dir = CLEANED_DIR / split / "labels"
        if not img_dir.exists():
            raise FileNotFoundError(f"Missing directory: {img_dir}")
        images = sorted(
            p for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        for img_path in images:
            rel_img = f"{split}/images/{img_path.name}"
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            rel_lbl = f"{split}/labels/{img_path.stem}.txt"
            if not lbl_path.exists():
                raise FileNotFoundError(f"Missing label for {rel_img}: {lbl_path}")

            with Image.open(img_path) as im:
                width, height = im.size
                img_format = im.format

            file_size = img_path.stat().st_size
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            cls_counter = Counter()
            for ln in lines:
                parts = ln.split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])
                cls_counter[cid] += 1
                box_records.append({
                    "orig_split": split,
                    "class_id": cid,
                    "class_name": CLASS_NAMES[cid],
                    "x_center": xc,
                    "y_center": yc,
                    "width": bw,
                    "height": bh,
                    "area": bw * bh,
                })

            # Primary stratification label: dominant class in the image (tie-break by rarer class/ID)
            if cls_counter:
                # Prefer rarer classes only on exact tie; otherwise majority class
                primary_class = max(cls_counter.items(), key=lambda kv: (kv[1], kv[0]))[0]
            else:
                primary_class = -1

            image_records.append({
                "rel_image": rel_img,
                "rel_label": rel_lbl,
                "orig_split": split,
                "width": width,
                "height": height,
                "format": img_format,
                "file_size": file_size,
                "num_boxes": len(lines),
                "num_classes": len(cls_counter),
                "class_counts": {str(k): int(v) for k, v in sorted(cls_counter.items())},
                "primary_class": primary_class,
            })

    return image_records, box_records


def build_stratified_group_split(image_records: list[dict]) -> dict:
    valid_paths = {r["rel_image"] for r in image_records}
    pairs = load_group_pairs(DECISIONS_PATH, valid_paths)
    uf = UnionFind(sorted(valid_paths))
    for pa, pb in pairs:
        uf.union(pa, pb)

    groups = np.array([uf.find(r["rel_image"]) for r in image_records])
    labels = np.array([r["primary_class"] for r in image_records])
    indices = np.arange(len(image_records))

    # 20 folds -> 14 train (70%), 3 val (15%), 3 test (15%)
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    fold_assignments = np.full(len(image_records), -1, dtype=int)
    for fold_idx, (_, test_idx) in enumerate(sgkf.split(indices, labels, groups)):
        fold_assignments[test_idx] = fold_idx

    split_map: dict[str, str] = {}
    new_split_counts = Counter()
    for i, rec in enumerate(image_records):
        fold = int(fold_assignments[i])
        if fold < 14:
            sp = "train"
        elif fold < 17:
            sp = "val"
        else:
            sp = "test"
        split_map[rec["rel_image"]] = sp
        rec["new_split"] = sp
        new_split_counts[sp] += 1

    # Verify zero group leakage across new splits
    group_to_splits: dict[str, set[str]] = defaultdict(set)
    for i, rec in enumerate(image_records):
        group_to_splits[groups[i]].add(rec["new_split"])
    leaked_groups = [g for g, sps in group_to_splits.items() if len(sps) > 1]
    if leaked_groups:
        raise RuntimeError(f"Group leakage detected across new splits: {len(leaked_groups)} groups")

    # Compute per-split stats
    split_stats = {}
    for sp in ["train", "val", "test"]:
        recs = [r for r in image_records if r["new_split"] == sp]
        box_cls = Counter()
        img_cls = Counter()
        multi_cls = 0
        for r in recs:
            if r["num_classes"] > 1:
                multi_cls += 1
            for cid_str, cnt in r["class_counts"].items():
                cid = int(cid_str)
                box_cls[CLASS_NAMES[cid]] += cnt
                img_cls[CLASS_NAMES[cid]] += 1
        split_stats[sp] = {
            "images": len(recs),
            "boxes": sum(r["num_boxes"] for r in recs),
            "multi_class_images": multi_cls,
            "images_per_class": {c: img_cls[c] for c in CLASS_NAMES},
            "boxes_per_class": {c: box_cls[c] for c in CLASS_NAMES},
        }

    return {
        "strategy": "StratifiedGroupKFold",
        "n_splits": 20,
        "train_folds": "0-13 (70%)",
        "val_folds": "14-16 (15%)",
        "test_folds": "17-19 (15%)",
        "seed": SEED,
        "grouped_pairs_applied": len(pairs),
        "leaked_groups": len(leaked_groups),
        "source_dir": "data/cleaned",
        "classes": CLASS_NAMES,
        "split_stats": split_stats,
        "assignments": [
            {
                "rel_image": r["rel_image"],
                "rel_label": r["rel_label"],
                "orig_split": r["orig_split"],
                "new_split": r["new_split"],
            }
            for r in image_records
        ],
    }


def make_figures(image_records: list[dict], box_records: list[dict], manifest: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    img_df = pd.DataFrame(image_records)
    box_df = pd.DataFrame(box_records)

    # 1. Class distribution (instances and images)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    box_counts = box_df["class_name"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    colors = plt.cm.tab10(np.linspace(0, 0.6, len(CLASS_NAMES)))
    axes[0].bar(CLASS_NAMES, box_counts.values, color=colors)
    axes[0].set_title("Bounding-Box Instances per Class (data/cleaned)")
    axes[0].set_ylabel("Number of Boxes")
    axes[0].tick_params(axis="x", rotation=25)
    for i, v in enumerate(box_counts.values):
        axes[0].text(i, v + max(box_counts.values) * 0.015, f"{v:,}", ha="center", va="bottom", fontsize=8)

    img_counts = {c: 0 for c in CLASS_NAMES}
    for r in image_records:
        for cid_str in r["class_counts"]:
            img_counts[CLASS_NAMES[int(cid_str)]] += 1
    axes[1].bar(CLASS_NAMES, [img_counts[c] for c in CLASS_NAMES], color=colors)
    axes[1].set_title("Images Containing Each Class (data/cleaned)")
    axes[1].set_ylabel("Number of Images")
    axes[1].tick_params(axis="x", rotation=25)
    for i, c in enumerate(CLASS_NAMES):
        v = img_counts[c]
        axes[1].text(i, v + max(img_counts.values()) * 0.015, f"{v:,}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Original vs Stratified split comparison (% of boxes per class)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, (title, split_col, split_names) in zip(
        axes,
        [
            ("Original data/cleaned Splits (% boxes/split)", "orig_split", ["train", "valid", "test"]),
            ("StratifiedGroupKFold 70/15/15 Splits (% boxes/split)", "new_split", ["train", "val", "test"]),
        ],
    ):
        x = np.arange(len(CLASS_NAMES))
        w = 0.25
        for idx, sp in enumerate(split_names):
            if split_col == "orig_split":
                sub = box_df[box_df["orig_split"] == sp]["class_name"].value_counts().reindex(CLASS_NAMES, fill_value=0)
                total = max(sub.sum(), 1)
                pcts = (sub.values / total) * 100
            else:
                d = manifest["split_stats"][sp]["boxes_per_class"]
                total = max(sum(d.values()), 1)
                pcts = [d[c] / total * 100 for c in CLASS_NAMES]
            ax.bar(x + (idx - 1) * w, pcts, w, label=sp)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(CLASS_NAMES, rotation=25)
        ax.set_ylabel("Share of Split Boxes (%)")
        ax.legend()
    plt.tight_layout()
    fig.savefig(FIG_DIR / "split_comparison.png", dpi=150)
    plt.close(fig)

    # 3. Bounding-box width, height, and area distributions
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].hist(box_df["width"], bins=40, color="#2b6cb0", edgecolor="white")
    axes[0].set_title("Normalized Box Width")
    axes[0].set_xlabel("width")
    axes[0].set_ylabel("Count")
    axes[1].hist(box_df["height"], bins=40, color="#2f855a", edgecolor="white")
    axes[1].set_title("Normalized Box Height")
    axes[1].set_xlabel("height")
    axes[2].hist(np.log10(np.clip(box_df["area"], 1e-6, 1.0)), bins=40, color="#b7791f", edgecolor="white")
    axes[2].set_title("Log10(Normalized Box Area)")
    axes[2].set_xlabel("log10(area)")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "bounding_box_distributions.png", dpi=150)
    plt.close(fig)

    # 4. Objects per image distribution (clipped view + summary)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    counts = np.clip(img_df["num_boxes"].values, 0, 50)
    ax.hist(counts, bins=50, color="#805ad5", edgecolor="white")
    ax.set_title("Objects per Image Distribution (clipped at 50; max={})".format(int(img_df["num_boxes"].max())))
    ax.set_xlabel("Number of Bounding Boxes (50 = 50+)")
    ax.set_ylabel("Number of Images")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "objects_per_image.png", dpi=150)
    plt.close(fig)


def summarize_series(arr: np.ndarray) -> dict:
    return {
        "count": int(len(arr)),
        "min": float(np.min(arr)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def main() -> int:
    print("Scanning data/cleaned ...")
    image_records, box_records = scan_cleaned_dataset()
    print(f"Found {len(image_records)} images, {len(box_records)} boxes.")

    print("Building deterministic StratifiedGroupKFold 70/15/15 split manifest ...")
    manifest = build_stratified_group_split(image_records)
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Original split stats
    orig_stats = {}
    for sp in SPLITS:
        recs = [r for r in image_records if r["orig_split"] == sp]
        box_cls = Counter()
        img_cls = Counter()
        for r in recs:
            for cid_str, cnt in r["class_counts"].items():
                cname = CLASS_NAMES[int(cid_str)]
                box_cls[cname] += cnt
                img_cls[cname] += 1
        orig_stats[sp] = {
            "images": len(recs),
            "boxes": sum(r["num_boxes"] for r in recs),
            "multi_class_images": sum(1 for r in recs if r["num_classes"] > 1),
            "images_per_class": {c: img_cls[c] for c in CLASS_NAMES},
            "boxes_per_class": {c: box_cls[c] for c in CLASS_NAMES},
        }

    box_w = np.array([b["width"] for b in box_records])
    box_h = np.array([b["height"] for b in box_records])
    box_a = np.array([b["area"] for b in box_records])
    obj_per_img = np.array([r["num_boxes"] for r in image_records])
    widths = Counter(r["width"] for r in image_records)
    heights = Counter(r["height"] for r in image_records)
    formats = Counter(r["format"] for r in image_records)
    file_sizes = np.array([r["file_size"] for r in image_records])

    stats = {
        "total_images": len(image_records),
        "total_boxes": len(box_records),
        "multi_class_images": sum(1 for r in image_records if r["num_classes"] > 1),
        "formats": dict(formats),
        "image_widths": {str(k): int(v) for k, v in widths.items()},
        "image_heights": {str(k): int(v) for k, v in heights.items()},
        "file_size_bytes": summarize_series(file_sizes),
        "box_width_norm": summarize_series(box_w),
        "box_height_norm": summarize_series(box_h),
        "box_area_norm": summarize_series(box_a),
        "objects_per_image": summarize_series(obj_per_img),
        "orig_split_stats": orig_stats,
        "stratified_split_stats": manifest["split_stats"],
    }
    STATS_OUT.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("Generating EDA figures ...")
    make_figures(image_records, box_records, manifest)

    print("\n=== STRATIFIED GROUP SPLIT STATS ===")
    for sp, d in manifest["split_stats"].items():
        print(f"\n{sp.upper()}: {d['images']} images | {d['boxes']} boxes | multi-class={d['multi_class_images']}")
        for c in CLASS_NAMES:
            print(f"  {c:14s}: imgs={d['images_per_class'][c]:5d}, boxes={d['boxes_per_class'][c]:6d}")
    print(f"\nWrote {MANIFEST_OUT}")
    print(f"Wrote {STATS_OUT}")
    print(f"Wrote figures to {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
