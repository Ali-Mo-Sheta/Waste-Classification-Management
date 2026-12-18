"""Build a reproducible YOLO dataset directory view from data/cleaned and a split manifest.

Never modifies data/cleaned. Uses symlinks where supported (Linux/Kaggle), falling back to
hardlinks or file copies on Windows.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import yaml


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src.resolve(), dst)
    except (OSError, NotImplementedError):
        try:
            os.link(src.resolve(), dst)
        except OSError:
            shutil.copy2(src, dst)


def compute_manifest_fingerprint(manifest_path: Path) -> str:
    return hashlib.sha256(manifest_path.read_bytes()).hexdigest()[:16]


def materialize_split_dataset(
    cleaned_dir: Path,
    manifest_path: Path,
    output_dir: Path,
    rebuild: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Materialize train/val/test folders + data.yaml from the deterministic split manifest.

    Returns (data_yaml_path, metadata_dict).
    """
    cleaned_dir = cleaned_dir.resolve()
    manifest_path = manifest_path.resolve()
    output_dir = output_dir.resolve()

    if not manifest_path.exists():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    classes = manifest["classes"]
    assignments = manifest["assignments"]

    data_yaml_path = output_dir / "data.yaml"
    marker_path = output_dir / ".manifest_fingerprint"
    fingerprint = compute_manifest_fingerprint(manifest_path)

    if (
        not rebuild
        and data_yaml_path.exists()
        and marker_path.exists()
        and marker_path.read_text(encoding="utf-8").strip() == fingerprint
    ):
        return data_yaml_path, {
            "data_yaml": str(data_yaml_path),
            "manifest_fingerprint": fingerprint,
            "strategy": manifest.get("strategy"),
            "seed": manifest.get("seed"),
            "split_stats": manifest.get("split_stats"),
            "reused_existing": True,
        }

    if output_dir.exists() and rebuild:
        shutil.rmtree(output_dir)

    for sp in ("train", "val", "test"):
        (output_dir / sp / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / sp / "labels").mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0, "test": 0}
    for row in assignments:
        new_split = row["new_split"]
        src_img = cleaned_dir / row["rel_image"]
        src_lbl = cleaned_dir / row["rel_label"]
        if not src_img.exists():
            raise FileNotFoundError(f"Missing cleaned image: {src_img}")
        if not src_lbl.exists():
            raise FileNotFoundError(f"Missing cleaned label: {src_lbl}")
        dst_img = output_dir / new_split / "images" / src_img.name
        dst_lbl = output_dir / new_split / "labels" / src_lbl.name
        _link_or_copy(src_img, dst_img)
        _link_or_copy(src_lbl, dst_lbl)
        counts[new_split] += 1

    yaml_payload = {
        "path": str(output_dir),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(classes),
        "names": classes,
    }
    data_yaml_path.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")
    marker_path.write_text(fingerprint, encoding="utf-8")

    return data_yaml_path, {
        "data_yaml": str(data_yaml_path),
        "manifest_fingerprint": fingerprint,
        "strategy": manifest.get("strategy"),
        "seed": manifest.get("seed"),
        "counts": counts,
        "split_stats": manifest.get("split_stats"),
        "reused_existing": False,
    }
