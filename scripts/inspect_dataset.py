#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.files import inventory_files, utc_now, write_json

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect source dataset structure")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    args = parser.parse_args()

    inventory = inventory_files(args.raw_dir)
    image_paths = sorted(
        path for path in args.raw_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    label_paths = sorted(
        path for path in args.raw_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".txt", ".json", ".xml", ".csv"}
    )
    image_report = []
    corrupt = []
    for path in image_paths:
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image_report.append({
                    "path": str(path.relative_to(args.raw_dir)),
                    "format": image.format,
                    "width": image.width,
                    "height": image.height,
                    "mode": image.mode,
                })
        except Exception as exc:
            corrupt.append({"path": str(path.relative_to(args.raw_dir)), "error": str(exc)})

    report = {
        "inspection_date": utc_now(),
        "raw_directory": str(args.raw_dir.resolve()),
        "file_count": len(inventory),
        "size_bytes": sum(item["size_bytes"] for item in inventory),
        "image_count": len(image_paths),
        "label_or_metadata_file_count": len(label_paths),
        "corrupt_image_count": len(corrupt),
        "corrupt_images": corrupt,
        "images": image_report,
        "directories": sorted(str(path.relative_to(args.raw_dir)) for path in args.raw_dir.rglob("*") if path.is_dir()),
    }
    write_json(args.metadata_dir / "dataset_inspection.json", report)
    logger.info("Inspected %d files and %d images", len(inventory), len(image_paths))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
