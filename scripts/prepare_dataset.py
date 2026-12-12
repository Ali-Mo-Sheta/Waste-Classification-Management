#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import find_images
from src.data.preparation import prepare_dataset


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Clean source annotations and create deterministic, leakage-aware YOLO splits"
    )
    parser.add_argument("--source-dir", "--raw-dir", dest="source_dir", type=Path, required=True)
    parser.add_argument("--cleaned-dir", type=Path, default=Path("data/cleaned"))
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument(
        "--decisions",
        type=Path,
        default=Path("configs/dataset_quality_decisions.yaml"),
    )
    parser.add_argument("--metadata-dir", type=Path, default=Path("data/metadata"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument(
        "--replace-existing-generated-files",
        action="store_true",
        help="Remove stale image/label files from existing generated output directories",
    )
    args = parser.parse_args()

    if not find_images(args.source_dir):
        report = {
            "status": "blocked",
            "source_image_count": 0,
            "processed_image_count": 0,
            "actions": ["No output was generated because the source directory contains no images."],
        }
        args.processed_dir.mkdir(parents=True, exist_ok=True)
        (args.processed_dir / "preprocessing_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2))
        return 2

    report = prepare_dataset(
        source_root=args.source_dir,
        cleaned_dir=args.cleaned_dir,
        processed_dir=args.processed_dir,
        decisions_path=args.decisions,
        metadata_dir=args.metadata_dir,
        report_dir=args.report_dir,
        replace_existing_generated_files=args.replace_existing_generated_files,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "source_image_count": report["source_image_count"],
                "cleaned_image_count": report["cleaned_image_count"],
                "processed_image_count": report["processed_image_count"],
                "processed_box_count": report["processed_box_count"],
                "splits": {
                    split: details["images"]
                    for split, details in report["split_statistics"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
