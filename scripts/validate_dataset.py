#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.validation import validate_processed_dataset
from src.utils.files import write_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Independently validate a prepared YOLO dataset")
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--config", "--project-config", dest="config", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--metadata-dir", type=Path, default=Path("data/metadata"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--near-duplicate-threshold", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.near_duplicate_threshold <= 64:
        parser.error("--near-duplicate-threshold must be between 0 and 64")

    report = validate_processed_dataset(
        processed_dir=args.processed_dir,
        project_config_path=args.config,
        source_dir=args.source_dir,
        metadata_dir=args.metadata_dir if args.source_dir is not None else None,
        near_duplicate_threshold=args.near_duplicate_threshold,
    )
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.processed_dir / "validation_report.json", report)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    split_table = "\n".join(
        f"| {split} | {details['images']} | {details['labels']} | {details['boxes']} |"
        for split, details in report["splits"].items()
    )
    errors = "\n".join(
        f"- `{issue['code']}`: {issue['message']}" for issue in report["errors"]
    ) or "- None."
    markdown = f"""# Data Validation Report

- Result: **{'PASS' if report['passed'] else 'FAIL'}**
- Processed images: {report['total_images']}
- Annotation files: {report['total_labels']}
- Valid bounding-box instances: {report['total_boxes']}
- Manifest box total: {report['manifest_boxes']}
- Exact cross-split duplicate image groups: {len(report['exact_cross_split_duplicates'])}
- Perceptual near-duplicate candidates (threshold <= {report['near_duplicate_threshold']}): {report['near_duplicate_candidate_pairs']}
- Cross-split perceptual duplicate candidates: {len(report['cross_split_near_duplicate_pairs'])}
- Dataset config valid: {report['dataset_config_valid']}
- Source integrity: {report['source_integrity']['passed'] if report['source_integrity'] is not None else 'not checked'}
- Future training readiness: `{report['training_readiness']}`

## Split totals

| Split | Images | Labels | Valid boxes |
|---|---:|---:|---:|
{split_table}

## Checks and errors

Each processed image was fully decoded, matched to a label path, parsed for finite normalized
boxes and class IDs, compared with the processing manifest, and checked for exact and perceptual
cross-split overlap. Dataset and project YAML class mappings and split paths were checked.

{errors}
"""
    (args.report_dir / "DATA_VALIDATION_REPORT.md").write_text(markdown, encoding="utf-8")
    table_dir = args.report_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    pd.DataFrame(report["errors"], columns=["code", "message"]).to_csv(
        table_dir / "processed_validation_errors.csv", index=False
    )
    pd.DataFrame(report["cross_split_near_duplicate_pairs"]).to_csv(
        table_dir / "processed_cross_split_near_duplicates.csv", index=False
    )
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "total_images": report["total_images"],
                "total_labels": report["total_labels"],
                "total_boxes": report["total_boxes"],
                "error_count": len(report["errors"]),
                "training_readiness": report["training_readiness"],
            },
            indent=2,
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
