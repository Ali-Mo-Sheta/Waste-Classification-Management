#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate current markdown reports")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()

    args.report_dir.mkdir(parents=True, exist_ok=True)
    status = "acquisition_blocked" if not any(args.raw_dir.rglob("*")) else "source_available"
    reports = {
        "data_quality_report.md": "# Data Quality Report\n\nNo source dataset is currently available. No data quality conclusions can be made.\n",
        "eda_report.md": "# EDA Report\n\nNo source dataset is currently available. No statistics or figures are fabricated.\n",
        "preprocessing_report.md": "# Preprocessing Report\n\nThe preprocessing pipeline is executable but remains blocked until raw source files are available.\n",
        "split_integrity_report.md": "# Split Integrity Report\n\nNo source splits or processed samples are currently available.\n",
        "acquisition_report.md": f"# Dataset Acquisition Report\n\nStatus: `{status}`\n\nSource: `viswaprakash1990/garbage-detection`\n\nNo real Kaggle download is recorded; acquisition remains blocked until secure Kaggle credentials are configured.\n",
    }
    for name, content in reports.items():
        (args.report_dir / name).write_text(content, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
