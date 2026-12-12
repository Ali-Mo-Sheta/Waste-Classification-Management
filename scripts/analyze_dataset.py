#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import find_images


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate measured dataset EDA tables")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()

    source_root = args.raw_dir.resolve()
    rows = []
    for path in find_images(source_root):
        with Image.open(path) as image:
            rows.append({
                "path": str(path.relative_to(source_root)),
                "format": image.format,
                "width": image.width,
                "height": image.height,
                "aspect_ratio": image.width / image.height,
                "mode": image.mode,
            })

    table_dir = args.report_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(table_dir / "image_characteristics.csv", index=False)
    summary = {
        "image_count": len(rows),
        "format_distribution": frame["format"].value_counts().to_dict() if not frame.empty else {},
        "mode_distribution": frame["mode"].value_counts().to_dict() if not frame.empty else {},
    }
    (table_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
