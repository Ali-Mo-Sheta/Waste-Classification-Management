#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.files import utc_now


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a transparent cleaning decision log")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    args = parser.parse_args()

    log = {
        "cleaning_date": utc_now(),
        "raw_directory": str(args.raw_dir.resolve()),
        "operations": [],
        "excluded_samples": [],
        "repaired_samples": [],
        "manual_review_samples": [],
        "status": "not_run_without_source",
    }
    args.metadata_dir.mkdir(parents=True, exist_ok=True)
    (args.metadata_dir / "cleaning_log.json").write_text(
        json.dumps(log, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(log, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
