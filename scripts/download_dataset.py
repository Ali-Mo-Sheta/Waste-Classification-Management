#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.acquisition.kaggle import (
    KAGGLE_DATASET,
    find_archive,
    kaggle_credentials_present,
    safe_extract_zip,
)
from src.utils.files import inventory_files, sha256_file, utc_now

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the Kaggle source dataset")
    parser.add_argument("--dataset", default=KAGGLE_DATASET)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--interim-dir", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    args = parser.parse_args()

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.interim_dir.mkdir(parents=True, exist_ok=True)
    args.metadata_dir.mkdir(parents=True, exist_ok=True)
    before = inventory_files(args.raw_dir)

    cli = shutil.which("kaggle")
    credentials = kaggle_credentials_present()
    return_code = None
    error = None
    archive_sha256 = None
    archive_size_bytes = None
    extracted_file_count = None
    zip_integrity = None

    if cli is None:
        status = "blocked_kaggle_cli_missing"
        error = "Kaggle CLI is not installed"
    elif not credentials:
        status = "blocked_kaggle_credentials_missing"
        error = "No Kaggle username/key, API token, or kaggle.json credential file was found"
    else:
        command = [cli, "datasets", "download", "-d", args.dataset, "-p", str(args.raw_dir)]
        try:
            completed = subprocess.run(command, check=False)
            return_code = completed.returncode
        except OSError as exc:
            error = str(exc)
            return_code = 1

        if return_code == 0:
            zip_files = find_archive(args.raw_dir)
            if not zip_files:
                status = "blocked_no_archive"
                error = "The Kaggle CLI exited successfully but no ZIP archive was found"
            else:
                archive = zip_files[0]
                archive_size_bytes = archive.stat().st_size
                archive_sha256 = sha256_file(archive)
                try:
                    with zipfile.ZipFile(archive) as handle:
                        bad_file = handle.testzip()
                    if bad_file is not None:
                        raise zipfile.BadZipFile(f"CRC check failed for {bad_file}")
                    zip_integrity = "passed"
                    extracted = safe_extract_zip(archive, args.interim_dir)
                except (OSError, zipfile.BadZipFile, ValueError) as exc:
                    status = "failed_archive_integrity"
                    error = str(exc)
                    zip_integrity = "failed"
                else:
                    status = "completed"
                    extracted_file_count = len(extracted)
                    logger.info("Extracted %d files to %s", len(extracted), args.interim_dir)
        else:
            status = "failed_download"
            error = error or f"Kaggle CLI exited with code {return_code}"

    inventory = inventory_files(args.raw_dir)
    record = {
        "source": f"https://www.kaggle.com/datasets/{args.dataset}",
        "dataset_id": args.dataset,
        "download_date": utc_now(),
        "status": status,
        "kaggle_cli_available": cli is not None,
        "kaggle_credentials_present": credentials,
        "kaggle_return_code": return_code,
        "error": error,
        "raw_file_count": len(inventory),
        "raw_size_bytes": sum(item["size_bytes"] for item in inventory),
        "archive": {
            "exists": archive_size_bytes is not None,
            "size_bytes": archive_size_bytes,
            "sha256": archive_sha256,
            "zip_integrity": zip_integrity,
        },
        "extracted_file_count": extracted_file_count,
        "inventory": inventory,
        "existing_raw_files_preserved": len(before),
        "disk_free_bytes": shutil.disk_usage(args.raw_dir).free,
    }
    (args.metadata_dir / "dataset_acquisition.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("Acquisition status: %s", status)
    return 0 if status == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
