from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path
from typing import Iterable


KAGGLE_DATASET = "viswaprakash1990/garbage-detection"


def kaggle_credentials_present() -> bool:
    if os.getenv("KAGGLE_API_TOKEN") or (
        os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")
    ):
        return True
    for path in (
        Path.home() / ".kaggle" / "kaggle.json",
        Path.home() / ".config" / "kaggle" / "kaggle.json",
    ):
        if path.is_file():
            return True
    if os.getenv("KAGGLE_CONFIG_DIR"):
        config_dir = Path(os.environ["KAGGLE_CONFIG_DIR"]).expanduser()
        if (config_dir / "kaggle.json").is_file():
            return True
    return False


def find_archive(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(path for path in root.iterdir() if path.is_file() and path.suffix.lower() == ".zip")


def safe_extract_zip(archive: Path, destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    destination_resolved = destination.resolve()
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            target = (destination / member.filename).resolve()
            if destination_resolved not in target.parents and target != destination_resolved:
                raise ValueError(f"Unsafe ZIP path: {member.filename}")
        bad_file = handle.testzip()
        if bad_file is not None:
            raise zipfile.BadZipFile(f"CRC check failed for {bad_file}")
        handle.extractall(destination)
    for path in destination.rglob("*"):
        if path.is_file():
            extracted.append(path)
    return extracted
