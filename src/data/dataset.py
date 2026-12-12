from __future__ import annotations

from pathlib import Path
from typing import Iterable


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def find_images(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        path.resolve()
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def infer_label_root(image_root: Path) -> Path | None:
    candidates = [
        image_root.parent / "labels",
        image_root / "labels",
        image_root.parent / "labels" / image_root.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None
