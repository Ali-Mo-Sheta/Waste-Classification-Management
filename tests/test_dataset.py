import json
import sys
from pathlib import Path

from PIL import Image
import pytest

from scripts.analyze_dataset import main as analyze_dataset_main
from src.data.dataset import find_images


def test_find_images_is_recursive_and_extension_agnostic(tmp_path: Path) -> None:
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "one.JPG").touch()
    (tmp_path / "nested" / "two.png").touch()
    (tmp_path / "nested" / "ignored.txt").touch()
    assert [path.name for path in find_images(tmp_path)] == ["one.JPG", "two.png"]


def test_find_images_missing_directory(tmp_path: Path) -> None:
    assert find_images(tmp_path / "missing") == []


def test_analyze_dataset_accepts_a_relative_source_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source" / "nested"
    source.mkdir(parents=True)
    Image.new("RGB", (10, 8), "white").save(source / "sample.jpg")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["analyze_dataset.py", "--raw-dir", "source", "--report-dir", "reports"],
    )

    assert analyze_dataset_main() == 0

    summary = json.loads(
        (tmp_path / "reports/tables/dataset_summary.json").read_text(encoding="utf-8")
    )
    assert summary["image_count"] == 1
