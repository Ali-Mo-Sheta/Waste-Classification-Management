import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_script(name: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def test_inspection_script_empty_dataset(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    metadata = tmp_path / "metadata"
    raw.mkdir()
    result = run_script(
        "inspect_dataset.py",
        "--raw-dir", str(raw),
        "--metadata-dir", str(metadata),
    )
    assert result.returncode == 0
    report = json.loads((metadata / "dataset_inspection.json").read_text())
    assert report["file_count"] == 0
    assert report["image_count"] == 0


def test_prepare_script_never_generates_source_from_empty_data(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    raw.mkdir()
    result = run_script(
        "prepare_dataset.py",
        "--raw-dir", str(raw),
        "--processed-dir", str(processed),
    )
    assert result.returncode == 2
    report = json.loads((processed / "preprocessing_report.json").read_text())
    assert report["status"] == "blocked"
    assert report["processed_image_count"] == 0


def test_validate_script_rejects_empty_processed_dataset(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    processed.mkdir()
    config = tmp_path / "project.yaml"
    config.write_text("classes: []\nseed: 42\n", encoding="utf-8")
    result = run_script(
        "validate_dataset.py",
        "--processed-dir", str(processed),
        "--config", str(config),
        "--report-dir", str(tmp_path / "reports"),
    )
    assert result.returncode == 1
    report = json.loads((processed / "validation_report.json").read_text())
    assert report["passed"] is False
    assert report["total_images"] == 0
