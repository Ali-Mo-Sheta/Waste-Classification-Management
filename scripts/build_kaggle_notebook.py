"""Generate the clean, minimal Kaggle GPU notebook for the single YOLOv8n Baseline run."""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "kaggle_build"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [ln + "\n" for ln in source.strip().splitlines()],
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in source.strip().splitlines()],
    }


cells = [
    md_cell(
        """# Waste Classification & Management — YOLOv8n Baseline (From Scratch)

- **Single Experiment Only:** `yolov8n_baseline_scratch`
- **Architecture:** `yolov8n.yaml` ONLY
- **Initialization:** `pretrained=False` (fresh random initialization; no transfer learning / fine-tuning)
- **Dataset:** `data/cleaned` + leakage-free `StratifiedGroupKFold` 70/15/15 manifest (`data/metadata/stratified_split_manifest.json`)
- **Tracking:** Local file-based MLflow (`mlruns/`) archived into `/kaggle/working/baseline_artifacts.zip`"""
    ),
    code_cell(
        """import sys, torch, subprocess
print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}:", torch.cuda.get_device_name(i))
print(subprocess.check_output(["nvidia-smi"], text=True))"""
    ),
    code_cell(
        """import os, shutil, subprocess, tarfile, time, urllib.request
from pathlib import Path

repo_dir = Path("/kaggle/working/Waste-Classification-Management")
repo_url = "https://github.com/Ali-Mo-Sheta/Waste-Classification-Management.git"
tar_url = "https://codeload.github.com/Ali-Mo-Sheta/Waste-Classification-Management/tar.gz/refs/heads/main"

def fetch_repo():
    if repo_dir.exists():
        print("Existing repo found; pulling latest main...")
        subprocess.run(["git", "-C", str(repo_dir), "pull", "origin", "main"], check=True)
        return
    # Attempt 1-3: git clone with retry
    for attempt in range(1, 4):
        try:
            print(f"[git clone] attempt {attempt}/3 ...")
            subprocess.run(
                ["git", "-c", "http.version=HTTP/1.1", "clone", "--depth", "1", repo_url, str(repo_dir)],
                check=True,
                timeout=180,
            )
            return
        except Exception as e:
            print(f"[git clone] attempt {attempt} failed: {e}")
            if repo_dir.exists():
                shutil.rmtree(repo_dir, ignore_errors=True)
            time.sleep(5 * attempt)
    # Fallback: download GitHub tarball directly over HTTPS
    tar_path = Path("/kaggle/working/repo_main.tar.gz")
    print("[fallback] Downloading tarball from", tar_url)
    urllib.request.urlretrieve(tar_url, str(tar_path))
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall("/kaggle/working")
    extracted = Path("/kaggle/working/Waste-Classification-Management-main")
    assert extracted.exists(), "Tarball extracted folder not found!"
    extracted.rename(repo_dir)
    tar_path.unlink(missing_ok=True)

# Quick connectivity diagnostic before fetch
for host in ["https://github.com", "https://pypi.org/simple/"]:
    try:
        req = urllib.request.Request(host, method="HEAD")
        with urllib.request.urlopen(req, timeout=15) as r:
            print(f"[net] {host} -> HTTP {r.status}")
    except Exception as e:
        print(f"[net] {host} -> FAILED: {e}")

fetch_repo()
os.chdir(repo_dir)
print("CWD:", os.getcwd())
if (repo_dir / ".git").exists():
    print("HEAD:", subprocess.check_output(["git", "log", "-n", "1", "--oneline"], text=True).strip())"""
    ),
    code_cell(
        """import subprocess, sys
# Install ultralytics and mlflow WITHOUT replacing Kaggle's preinstalled CUDA PyTorch build
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "ultralytics>=8.3,<9",
    "mlflow>=2.17,<4",
], check=True)

import ultralytics, mlflow, torch
print("PyTorch (kept):", torch.__version__)
print("Ultralytics:", ultralytics.__version__)
print("MLflow:", mlflow.__version__)"""
    ),
    code_cell(
        """import json
from pathlib import Path

cleaned = Path("data/cleaned")
manifest_path = Path("data/metadata/stratified_split_manifest.json")
assert cleaned.exists(), "data/cleaned not found!"
assert manifest_path.exists(), "data/metadata/stratified_split_manifest.json not found!"

for sp in ["train", "valid", "test"]:
    imgs = len(list((cleaned / sp / "images").glob("*")))
    lbls = len(list((cleaned / sp / "labels").glob("*.txt")))
    print(f"data/cleaned/{sp}: {imgs} images | {lbls} labels")

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
print("Split manifest:", manifest["strategy"], "| seed:", manifest["seed"], "| leaked_groups:", manifest["leaked_groups"])"""
    ),
    md_cell("## Run Single Experiment: YOLOv8n Baseline From Scratch + MLflow"),
    code_cell(
        """!python scripts/train_baseline.py --config configs/baseline.yaml"""
    ),
    md_cell("## Verify Checkpoints, MLflow Logging & Archive Artifacts"),
    code_cell(
        """import json, zipfile
from pathlib import Path
import mlflow

run_dir = Path("runs/detect/yolov8n_baseline_scratch")
summary_path = run_dir / "summary.json"
assert summary_path.exists(), f"Missing {summary_path}"
summary = json.loads(summary_path.read_text(encoding="utf-8"))

print("=== VERIFIED SUMMARY ===")
print(json.dumps({
    "experiment": summary["experiment"],
    "model_info": summary["model_info"],
    "metrics": summary["metrics"],
    "per_class_val_metrics": summary["per_class_val_metrics"],
    "best_weights": summary["best_weights"],
    "last_weights": summary["last_weights"],
    "mlflow": summary.get("mlflow"),
}, indent=2))

# Double-check MLflow run can be read back directly from SQLite backend
db_path = (Path("mlruns").resolve() / "mlflow.db").as_posix()
mlflow_uri = f"sqlite:///{db_path}"
mlflow.set_tracking_uri(mlflow_uri)
exp = mlflow.get_experiment_by_name("waste-classification-yolov8n-baseline")
assert exp is not None, "MLflow experiment not found!"
runs_df = mlflow.search_runs(experiment_ids=[exp.experiment_id])
print(f"\\nMLflow runs found: {len(runs_df)}")
print(runs_df[["run_id", "status", "params.model_cfg", "params.pretrained", "metrics.val_best_mAP50", "metrics.val_best_mAP50_95"]].to_string(index=False))

# Archive checkpoints, metrics, plots, summary, and mlruns/ for download
zip_path = Path("/kaggle/working/baseline_artifacts.zip")
keep_files = {
    "summary.json", "results.csv", "results.png", "args.yaml",
    "confusion_matrix.png", "confusion_matrix_normalized.png",
    "BoxPR_curve.png", "PR_curve.png", "BoxF1_curve.png", "F1_curve.png",
    "BoxP_curve.png", "BoxR_curve.png", "best.pt", "last.pt",
}
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in run_dir.rglob("*"):
        if p.is_file() and (p.name in keep_files or p.parent.name == "val_best"):
            zf.write(p, p.as_posix())
    for p in Path("mlruns").rglob("*"):
        if p.is_file() and p.stat().st_size < 25 * 1024 * 1024:
            zf.write(p, p.as_posix())
    zf.write("configs/baseline.yaml", "configs/baseline.yaml")

print(f"\\nArchived {zip_path} ({zip_path.stat().st_size / (1024 * 1024):.1f} MB)")"""
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.13",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

nb_path = OUT_DIR / "waste-classification-yolov8n-training.ipynb"
nb_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")

metadata = {
    "id": "alisheta/waste-classification-yolov8n-training",
    "title": "Waste-Classification-YOLOv8n-Training",
    "code_file": "waste-classification-yolov8n-training.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": [],
    "kernel_sources": [],
    "competition_sources": [],
    "model_sources": [],
    "machine_shape": "NvidiaTeslaT4",
}
meta_path = OUT_DIR / "kernel-metadata.json"
meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(f"Wrote {nb_path} and {meta_path}")
