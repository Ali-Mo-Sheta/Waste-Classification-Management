"""Generate the clean Kaggle GPU training notebook and kernel metadata for
alisheta/waste-classification-yolov8n-training.
"""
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
        """# Waste Classification & Management — YOLOv8n From Scratch Training (Kaggle GPU)

- **Architecture:** `yolov8n.yaml` ONLY
- **Initialization:** `pretrained=False` (fresh random initialization per independent experiment)
- **Dataset:** `data/cleaned` + deterministic `StratifiedGroupKFold` 70/15/15 manifest (`data/metadata/stratified_split_manifest.json`)
- **Tracking:** Local file-based MLflow (`mlruns/`) archived into `/kaggle/working/experiment_artifacts.zip`
- **Budget:** 1 short smoke test + 3 controlled experiments (`exp01_baseline`, `exp02_res640_adamw_cos`, `exp03_res640_sgd_aug`)"""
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
        """import os, subprocess
from pathlib import Path

repo_dir = Path("/kaggle/working/Waste-Classification-Management")
repo_url = "https://github.com/Ali-Mo-Sheta/Waste-Classification-Management.git"

if not repo_dir.exists():
    subprocess.run(["git", "clone", "--depth", "1", repo_url, str(repo_dir)], check=True)
else:
    subprocess.run(["git", "-C", str(repo_dir), "pull", "origin", "main"], check=True)

os.chdir(repo_dir)
print("CWD:", os.getcwd())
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
print("Split manifest strategy:", manifest["strategy"], "| seed:", manifest["seed"], "| leaked_groups:", manifest["leaked_groups"])
for sp, st in manifest["split_stats"].items():
    print(f"  {sp}: {st['images']} imgs | {st['boxes']} boxes | per-class imgs={st['images_per_class']}")"""
    ),
    md_cell("## Step 1: Technical Smoke Test (Verifies Scratch Init, GPU Speed, Loss Finiteness, MLflow, Checkpoints)"),
    code_cell(
        """!python scripts/train_experiment.py --exp smoke --device 0 --workers 4"""
    ),
    md_cell("## Step 2: Experiment 1 — Baseline (YOLOv8n Scratch, 416x416, SGD, 80 epochs)"),
    code_cell(
        """!python scripts/train_experiment.py --exp exp01_baseline --device 0 --workers 4"""
    ),
    md_cell("## Step 3: Experiment 2 — Higher Resolution + AdamW + Cosine LR + MixUp (YOLOv8n Scratch, 640x640, 80 epochs)"),
    code_cell(
        """!python scripts/train_experiment.py --exp exp02_res640_adamw_cos --device 0 --workers 4"""
    ),
    md_cell("## Step 4: Experiment 3 — 640x640 + SGD + Cosine LR + Stronger Augmentation (YOLOv8n Scratch, 80 epochs)"),
    code_cell(
        """!python scripts/train_experiment.py --exp exp03_res640_sgd_aug --device 0 --workers 4"""
    ),
    md_cell("## Step 5: Validation Comparison Table (NO Test Set Used) & Archive Artifacts"),
    code_cell(
        """import json, shutil, zipfile
from pathlib import Path
import pandas as pd

rows = []
for p in sorted(Path("runs/detect").glob("*/summary.json")):
    s = json.loads(p.read_text(encoding="utf-8"))
    m = s.get("metrics", {})
    rows.append({
        "experiment": s["experiment"],
        "init_fp": s["model_info"].get("initial_weight_fingerprint", ""),
        "imgsz": s["hyperparameters"].get("imgsz"),
        "optimizer": s["hyperparameters"].get("optimizer"),
        "lr0": s["hyperparameters"].get("lr0"),
        "batch": s["hyperparameters"].get("batch"),
        "epochs_cfg": s["hyperparameters"].get("epochs"),
        "best_epoch": m.get("best_epoch"),
        "val_P": round(m.get("val_best_precision", 0), 4),
        "val_R": round(m.get("val_best_recall", 0), 4),
        "val_mAP50": round(m.get("val_best_mAP50", 0), 4),
        "val_mAP50_95": round(m.get("val_best_mAP50_95", 0), 4),
        "duration_min": m.get("training_duration_min"),
    })

df = pd.DataFrame(rows)
print(df.to_string(index=False))
Path("/kaggle/working/experiment_comparison.csv").write_text(df.to_csv(index=False), encoding="utf-8")

# Archive key artifacts into one zip for reliable retrieval
zip_path = Path("/kaggle/working/experiment_artifacts.zip")
keep_files = {"summary.json", "results.csv", "results.png", "args.yaml",
              "confusion_matrix.png", "confusion_matrix_normalized.png",
              "BoxPR_curve.png", "PR_curve.png", "BoxF1_curve.png", "F1_curve.png",
              "BoxP_curve.png", "BoxR_curve.png", "best.pt", "last.pt"}
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in Path("runs/detect").rglob("*"):
        if p.is_file() and (p.name in keep_files or p.parent.name == "val_best"):
            zf.write(p, p.as_posix())
    if Path("mlruns").exists():
        for p in Path("mlruns").rglob("*"):
            if p.is_file() and p.stat().st_size < 15 * 1024 * 1024:
                zf.write(p, p.as_posix())
    if Path("/kaggle/working/experiment_comparison.csv").exists():
        zf.write("/kaggle/working/experiment_comparison.csv", "experiment_comparison.csv")

print(f"Archived {zip_path} ({zip_path.stat().st_size / (1024*1024):.1f} MB)")"""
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
