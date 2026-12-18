"""Local/file-based MLflow tracking helper compatible with Kaggle and Windows."""
from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any

import pandas as pd


def collect_environment_info() -> dict[str, str]:
    info = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = str(torch.cuda.is_available())
        info["cuda_version"] = str(torch.version.cuda)
        if torch.cuda.is_available():
            info["gpu_count"] = str(torch.cuda.device_count())
            info["gpu_names"] = ",".join(
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            )
    except Exception:
        pass
    try:
        import ultralytics

        info["ultralytics_version"] = ultralytics.__version__
    except Exception:
        pass
    return info


def extract_results_metrics(results_csv: Path) -> dict[str, float]:
    """Extract best-epoch and final-epoch metrics from Ultralytics results.csv."""
    if not results_csv.exists():
        return {}
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    if df.empty:
        return {}

    metrics: dict[str, float] = {}
    map5095_col = "metrics/mAP50-95(B)"
    best_idx = int(df[map5095_col].idxmax()) if map5095_col in df.columns else len(df) - 1
    best_row = df.iloc[best_idx]
    last_row = df.iloc[-1]

    if "epoch" in df.columns:
        metrics["best_epoch"] = float(best_row["epoch"])
        metrics["last_epoch"] = float(last_row["epoch"])
    else:
        metrics["best_epoch"] = float(best_idx + 1)
        metrics["last_epoch"] = float(len(df))

    col_map = {
        "metrics/precision(B)": "precision",
        "metrics/recall(B)": "recall",
        "metrics/mAP50(B)": "mAP50",
        "metrics/mAP50-95(B)": "mAP50_95",
        "train/box_loss": "train_box_loss",
        "train/cls_loss": "train_cls_loss",
        "train/dfl_loss": "train_dfl_loss",
        "val/box_loss": "val_box_loss",
        "val/cls_loss": "val_cls_loss",
        "val/dfl_loss": "val_dfl_loss",
    }
    for src_col, dst_name in col_map.items():
        if src_col in df.columns:
            val_best = float(best_row[src_col])
            val_last = float(last_row[src_col])
            if pd.notna(val_best):
                metrics[f"best_{dst_name}"] = val_best
            if pd.notna(val_last):
                metrics[f"final_{dst_name}"] = val_last
    return metrics


def log_experiment_to_mlflow(
    tracking_dir: Path,
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    run_dir: Path,
    extra_artifacts: list[Path] | None = None,
) -> str | None:
    """Log params, metrics, and key artifacts to a local file-based MLflow store."""
    try:
        import mlflow
    except ImportError:
        print("[MLflow] mlflow not installed; skipping MLflow logging.")
        return None

    tracking_uri = tracking_dir.resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        # Flatten and stringify params to respect MLflow limits
        clean_params = {
            str(k): str(v)[:250]
            for k, v in params.items()
            if v is not None
        }
        mlflow.log_params(clean_params)

        for k, v in metrics.items():
            try:
                fv = float(v)
                if fv == fv:  # not NaN
                    mlflow.log_metric(k, fv)
            except (TypeError, ValueError):
                continue

        # Log key artifacts if present
        artifact_patterns = [
            "results.csv",
            "results.png",
            "confusion_matrix.png",
            "confusion_matrix_normalized.png",
            "PR_curve.png",
            "BoxPR_curve.png",
            "P_curve.png",
            "BoxP_curve.png",
            "R_curve.png",
            "BoxR_curve.png",
            "F1_curve.png",
            "BoxF1_curve.png",
            "args.yaml",
            "summary.json",
            "weights/best.pt",
        ]
        for rel in artifact_patterns:
            p = run_dir / rel
            if p.exists():
                mlflow.log_artifact(str(p), artifact_path="training")

        for p in extra_artifacts or []:
            if p.exists():
                mlflow.log_artifact(str(p), artifact_path="extra")

        return run.info.run_id
