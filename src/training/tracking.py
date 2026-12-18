"""Minimal local file-based MLflow tracking helper (compatible with Kaggle & Windows)."""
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


def extract_results_metrics(results_csv: Path) -> tuple[dict[str, float], pd.DataFrame | None]:
    """Return (summary_metrics, dataframe) from Ultralytics results.csv."""
    if not results_csv.exists():
        return {}, None
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    if df.empty:
        return {}, None

    metrics: dict[str, float] = {}
    map5095_col = "metrics/mAP50-95(B)"
    best_idx = int(df[map5095_col].idxmax()) if map5095_col in df.columns else len(df) - 1
    best_row = df.iloc[best_idx]
    last_row = df.iloc[-1]

    metrics["epochs_completed"] = float(len(df))
    metrics["best_epoch"] = float(best_row["epoch"]) if "epoch" in df.columns else float(best_idx + 1)
    metrics["last_epoch"] = float(last_row["epoch"]) if "epoch" in df.columns else float(len(df))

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
            vb, vl = float(best_row[src_col]), float(last_row[src_col])
            if pd.notna(vb):
                metrics[f"best_{dst_name}"] = vb
            if pd.notna(vl):
                metrics[f"final_{dst_name}"] = vl
    return metrics, df


def get_mlflow_tracking_uri(tracking_dir: Path) -> tuple[str, str]:
    """Return (tracking_uri, artifact_root_uri) using SQLite (compatible with MLflow 2.x and 3.x+)."""
    tracking_dir = tracking_dir.resolve()
    tracking_dir.mkdir(parents=True, exist_ok=True)
    db_path = (tracking_dir / "mlflow.db").as_posix()
    artifact_dir = tracking_dir / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_path}", artifact_dir.as_uri()


def log_baseline_to_mlflow(
    tracking_dir: Path,
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    results_df: pd.DataFrame | None,
    run_dir: Path,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Log params, per-epoch curves, summary metrics, and artifacts to local SQLite MLflow."""
    import mlflow

    tracking_uri, artifact_root_uri = get_mlflow_tracking_uri(tracking_dir)
    mlflow.set_tracking_uri(tracking_uri)
    existing = mlflow.get_experiment_by_name(experiment_name)
    if existing is None:
        mlflow.create_experiment(experiment_name, artifact_location=artifact_root_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        clean_params = {str(k): str(v)[:250] for k, v in params.items() if v is not None}
        mlflow.log_params(clean_params)

        # Log per-epoch learning curves if available
        if results_df is not None:
            curve_cols = {
                "train/box_loss": "train_box_loss",
                "train/cls_loss": "train_cls_loss",
                "train/dfl_loss": "train_dfl_loss",
                "val/box_loss": "val_box_loss",
                "val/cls_loss": "val_cls_loss",
                "val/dfl_loss": "val_dfl_loss",
                "metrics/precision(B)": "epoch_precision",
                "metrics/recall(B)": "epoch_recall",
                "metrics/mAP50(B)": "epoch_mAP50",
                "metrics/mAP50-95(B)": "epoch_mAP50_95",
            }
            for step_idx, row in results_df.iterrows():
                step = int(row["epoch"]) if "epoch" in results_df.columns and pd.notna(row["epoch"]) else step_idx + 1
                for src_col, dst_name in curve_cols.items():
                    if src_col in results_df.columns and pd.notna(row[src_col]):
                        mlflow.log_metric(dst_name, float(row[src_col]), step=step)

        for k, v in metrics.items():
            try:
                fv = float(v)
                if fv == fv:  # finite / not NaN
                    mlflow.log_metric(k, fv)
            except (TypeError, ValueError):
                continue

        artifact_rels = [
            "results.csv",
            "results.png",
            "confusion_matrix.png",
            "confusion_matrix_normalized.png",
            "BoxPR_curve.png",
            "PR_curve.png",
            "BoxP_curve.png",
            "BoxR_curve.png",
            "BoxF1_curve.png",
            "F1_curve.png",
            "args.yaml",
            "summary.json",
            "weights/best.pt",
            "weights/last.pt",
        ]
        logged_artifacts: list[str] = []
        for rel in artifact_rels:
            p = run_dir / rel
            if p.exists():
                mlflow.log_artifact(str(p), artifact_path="training")
                logged_artifacts.append(rel)

        if config_path is not None and config_path.exists():
            mlflow.log_artifact(str(config_path), artifact_path="config")
            logged_artifacts.append(str(config_path.name))

        return {
            "tracking_uri": tracking_uri,
            "experiment_name": experiment_name,
            "run_id": run.info.run_id,
            "run_name": run_name,
            "logged_artifacts": logged_artifacts,
            "param_count": len(clean_params),
            "metric_count": len(metrics),
        }
