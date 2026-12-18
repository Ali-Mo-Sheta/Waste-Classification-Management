"""Train the single YOLOv8n Baseline model entirely from scratch with MLflow tracking.

Mandatory rules enforced:
- Uses yolov8n.yaml ONLY
- pretrained=False (fresh random initialization)
- Evaluates best checkpoint on the validation split ONLY (never the test split)
- Preserves best.pt, last.pt, logs, plots, summary.json, and MLflow records
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.training.dataset_builder import materialize_split_dataset
from src.training.model import build_yolov8n_from_scratch
from src.training.tracking import (
    collect_environment_info,
    extract_results_metrics,
    log_baseline_to_mlflow,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train single YOLOv8n Baseline from scratch.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "baseline.yaml")
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs" / "detect")
    parser.add_argument("--mlflow-dir", type=Path, default=REPO_ROOT / "mlruns")
    parser.add_argument("--rebuild-dataset", action="store_true")
    parser.add_argument("--resume", type=Path, default=None, help="Resume an interrupted Baseline last.pt ONLY")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    exp_cfg = cfg["experiment"]
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    train_cfg = dict(cfg["training"])

    run_name = str(exp_cfg["name"])
    mlflow_exp = str(exp_cfg["mlflow_experiment"])
    classes = list(data_cfg["classes"])

    # 1. Materialize deterministic StratifiedGroupKFold dataset view (does NOT modify data/cleaned)
    cleaned_dir = REPO_ROOT / data_cfg["cleaned_dir"]
    manifest_path = REPO_ROOT / data_cfg["split_manifest"]
    dataset_dir = REPO_ROOT / data_cfg["dataset_dir"]
    print(f"[Dataset] Preparing split view from {manifest_path} -> {dataset_dir}")
    data_yaml, data_meta = materialize_split_dataset(
        cleaned_dir=cleaned_dir,
        manifest_path=manifest_path,
        output_dir=dataset_dir,
        rebuild=args.rebuild_dataset,
    )
    print(
        f"[Dataset] Ready: {data_yaml} "
        f"(fingerprint={data_meta['manifest_fingerprint']}, reused={data_meta['reused_existing']})"
    )

    # 2. Initialize YOLOv8n strictly from scratch
    if args.resume is not None:
        if not args.resume.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        from ultralytics import YOLO

        print(f"[Model] Resuming interrupted baseline run from {args.resume}")
        model = YOLO(str(args.resume))
        model_info = {
            "model_cfg": "yolov8n.yaml",
            "pretrained": False,
            "initialization_method": f"resumed_from:{args.resume}",
        }
    else:
        model, model_info = build_yolov8n_from_scratch(
            model_cfg=str(model_cfg["model_cfg"]),
            pretrained=bool(model_cfg["pretrained"]),
        )
        print(
            f"[Model] Fresh random init verified | cfg={model_info['model_cfg']} | "
            f"pretrained={model_info['pretrained']} | params={model_info['total_parameters']:,} | "
            f"init_fingerprint={model_info['initial_weight_fingerprint']}"
        )

    # 3. Train YOLOv8n Baseline
    run_dir = args.runs_dir.resolve() / run_name
    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "project": str(args.runs_dir.resolve()),
        "name": run_name,
        "exist_ok": True,
        "pretrained": False,  # Non-negotiable
        "plots": True,
        "save": True,
        "val": True,
        "verbose": True,
        **train_cfg,
    }
    if args.resume is not None:
        train_kwargs["resume"] = True

    env_info = collect_environment_info()
    print(f"[Env] {json.dumps(env_info)}")
    print(f"[Train] Starting '{run_name}' with config:\n{json.dumps(train_kwargs, indent=2)}")

    t0 = time.time()
    model.train(**train_kwargs)
    duration_sec = time.time() - t0
    print(f"[Train] Completed '{run_name}' in {duration_sec:.1f}s ({duration_sec / 60.0:.2f} min)")

    results_csv = run_dir / "results.csv"
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"

    metrics, results_df = extract_results_metrics(results_csv)
    metrics["training_duration_sec"] = round(duration_sec, 2)
    metrics["training_duration_min"] = round(duration_sec / 60.0, 2)

    # 4. Evaluate best checkpoint on VAL split ONLY (never test!)
    per_class_val: dict[str, dict[str, float]] = {}
    if best_pt.exists():
        from ultralytics import YOLO

        print(f"[Val] Evaluating best checkpoint on VAL split: {best_pt}")
        best_model = YOLO(str(best_pt))
        val_res = best_model.val(
            data=str(data_yaml),
            split="val",
            imgsz=int(train_cfg["imgsz"]),
            batch=int(train_cfg["batch"]),
            device=train_cfg["device"],
            plots=True,
            project=str(run_dir),
            name="val_best",
            exist_ok=True,
        )
        metrics["val_best_precision"] = float(val_res.box.mp)
        metrics["val_best_recall"] = float(val_res.box.mr)
        metrics["val_best_mAP50"] = float(val_res.box.map50)
        metrics["val_best_mAP50_95"] = float(val_res.box.map)

        for i, cname in enumerate(classes):
            try:
                p, r, ap50, ap = val_res.box.class_result(i)
                per_class_val[cname] = {
                    "precision": float(p),
                    "recall": float(r),
                    "mAP50": float(ap50),
                    "mAP50_95": float(ap),
                }
                metrics[f"val_{cname}_mAP50"] = float(ap50)
                metrics[f"val_{cname}_mAP50_95"] = float(ap)
            except Exception:
                continue

    summary: dict[str, Any] = {
        "experiment": run_name,
        "description": exp_cfg.get("description", ""),
        "model_info": model_info,
        "dataset_meta": {
            "manifest_fingerprint": data_meta["manifest_fingerprint"],
            "strategy": data_meta["strategy"],
            "seed": data_meta["seed"],
        },
        "environment": env_info,
        "hyperparameters": train_cfg,
        "metrics": metrics,
        "per_class_val_metrics": per_class_val,
        "best_weights": str(best_pt) if best_pt.exists() else None,
        "last_weights": str(last_pt) if last_pt.exists() else None,
        "run_dir": str(run_dir),
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 5. Log to local file-based MLflow store
    mlflow_params = {
        **model_info,
        **train_cfg,
        "dataset_manifest_fingerprint": data_meta["manifest_fingerprint"],
        "split_strategy": data_meta["strategy"],
        **env_info,
    }
    mlflow_info = log_baseline_to_mlflow(
        tracking_dir=args.mlflow_dir,
        experiment_name=mlflow_exp,
        run_name=run_name,
        params=mlflow_params,
        metrics=metrics,
        results_df=results_df,
        run_dir=run_dir,
        config_path=args.config,
    )
    summary["mlflow"] = mlflow_info
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== BASELINE TRAINING SUMMARY ===")
    print(f"Run Name      : {run_name}")
    print(f"Scratch Init  : {model_info.get('model_cfg')} | pretrained={model_info.get('pretrained')} | fp={model_info.get('initial_weight_fingerprint')}")
    print(f"Epochs Done   : {int(metrics.get('epochs_completed', 0))} (best epoch: {int(metrics.get('best_epoch', 0))})")
    print(f"Duration      : {metrics.get('training_duration_min', 0):.2f} min")
    print(
        f"Val Best      : P={metrics.get('val_best_precision', 0):.4f} | "
        f"R={metrics.get('val_best_recall', 0):.4f} | "
        f"mAP50={metrics.get('val_best_mAP50', 0):.4f} | "
        f"mAP50-95={metrics.get('val_best_mAP50_95', 0):.4f}"
    )
    print(f"best.pt       : {summary['best_weights']}")
    print(f"last.pt       : {summary['last_weights']}")
    print(f"MLflow Run ID : {mlflow_info['run_id']}")
    print(f"MLflow URI    : {mlflow_info['tracking_uri']}")
    print(f"MLflow Files  : {len(mlflow_info['logged_artifacts'])} artifacts logged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
