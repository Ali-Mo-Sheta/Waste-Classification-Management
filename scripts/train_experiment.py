"""Run a single YOLOv8n-from-scratch training experiment with MLflow tracking.

Usage:
    python scripts/train_experiment.py --exp smoke
    python scripts/train_experiment.py --exp exp01_baseline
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
    log_experiment_to_mlflow,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8n from scratch on Waste Classification dataset.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "experiments.yaml")
    parser.add_argument("--exp", type=str, required=True, help="Experiment key in configs/experiments.yaml")
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "data" / "stratified_yolo")
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs" / "detect")
    parser.add_argument("--mlflow-dir", type=Path, default=REPO_ROOT / "mlruns")
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for epochs")
    parser.add_argument("--batch", type=int, default=None, help="Optional override for batch size")
    parser.add_argument("--imgsz", type=int, default=None, help="Optional override for imgsz")
    parser.add_argument("--device", type=str, default=None, help="Optional override for device (e.g. '0' or '0,1')")
    parser.add_argument("--workers", type=int, default=None, help="Optional override for dataloader workers")
    parser.add_argument("--fraction", type=float, default=None, help="Optional override for dataset fraction")
    parser.add_argument("--rebuild-dataset", action="store_true")
    parser.add_argument("--resume", type=Path, default=None, help="Resume an interrupted run's last.pt ONLY")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    project_cfg = cfg["project"]
    experiments = cfg["experiments"]
    if args.exp not in experiments:
        raise KeyError(f"Unknown experiment '{args.exp}'. Available: {list(experiments.keys())}")

    exp_cfg: dict[str, Any] = dict(experiments[args.exp])
    if args.epochs is not None:
        exp_cfg["epochs"] = args.epochs
    if args.batch is not None:
        exp_cfg["batch"] = args.batch
    if args.imgsz is not None:
        exp_cfg["imgsz"] = args.imgsz
    if args.device is not None:
        exp_cfg["device"] = args.device
    if args.workers is not None:
        exp_cfg["workers"] = args.workers
    if args.fraction is not None:
        exp_cfg["fraction"] = args.fraction

    # Step 1: Materialize deterministic StratifiedGroupKFold dataset view (does NOT modify data/cleaned)
    cleaned_dir = REPO_ROOT / project_cfg["cleaned_dir"]
    manifest_path = REPO_ROOT / project_cfg["split_manifest"]
    print(f"[Dataset] Materializing split view from {manifest_path} -> {args.dataset_dir}")
    data_yaml, data_meta = materialize_split_dataset(
        cleaned_dir=cleaned_dir,
        manifest_path=manifest_path,
        output_dir=args.dataset_dir,
        rebuild=args.rebuild_dataset,
    )
    print(f"[Dataset] Ready: {data_yaml} (fingerprint={data_meta['manifest_fingerprint']}, reused={data_meta['reused_existing']})")

    # Step 2: Initialize YOLOv8n from scratch (strictly enforcing policy)
    if args.resume is not None:
        if not args.resume.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        from ultralytics import YOLO

        print(f"[Model] Resuming interrupted run from {args.resume}")
        model = YOLO(str(args.resume))
        model_info = {
            "model_cfg": "yolov8n.yaml",
            "pretrained": False,
            "initialization_method": f"resumed_from:{args.resume}",
        }
    else:
        print(f"[Model] Initializing {exp_cfg['model_cfg']} from scratch (pretrained={exp_cfg['pretrained']}) ...")
        model, model_info = build_yolov8n_from_scratch(
            model_cfg=exp_cfg["model_cfg"],
            pretrained=exp_cfg["pretrained"],
        )
        print(
            f"[Model] Random init verified | params={model_info['total_parameters']:,} | "
            f"init_fingerprint={model_info['initial_weight_fingerprint']}"
        )

    # Step 3: Build Ultralytics train kwargs
    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "project": str(args.runs_dir.resolve()),
        "name": args.exp,
        "exist_ok": True,
        "pretrained": False,  # Mandatory
        "seed": int(exp_cfg.get("seed", 42)),
        "deterministic": True,
        "amp": True,
        "plots": True,
        "save": True,
        "val": True,
        "verbose": True,
    }
    allowed_keys = [
        "epochs",
        "imgsz",
        "batch",
        "optimizer",
        "lr0",
        "lrf",
        "momentum",
        "weight_decay",
        "warmup_epochs",
        "cos_lr",
        "patience",
        "hsv_h",
        "hsv_s",
        "hsv_v",
        "degrees",
        "translate",
        "scale",
        "fliplr",
        "mosaic",
        "mixup",
        "copy_paste",
        "close_mosaic",
        "workers",
        "device",
        "fraction",
    ]
    for k in allowed_keys:
        if k in exp_cfg and exp_cfg[k] is not None:
            train_kwargs[k] = exp_cfg[k]

    if args.resume is not None:
        train_kwargs["resume"] = True

    env_info = collect_environment_info()
    print(f"[Env] {json.dumps(env_info)}")
    print(f"[Train] Starting experiment '{args.exp}' with args: {json.dumps(train_kwargs, indent=2)}")

    t0 = time.time()
    model.train(**train_kwargs)
    duration_sec = time.time() - t0
    print(f"[Train] Finished '{args.exp}' in {duration_sec:.1f}s ({duration_sec/60:.2f} min)")

    run_dir = args.runs_dir.resolve() / args.exp
    results_csv = run_dir / "results.csv"
    best_pt = run_dir / "weights" / "best.pt"

    metrics = extract_results_metrics(results_csv)
    metrics["training_duration_sec"] = round(duration_sec, 2)
    metrics["training_duration_min"] = round(duration_sec / 60.0, 2)

    # Step 4: Validate best checkpoint on VAL split ONLY (never test!) for per-class metrics
    per_class_metrics: dict[str, dict[str, float]] = {}
    if best_pt.exists():
        from ultralytics import YOLO

        print(f"[Val] Evaluating best checkpoint on VAL split: {best_pt}")
        best_model = YOLO(str(best_pt))
        val_res = best_model.val(
            data=str(data_yaml),
            split="val",
            imgsz=int(exp_cfg["imgsz"]),
            batch=int(exp_cfg["batch"]),
            device=exp_cfg.get("device", "0"),
            plots=True,
            project=str(run_dir),
            name="val_best",
            exist_ok=True,
        )
        metrics["val_best_precision"] = float(val_res.box.mp)
        metrics["val_best_recall"] = float(val_res.box.mr)
        metrics["val_best_mAP50"] = float(val_res.box.map50)
        metrics["val_best_mAP50_95"] = float(val_res.box.map)

        names = project_cfg["classes"]
        for i, cname in enumerate(names):
            try:
                p, r, ap50, ap = val_res.box.class_result(i)
                per_class_metrics[cname] = {
                    "precision": float(p),
                    "recall": float(r),
                    "mAP50": float(ap50),
                    "mAP50_95": float(ap),
                }
                metrics[f"val_{cname}_mAP50"] = float(ap50)
                metrics[f"val_{cname}_mAP50_95"] = float(ap)
            except Exception:
                continue

    # Save structured summary JSON
    summary = {
        "experiment": args.exp,
        "description": exp_cfg.get("description", ""),
        "model_info": model_info,
        "dataset_meta": {
            "manifest_fingerprint": data_meta["manifest_fingerprint"],
            "strategy": data_meta["strategy"],
            "seed": data_meta["seed"],
        },
        "environment": env_info,
        "hyperparameters": exp_cfg,
        "metrics": metrics,
        "per_class_val_metrics": per_class_metrics,
        "best_weights": str(best_pt) if best_pt.exists() else None,
        "run_dir": str(run_dir),
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Step 5: Log to MLflow
    mlflow_params = {
        **model_info,
        **{k: v for k, v in exp_cfg.items() if k != "description"},
        "dataset_manifest_fingerprint": data_meta["manifest_fingerprint"],
        "split_strategy": data_meta["strategy"],
        **env_info,
    }
    run_id = log_experiment_to_mlflow(
        tracking_dir=args.mlflow_dir,
        experiment_name=project_cfg["name"],
        run_name=args.exp,
        params=mlflow_params,
        metrics=metrics,
        run_dir=run_dir,
        extra_artifacts=[args.config],
    )
    if run_id:
        summary["mlflow_run_id"] = run_id
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[MLflow] Logged run '{args.exp}' -> run_id={run_id}")

    print("\n=== EXPERIMENT SUMMARY ===")
    print(f"Exp: {args.exp} | Duration: {duration_sec/60:.2f} min | Best Epoch: {metrics.get('best_epoch')}")
    print(
        f"Val Best -> P={metrics.get('val_best_precision', 0):.4f} | "
        f"R={metrics.get('val_best_recall', 0):.4f} | "
        f"mAP50={metrics.get('val_best_mAP50', 0):.4f} | "
        f"mAP50-95={metrics.get('val_best_mAP50_95', 0):.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
