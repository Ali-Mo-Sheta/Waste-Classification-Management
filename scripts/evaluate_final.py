"""Final held-out test set evaluation for the selected YOLOv8n-from-scratch checkpoint.

Only run this AFTER selecting the final model strictly using validation metrics.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.training.dataset_builder import materialize_split_dataset

CLASS_NAMES = [
    "BIODEGRADABLE",
    "CARDBOARD",
    "GLASS",
    "METAL",
    "PAPER",
    "PLASTIC",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate selected final checkpoint on the held-out test set.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to selected best.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "data" / "stratified_yolo")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "runs" / "final_eval")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for qualitative sample plots")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.weights}")

    data_yaml, data_meta = materialize_split_dataset(
        cleaned_dir=REPO_ROOT / "data" / "cleaned",
        manifest_path=REPO_ROOT / "data" / "metadata" / "stratified_split_manifest.json",
        output_dir=args.dataset_dir,
    )

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Final Eval] Running test split evaluation on {args.weights} (imgsz={args.imgsz}) ...")
    res = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        plots=True,
        project=str(args.output_dir.resolve()),
        name="test_metrics",
        exist_ok=True,
    )

    per_class = {}
    for i, cname in enumerate(CLASS_NAMES):
        try:
            p, r, ap50, ap = res.box.class_result(i)
            per_class[cname] = {
                "precision": float(p),
                "recall": float(r),
                "mAP50": float(ap50),
                "mAP50_95": float(ap),
            }
        except Exception as exc:
            per_class[cname] = {"error": str(exc)}

    out = {
        "weights": str(args.weights),
        "imgsz": args.imgsz,
        "dataset_manifest_fingerprint": data_meta["manifest_fingerprint"],
        "split": "test",
        "overall": {
            "precision": float(res.box.mp),
            "recall": float(res.box.mr),
            "mAP50": float(res.box.map50),
            "mAP50_95": float(res.box.map),
        },
        "per_class": per_class,
        "speed_ms_per_img": {k: float(v) for k, v in res.speed.items()},
    }

    metrics_path = args.output_dir / "final_test_metrics.json"
    metrics_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Save a few qualitative detection examples from the test split
    test_images = sorted((args.dataset_dir / "test" / "images").iterdir())[:12]
    if test_images:
        model.predict(
            source=[str(p) for p in test_images],
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
            save=True,
            project=str(args.output_dir.resolve()),
            name="qualitative_samples",
            exist_ok=True,
        )

    print("\n=== FINAL TEST SET EVALUATION ===")
    print(json.dumps(out, indent=2))
    print(f"\nSaved to {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
