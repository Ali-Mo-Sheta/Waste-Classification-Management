"""Local, inference-only interface for the project's six-class YOLO detectors."""
from __future__ import annotations

import hashlib
import io
import threading
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("BIODEGRADABLE", "CARDBOARD", "GLASS", "METAL", "PAPER", "PLASTIC")
COLORS = dict(zip(CLASSES, ("#24965A", "#B58249", "#287DB0", "#65778A", "#A97810", "#C65937")))
GUIDE = {
    "BIODEGRADABLE": ("Organic / compost", "Separate food scraps and suitable organic material from packaging."),
    "CARDBOARD": ("Cardboard recycling", "Flatten and keep clean and dry; check local rules for soiled cardboard."),
    "GLASS": ("Glass recycling", "Separate eligible bottles and jars. Handle broken glass carefully."),
    "METAL": ("Metal recycling", "Separate eligible metal containers; watch for sharp edges."),
    "PAPER": ("Paper recycling", "Keep paper clean and dry; verify that foam-coated items are actually accepted."),
    "PLASTIC": ("Plastic recycling", "Check the material and local acceptance rules before sorting."),
}
MODELS = {
    "YOLOv12s � Fine-tuned": {
        "file": "yolo12s_512.pt", "size": 512,
        "sha256": "7c10f667cfcbff62e969e84ae2853ee852ce7f82678f66d3ad4f2ae0f8b8be69",
        "metrics": (0.75413, 0.61106, 0.67450, 0.48715),
    },
    "YOLOv8n � From scratch": {
        "file": "best.pt", "size": 416,
        "sha256": "890067d5b61b25ab06749f512da6a3d6acd9d10d1b234b1ef06e80796eac4f98",
        "metrics": (0.70520, 0.49490, 0.57200, 0.39451),
    },
}
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 30_000_000
TABLE_COLUMNS = ["Class", "Confidence", "x1", "y1", "x2", "y2"]


def decode_image(data: bytes) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise ValueError("The image exceeds 20 MB.")
    with Image.open(io.BytesIO(data)) as raw:
        if raw.width * raw.height > MAX_PIXELS:
            raise ValueError("Image resolution exceeds 30 megapixels.")
        return ImageOps.exif_transpose(raw).convert("RGB")


@st.cache_data(show_spinner=False)
def file_digest(path: str, size: int, mtime_ns: int) -> str:
    # size and mtime are part of the cache key; changed checkpoints invalidate it.
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checkpoint_info(root: Path = ROOT) -> dict:
    records = {}
    for name, meta in MODELS.items():
        path = root / "models" / meta["file"]
        record = {**meta, "path": path, "present": path.is_file(), "verified": False, "digest": None}
        if record["present"]:
            try:
                info = path.stat()
                record["digest"] = file_digest(str(path), info.st_size, info.st_mtime_ns)
                record["verified"] = record["digest"] == meta["sha256"]
            except OSError:
                record["present"] = False
        records[name] = record
    return records


def validate_model_names(names) -> None:
    try:
        if len(names) != len(CLASSES):
            raise ValueError
        actual = tuple(str(names[i]).strip().upper() for i in range(len(CLASSES)))
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        raise ValueError("The checkpoint does not contain the project's six waste classes.") from exc
    if actual != CLASSES:
        raise ValueError(f"Unexpected class mapping: {actual}. Expected {CLASSES}.")


@st.cache_resource(show_spinner=False)
def load_model(path: str, digest: str):
    from ultralytics import YOLO

    model = YOLO(path)
    if model.task != "detect":
        raise ValueError("Expected an object-detection checkpoint.")
    validate_model_names(model.names)
    return model, threading.Lock()


def annotate(image: Image.Image, result) -> tuple[Image.Image, list[dict]]:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    font_size = max(12, min(40, round(min(image.size) / 30)))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        font = ImageFont.load_default(size=font_size)
    width = max(2, round(min(image.size) / 200))
    rows = []
    for box in result.boxes or []:
        cls_id = int(box.cls[0])
        if not 0 <= cls_id < len(CLASSES):
            raise ValueError(f"Invalid detected class ID: {cls_id}")
        cls = CLASSES[cls_id]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(round, box.xyxy[0].tolist())
        x1, x2 = sorted(max(0, min(image.width - 1, x)) for x in (x1, x2))
        y1, y2 = sorted(max(0, min(image.height - 1, y)) for y in (y1, y2))
        color = COLORS[cls]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        label = f"{cls} {conf:.0%}"
        bounds = draw.textbbox((0, 0), label, font=font)
        label_w, label_h = bounds[2] + 8, bounds[3] - bounds[1] + 8
        left = min(x1, max(0, image.width - label_w))
        top = max(0, y1 - label_h)
        draw.rectangle((left, top, min(image.width - 1, left + label_w), min(image.height - 1, top + label_h)), fill=color)
        draw.text((left + 4, top + 4 - bounds[1]), label, font=font, fill="white")
        rows.append(dict(zip(TABLE_COLUMNS, (cls, conf, x1, y1, x2, y2))))
    rows.sort(key=lambda row: row["Confidence"], reverse=True)
    return annotated, rows


def run_inference(record: dict, image: Image.Image, confidence: float, iou: float, size: int, device: str, agnostic: bool = True):
    # PIL inputs preserve RGB semantics. Ultralytics NumPy inputs expect BGR.
    model, lock = load_model(str(record["path"]), record["digest"])
    start = time.perf_counter()
    with lock:
        result = model.predict(source=image, conf=confidence, iou=iou, imgsz=size,
                               device="cpu" if device == "CPU" else None,
                               agnostic_nms=agnostic, max_det=500, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000
    annotated, rows = annotate(image, result)
    return {"image": annotated, "rows": rows, "elapsed_ms": elapsed_ms, "size": size}


def png_bytes(image: Image.Image) -> bytes:
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return buffer.getvalue()


def show_results(result: dict, name: str, stem: str, key: str) -> None:
    rows = result["rows"]
    counts = Counter(row["Class"] for row in rows)
    st.subheader(name)
    st.image(result["image"], width="stretch")
    a, b, c = st.columns(3)
    a.metric("Detections", len(rows))
    b.metric("Classes found", len(counts))
    c.metric("Prediction time", f"{result['elapsed_ms']:.0f} ms")
    if not rows:
        st.info("No detections at this threshold. This does not prove that the image contains no waste.")
    else:
        counts_df = pd.DataFrame({"Class": CLASSES, "Count": [counts[cls] for cls in CLASSES]})
        st.bar_chart(counts_df, x="Class", y="Count", color="#30936D", horizontal=True)
        df = pd.DataFrame(rows, columns=TABLE_COLUMNS)
        visible_df = df.assign(Confidence=(df["Confidence"] * 100).round(2))
        st.dataframe(visible_df, hide_index=True, width="stretch", column_config={
            "Confidence": st.column_config.ProgressColumn("Confidence", format="%.2f%%", min_value=0, max_value=100),
        })
        st.download_button("Download detection CSV", df.to_csv(index=False).encode("utf-8"),
                           f"{stem}_{key}.csv", "text/csv", key=f"csv_{key}")
        with st.expander("Sorting guidance for detected categories"):
            for cls in CLASSES:
                if counts[cls]:
                    bin_name, advice = GUIDE[cls]
                    st.markdown(f"**{cls.title()} � {bin_name}** ({counts[cls]})")
                    st.write(advice)
            st.caption("General information, not a prediction of recyclability. Check local rules and verify the material.")
    st.download_button("Download annotated PNG", png_bytes(result["image"]),
                       f"{stem}_{key}.png", "image/png", key=f"png_{key}")


def performance_view(records: dict) -> None:
    st.subheader("Recorded checkpoint metrics")
    st.caption("Values embedded in the matching checkpoints during training/validation. These are not independent test-set results; the training configurations also differed.")
    rows = []
    for name, row in records.items():
        if row["verified"]:
            p, r, m50, m5095 = row["metrics"]
            rows.append({"Model": name, "Precision": p, "Recall": r, "mAP50": m50, "mAP50-95": m5095, "Training size": row["size"]})
    if not rows:
        st.info("No checkpoint exactly matches the reviewed files. Recorded metrics are hidden to avoid attributing them to different models.")
        return
    df = pd.DataFrame(rows)
    cols = {k: st.column_config.NumberColumn(k, format="percent") for k in ("Precision", "Recall", "mAP50", "mAP50-95")}
    st.dataframe(df, hide_index=True, width="stretch", column_config=cols)
    chart = df.melt(id_vars="Model", value_vars=["Precision", "Recall", "mAP50", "mAP50-95"], var_name="Metric", value_name="Score")
    st.bar_chart(chart, x="Metric", y="Score", color="Model", stack=False)
    st.caption("mAP50 evaluates detection at IoU 0.50; mAP50-95 averages detection performance across multiple IoU thresholds. Confidence on an individual prediction is not accuracy.")


def main() -> None:
    st.set_page_config(page_title="Waste Management | Vision Studio", page_icon="??", layout="wide")
    st.title("?? Waste Vision")
    st.markdown("Detect and compare waste categories with your trained models.")
    records = checkpoint_info()
    available = [name for name, row in records.items() if row["present"]]
    with st.sidebar:
        st.header("Detection settings")
        if available:
            selection = st.multiselect("Models", available, default=available[:1])
        else:
            selection = []
            st.warning("No checkpoints found in models/.")
        for name, row in records.items():
            marker = "Available" if row["present"] else "Missing"
            st.caption(f"{marker} � {row['file']}")
        confidence = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
        iou = st.slider("NMS IoU threshold", 0.10, 0.90, 0.40, 0.05)
        agnostic = st.checkbox("Suppress overlapping class conflicts", value=True,
                               help="Class-agnostic NMS suppresses highly overlapping boxes even when their predicted classes differ. This may hide distinct overlapping objects and cannot correct a wrong class prediction.")
        default_size = 512 if selection and selection[0].startswith("YOLOv12") else 416
        sizes = ["416", "512", "640"]
        size = int(st.selectbox("Inference size (px)", sizes, index=sizes.index(str(default_size))))
        device = st.radio("Device", ["CPU", "Auto"], help="CPU works without a GPU. Auto lets Ultralytics select an available device.")
        st.caption("Both models use the same selected settings for a visual comparison. No training or dataset download takes place.")
    left, middle, right = st.columns(3)
    left.metric("Supported categories", len(CLASSES))
    middle.metric("Local checkpoints", len(available))
    right.metric("Mode", "Compare" if len(selection) > 1 else "Detect")
    detect, performance, guide = st.tabs(["Detect waste", "Model performance", "Sorting guide"])
    with detect:
        if not available:
            st.error("Place the project's trusted best.pt or yolo12s_512.pt in the models/ directory.")
        source = st.radio("Image source", ["Upload image", "Camera"], horizontal=True)
        uploaded = st.file_uploader("Choose a waste image", type=["jpg", "jpeg", "png", "webp"], key="upload") if source == "Upload image" else st.camera_input("Take a waste photo", key="camera")
        if uploaded is None:
            st.info("Add an image, select one or both checkpoints, and run detection.")
        else:
            try:
                data = uploaded.getvalue()
                image = decode_image(data)
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
                st.error(f"Cannot read this image: {exc}")
            else:
                with st.expander("Original image", expanded=True):
                    st.image(image, width="stretch")
                    st.caption(f"{image.width} x {image.height} px")
                signature = (hashlib.sha256(data).hexdigest(), tuple((name, records[name]["digest"]) for name in selection), confidence, iou, size, device, agnostic)
                if st.session_state.get("run_signature") != signature:
                    st.session_state.pop("run_results", None)
                    st.session_state.pop("run_errors", None)
                if st.button("Run detection" if len(selection) <= 1 else "Compare both models", type="primary", disabled=not selection, width="stretch"):
                    results, errors = {}, {}
                    for name in selection:
                        with st.spinner(f"Running {name}..."):
                            try:
                                results[name] = run_inference(records[name], image, confidence, iou, size, device, agnostic)
                            except Exception as exc:
                                errors[name] = f"{type(exc).__name__}: {exc}"
                    st.session_state.update(run_signature=signature, run_results=results, run_errors=errors)
                for name, message in st.session_state.get("run_errors", {}).items():
                    st.error(f"{name}: {message}")
                    st.caption("Check the CPU PyTorch / Ultralytics installation and use the trusted project checkpoints.")
                results = st.session_state.get("run_results", {})
                if results:
                    if len(results) == 2:
                        st.caption("Visual comparison on one image is not a benchmark; first-run warm-up may affect prediction time.")
                    containers = st.columns(len(results)) if len(results) > 1 else [st.container()]
                    for container, (name, result) in zip(containers, results.items()):
                        with container:
                            key = Path(records[name]["file"]).stem
                            show_results(result, name, Path(uploaded.name).stem, key)
    with performance:
        performance_view(records)
    with guide:
        st.subheader("Six waste categories")
        st.caption("Use this as general information, not as a substitute for local municipal rules.")
        for row in (CLASSES[:3], CLASSES[3:]):
            for col, cls in zip(st.columns(3), row):
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{cls.title()}**")
                        bin_name, advice = GUIDE[cls]
                        st.markdown(bin_name)
                        st.write(advice)


if __name__ == "__main__":
    main()
