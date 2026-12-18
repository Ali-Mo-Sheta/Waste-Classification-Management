"""Streamlit Web Application for Waste Classification & Management (YOLOv8n from scratch).

Features:
- Image upload (JPG/JPEG/PNG/WEBP)
- Real YOLOv8n-from-scratch inference using the trained checkpoint (no dummy outputs)
- Adjustable confidence threshold
- Bounding-box visualization and predicted class/confidence table
- Object counts by class
- Download annotated PNG image
- Practical waste sorting & recycling guidance (clearly separated from model predictions)
"""
from __future__ import annotations

import io
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS_CANDIDATES = [
    REPO_ROOT / "models" / "best.pt",
    REPO_ROOT / "runs" / "detect" / "best.pt",
    REPO_ROOT / "kaggle_outputs" / "best.pt",
]

CLASS_NAMES = [
    "BIODEGRADABLE",
    "CARDBOARD",
    "GLASS",
    "METAL",
    "PAPER",
    "PLASTIC",
]

CLASS_COLORS = {
    "BIODEGRADABLE": "#2E7D32",
    "CARDBOARD": "#8D6E63",
    "GLASS": "#0277BD",
    "METAL": "#546E7A",
    "PAPER": "#F9A825",
    "PLASTIC": "#D84315",
}

DISPOSAL_GUIDANCE = {
    "BIODEGRADABLE": {
        "bin": "Organic / Compost Bin",
        "tip": "Place food scraps, peels, and organic waste in compost or green waste bins. Keep non-organic packaging out.",
    },
    "CARDBOARD": {
        "bin": "Cardboard / Paper Recycling",
        "tip": "Flatten boxes to save space, remove tape or plastic liners, and keep dry. Heavily grease-stained cardboard goes in compost/general waste.",
    },
    "GLASS": {
        "bin": "Glass Recycling",
        "tip": "Empty and rinse bottles/jars. Remove metal lids and recycle them separately if required by local rules. Do not mix broken window glass or ceramics with container glass.",
    },
    "METAL": {
        "bin": "Metal Recycling",
        "tip": "Empty and rinse aluminum/steel cans. Crush if convenient. Watch for sharp edges on opened lids.",
    },
    "PAPER": {
        "bin": "Paper Recycling",
        "tip": "Keep clean and dry. Remove plastic sleeves or heavy staples. Note: some datasets label foam cups inside paper—verify material before recycling locally.",
    },
    "PLASTIC": {
        "bin": "Plastic Recycling (Check Resin Code)",
        "tip": "Empty and rinse containers. Check local acceptance rules for resin codes (commonly #1 PET and #2 HDPE). Avoid placing thin plastic bags in curbside single-stream bins.",
    },
}


def find_default_weights() -> Path | None:
    for p in DEFAULT_WEIGHTS_CANDIDATES:
        if p.exists():
            return p
    return None


@st.cache_resource(show_spinner="Loading YOLOv8n-from-scratch model...")
def load_model(weights_path: str):
    from ultralytics import YOLO

    return YOLO(weights_path)


def annotate_image(pil_img: Image.Image, results, conf_threshold: float) -> tuple[Image.Image, list[dict]]:
    img_rgb = np.array(pil_img.convert("RGB"))
    annotated = img_rgb.copy()
    detections: list[dict] = []

    boxes = results[0].boxes
    names = results[0].names

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue
            cls_id = int(box.cls[0])
            cls_name = names.get(cls_id, CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id))
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]

            hex_color = CLASS_COLORS.get(cls_name, "#1E88E5").lstrip("#")
            rgb_color = tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))

            cv2.rectangle(annotated, (x1, y1), (x2, y2), rgb_color, 2)
            label = f"{cls_name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            y_text = max(y1 - 6, th + 4)
            cv2.rectangle(annotated, (x1, y_text - th - 4), (x1 + tw + 4, y_text + 2), rgb_color, -1)
            cv2.putText(annotated, label, (x1 + 2, y_text - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            detections.append(
                {
                    "Class": cls_name,
                    "Confidence": round(conf, 4),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )

    return Image.fromarray(annotated), detections


def main() -> None:
    st.set_page_config(
        page_title="Waste Classification & Management (YOLOv8n)",
        page_icon="♻️",
        layout="wide",
    )

    st.title("♻️ Waste Classification & Management")
    st.caption("Object detection powered by **YOLOv8n trained entirely from scratch** (`yolov8n.yaml`, `pretrained=False`).")

    with st.sidebar:
        st.header("Model & Inference Settings")
        default_weights = find_default_weights()
        weights_input = st.text_input(
            "Model checkpoint path (`.pt`)",
            value=str(default_weights) if default_weights else str(REPO_ROOT / "models" / "best.pt"),
        )
        conf_threshold = st.slider(
            "Confidence threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
        )
        imgsz = st.select_slider(
            "Inference image size",
            options=[416, 512, 640],
            value=640,
        )
        st.markdown("---")
        st.markdown("**Supported Classes (6)**")
        for i, cname in enumerate(CLASS_NAMES):
            st.markdown(f"- `{i}`: {cname}")

    weights_path = Path(weights_input)
    if not weights_path.exists():
        st.error(
            f"Trained checkpoint not found at `{weights_path}`. "
            "Place the final trained `best.pt` inside `models/` (or enter its full path in the sidebar). "
            "Dummy/untrained predictions are intentionally disabled."
        )
        st.stop()

    try:
        model = load_model(str(weights_path))
    except Exception as exc:
        st.error(f"Failed to load model checkpoint `{weights_path}`: {exc}")
        st.stop()

    uploaded = st.file_uploader(
        "Upload a waste image (JPG, JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded is None:
        st.info("Upload an image to run real-time YOLOv8n waste object detection.")
        return

    try:
        pil_img = Image.open(uploaded)
        pil_img.load()
    except (UnidentifiedImageError, OSError) as exc:
        st.error(f"Invalid or corrupted image file: {exc}")
        return

    with st.spinner("Running object detection..."):
        try:
            results = model.predict(
                source=np.array(pil_img.convert("RGB")),
                imgsz=imgsz,
                conf=conf_threshold,
                verbose=False,
            )
            annotated_img, detections = annotate_image(pil_img, results, conf_threshold)
        except Exception as exc:
            st.error(f"Inference error: {exc}")
            return

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(pil_img, use_container_width=True)
    with col2:
        st.subheader("Model Detections")
        st.image(annotated_img, use_container_width=True)

        buf = io.BytesIO()
        annotated_img.save(buf, format="PNG")
        st.download_button(
            label="⬇️ Download Annotated Image (PNG)",
            data=buf.getvalue(),
            file_name=f"annotated_{Path(uploaded.name).stem}.png",
            mime="image/png",
        )

    st.markdown("---")
    st.subheader("Prediction Summary (Model Output)")
    if not detections:
        st.warning("No waste objects detected above the selected confidence threshold. Try lowering the threshold.")
        return

    counts = Counter(d["Class"] for d in detections)
    metric_cols = st.columns(len(counts) + 1)
    metric_cols[0].metric("Total Objects", len(detections))
    for idx, (cname, cnt) in enumerate(sorted(counts.items()), start=1):
        metric_cols[idx].metric(cname, cnt)

    st.dataframe(detections, use_container_width=True)

    st.markdown("---")
    st.subheader("General Waste Sorting Guidance (Informational)")
    st.caption(
        "The recommendations below are general recycling guidance associated with each predicted category "
        "— they are **not** model outputs. Always follow your local municipal waste guidelines."
    )
    for cname in sorted(counts.keys()):
        guide = DISPOSAL_GUIDANCE.get(cname)
        if guide:
            with st.expander(f"{cname} ({counts[cname]} detected) — {guide['bin']}", expanded=True):
                st.write(guide["tip"])


if __name__ == "__main__":
    main()
