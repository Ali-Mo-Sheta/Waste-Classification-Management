# Application Report — Streamlit Waste Detection App

## Overview

`app/streamlit_app.py` provides an interactive web interface for running real **YOLOv8n-from-scratch** object detection on user-uploaded waste images and presenting general recycling guidance for the 6 supported categories (`BIODEGRADABLE`, `CARDBOARD`, `GLASS`, `METAL`, `PAPER`, `PLASTIC`).

## Features Implemented

1. Image upload (`JPG`, `JPEG`, `PNG`, `WEBP`) with graceful validation for corrupt/invalid files.
2. Real model inference using the trained checkpoint (`models/best.pt` by default, configurable in the sidebar). Dummy/untrained outputs are intentionally disabled.
3. Bounding-box visualization with color-coded class labels and confidence scores.
4. Adjustable confidence threshold slider (`0.05`–`0.95`, default `0.25`) and inference image size selector (`416`, `512`, `640`).
5. Object counts by class (Streamlit metric cards) and a structured detections table (`Class`, `Confidence`, `x1`, `y1`, `x2`, `y2`).
6. Annotated image download button (`PNG`).
7. Practical sorting & recycling guidance for each detected category, **explicitly separated** from model predictions with an informational disclaimer.

## Local Run Instructions

```powershell
# After placing the final trained checkpoint at models/best.pt:
streamlit run app/streamlit_app.py
```

## Status

- Code implemented: **Complete** (`app/streamlit_app.py`).
- End-to-end verification with final trained `best.pt`: **Pending** (waiting for Kaggle training completion and checkpoint retrieval).
