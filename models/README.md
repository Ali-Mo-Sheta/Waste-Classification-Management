# Model Artifacts Directory

The application expects trusted, locally available checkpoints:

```text
models/best.pt          # YOLOv8n trained from scratch
models/yolo12s_512.pt   # YOLOv12s fine-tuned on the waste dataset
```

Model weights are excluded from Git by `.gitignore` to respect repository storage limits. Retrieve YOLOv8n from the baseline training artifacts (Kaggle notebook `alisheta/waste-classification-yolov8n-training`) and YOLOv12s from the project's fine-tuning artifacts or the project team. Do not use unrelated COCO weights or untrusted checkpoints.

One or both models can be used by `app/streamlit_app.py`. The app verifies the six-class mapping before inference and displays checkpoint training/validation metrics only when the file SHA-256 matches the reviewed artifact. A valid replacement checkpoint can run, but the old metrics will not be attributed to it.

See [Running the Application](../README.md#running-the-application) for setup and usage.
