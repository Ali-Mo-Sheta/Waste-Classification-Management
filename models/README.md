# Model Artifacts Directory

Trained YOLOv8n-from-scratch checkpoints (`best.pt`) are excluded from Git via `.gitignore` to respect repository storage limits.

After retrieving `experiment_artifacts.zip` from the Kaggle notebook output (`alisheta/waste-classification-yolov8n-training`), place the selected final checkpoint here:

```
models/best.pt
yolo12s_512.pt
```

`app/streamlit_app.py` automatically loads `models/best.pt` by default.
