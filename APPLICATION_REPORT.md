# Application Report — Streamlit Waste Detection App

## Overview

`app/streamlit_app.py` is an inference-only interface for the project's YOLOv8n scratch and YOLOv12s fine-tuned detectors. It supports the six dataset classes: BIODEGRADABLE, CARDBOARD, GLASS, METAL, PAPER, and PLASTIC.

## Implemented features

- Local checkpoint selection and validation of the detection task and six-class mapping.
- Upload or camera capture with image-format, size, and resolution checks.
- Shared inference settings and side-by-side comparison on the same input.
- Confidence and NMS IoU controls, selectable 416/512/640 resolutions, CPU or automatic device selection, and class-agnostic NMS toggle.
- Model-resource caching, annotated boxes, class-count charts, prediction time, confidence scores, and per-object tables.
- Annotated PNG and detection CSV downloads.
- Recorded training/validation metrics displayed only for the matching checkpoint SHA-256; these are not independent test results.
- General recycling guidance separated from the actual model predictions.

## Local launch

The supplied Windows scripts use an isolated Python 3.12 environment. Place the trusted checkpoints in `models/` as described in [models/README.md](models/README.md). Run `setup_streamlit.bat` once, then `run_streamlit.bat`. The app listens on localhost at port 8501. See the [README](README.md#running-the-application) for manual setup.

## Verification

The interface and helpers were exercised using Streamlit's AppTest and unit tests. Both local trained checkpoints were successfully loaded and executed on CPU with Python 3.12.10, PyTorch 2.16.0+cpu, Ultralytics 8.4.248, and Streamlit 1.67.0. The NMS toggle was tested in both states. Tests can be run with:

```powershell
.\.venv-streamlit\Scripts\python.exe -m unittest discover -s tests -p test_streamlit_integration.py -v
```

A small diagnostic on 24 randomly selected mixed-class validation images (115 labeled objects; IoU >= 0.50, class-aware matching) compared inference-only settings for the fine-tuned checkpoint:

| Configuration | Precision | Recall | F1 |
|---|---:|---:|---:|
| 512 px, confidence 0.25, NMS IoU 0.70, class-aware NMS | 84.4% | 80.0% | 82.1% |
| 512 px, confidence 0.25, NMS IoU 0.40, class-agnostic NMS | 87.4% | 78.3% | 82.6% |

The updated defaults are based on this limited diagnostic, not a full validation or test-set benchmark. The sample is class-imbalanced and contains no biodegradable labels. Class-agnostic NMS may suppress distinct overlapping objects, and it does not fix classification errors. The validation and held-out evaluation reports elsewhere in the repository remain unchanged.

## Scope and limitations

No retraining, dataset modification, or new checkpoint was introduced by this integration. Synthetic or out-of-distribution images may yield inaccurate or duplicate detections; model confidence does not guarantee correctness. Only trusted project checkpoints should be loaded, because PyTorch checkpoints can contain serialized executable objects. This interface gives general sorting guidance, not a guarantee of recyclability or a complete waste-management system.
