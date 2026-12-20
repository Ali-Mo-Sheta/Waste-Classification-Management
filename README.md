# Waste Classification Management

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?logo=pytorch&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-Object_Detection-111F68)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_Application-FF4B4B?logo=streamlit&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Training-20BEFF?logo=kaggle&logoColor=white)

A computer vision project for detecting and classifying waste objects using deep learning and YOLO-based object detection models.

The project investigates the performance of a YOLOv8n model trained from scratch and a pretrained YOLOv12s model fine-tuned on the same waste detection dataset.

It covers dataset analysis, preprocessing, model training, experimental evaluation, performance comparison, and deployment through an interactive Streamlit application.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Dataset](#dataset)
- [Data Preprocessing](#data-preprocessing)
- [Models](#models)
- [Training Configuration](#training-configuration)
- [Experimental Results](#experimental-results)
- [Visual Predictions](#visual-predictions)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [Model Training](#model-training)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [References](#references)
- [Contributors](#contributors)

---

## Project Overview

Waste management is an important environmental challenge that requires efficient waste identification, sorting, and recycling.

Manual waste classification can be time-consuming and inconsistent, particularly when dealing with multiple waste objects in complex environments.

This project applies computer vision and deep learning techniques to automatically detect waste objects, determine their categories, and identify their locations within images using bounding boxes.

Two object detection approaches were investigated:

- **YOLOv8n** trained from scratch as a baseline.
- **YOLOv12s** fine-tuned using pretrained COCO weights.

Both approaches were evaluated using the same dataset split to provide a consistent experimental comparison.

---

## Project Objectives

- Develop an automated waste detection and classification system.
- Analyze and preprocess a real-world waste detection dataset.
- Investigate the performance of training an object detector from scratch.
- Evaluate transfer learning using a pretrained YOLO model.
- Compare detection performance and computational efficiency.
- Provide an interactive application for waste detection.
- Support waste sorting and recycling awareness.

---

## Key Features

- Multi-object detection within a single image.
- Classification of six waste categories.
- Dataset auditing and annotation validation.
- Duplicate image detection and removal.
- Reproducible dataset splitting.
- Training from scratch and transfer learning.
- GPU-accelerated model training.
- Model performance comparison.
- Bounding box visualization.
- Confidence score display.
- Interactive Streamlit application with local checkpoint selection, camera capture, and side-by-side model comparison.
- Downloadable annotated PNG images and detection CSV reports.
- Configurable confidence, NMS IoU, and class-agnostic NMS settings.
- Recycling guidance for detected waste categories.

---

## System Architecture

The project follows a structured computer vision pipeline.

```mermaid
flowchart TD
    A[Waste Detection Dataset] --> B[Dataset Inspection]
    B --> C[Data Cleaning and Validation]
    C --> D[Exploratory Data Analysis]
    D --> E[Dataset Splitting]

    E --> F[Training Set]
    E --> G[Validation Set]
    E --> H[Test Set]

    F --> I[YOLOv8n From Scratch]
    F --> J[YOLOv12s Fine-Tuning]

    I --> K[Model Validation]
    J --> K
    G --> K

    K --> L[Checkpoint Selection]
    L --> M[Final Model Evaluation]
    H --> M

    M --> N[Performance Comparison]
    N --> O[Streamlit Application]

    O --> P[Waste Detection]
    P --> Q[Classification and Recycling Guidance]
```

---

## Dataset

The project uses the Garbage Detection dataset available on Kaggle.

**Dataset Source:** [Garbage Detection Dataset](https://www.kaggle.com/datasets/viswaprakash1990/garbage-detection)

### Dataset Statistics

| Property | Value |
|---|---:|
| Original Images | 10,464 |
| Cleaned Images | 10,443 |
| Annotated Objects | 73,940 |
| Number of Classes | 6 |
| Original Image Resolution | 416 × 416 |
| Annotation Format | YOLO |
| Task | Object Detection |

### Waste Categories

| Class ID | Category | Description |
|---:|---|---|
| 0 | BIODEGRADABLE | Organic and biodegradable waste |
| 1 | CARDBOARD | Cardboard boxes and packaging |
| 2 | GLASS | Glass bottles and containers |
| 3 | METAL | Metal cans and metallic objects |
| 4 | PAPER | Paper products and discarded paper |
| 5 | PLASTIC | Plastic bottles and containers |

### Dataset Split

The cleaned dataset was divided into training, validation, and testing subsets using a reproducible split manifest.

| Split | Images | Objects | Image Percentage |
|---|---:|---:|---:|
| Training | 7,309 | 51,786 | 70% |
| Validation | 1,567 | 11,439 | 15% |
| Testing | 1,567 | 10,715 | 15% |
| **Total** | **10,443** | **73,940** | **100%** |

### Training Class Distribution

| Category | Objects |
|---|---:|
| BIODEGRADABLE | 32,016 |
| CARDBOARD | 3,199 |
| GLASS | 5,323 |
| METAL | 3,913 |
| PAPER | 3,200 |
| PLASTIC | 4,135 |
| **Total** | **51,786** |

The dataset exhibits class imbalance, particularly in the biodegradable category, which represents approximately 62% of all training annotations.

The same split manifest was used for both model training approaches.

[View Dataset Split Manifest](data/metadata/stratified_split_manifest.json)

---

## Data Preprocessing

Several preprocessing and validation operations were performed to improve dataset quality before training.

### Data Cleaning

- Image integrity verification.
- Annotation format validation.
- Duplicate image detection.
- Removal of duplicate images.
- Removal of zero-area bounding boxes.
- Bounding box coordinate validation.
- Image and annotation matching.
- Class ID verification.

### Cleaning Summary

| Operation | Result |
|---|---:|
| Duplicate Images Removed | 21 |
| Zero-Area Bounding Boxes Removed | 17 |
| Final Images | 10,443 |
| Final Bounding Boxes | 73,940 |

The dataset audit also identified annotation disagreements among duplicate images. These cases are documented in the annotation review and remain relevant when interpreting model performance.

### Data Augmentation

The training pipeline includes augmentation techniques such as:

- Mosaic augmentation.
- Horizontal flipping.
- Image scaling.
- Translation.
- HSV color augmentation.

Augmentation settings were adjusted according to each experiment.

### Related Reports

- [Dataset Audit](DATASET_AUDIT.md)
- [Dataset Quality Report](reports/DATA_QUALITY_REPORT.md)
- [Exploratory Data Analysis](reports/EDA_REPORT.md)
- [Data Cleaning Report](reports/DATA_CLEANING_REPORT.md)
- [Data Preparation Report](reports/DATA_PREPARATION_REPORT.md)
- [Data Validation Report](reports/DATA_VALIDATION_REPORT.md)
- [Annotation Conflict Review](reports/annotation_review/ANNOTATION_CONFLICT_REVIEW.md)

---

## Models

### 1. YOLOv8n — Baseline

YOLOv8n was used as the baseline detector to investigate the performance of a lightweight object detection architecture trained entirely from scratch.

The model was initialized using the YOLOv8n architecture configuration without pretrained weights.

#### Model Characteristics

| Property | Value |
|---|---|
| Architecture | YOLOv8n |
| Initialization | Random |
| Pretrained Weights | No |
| Training Strategy | From Scratch |
| Training Resolution | 416 × 416 |
| Fused Parameters | 3.01 Million |
| Optimizer | SGD |

**Model Weights:** [best.pt](models/best.pt)

**Training Script:** [train_baseline.py](scripts/train_baseline.py)

**Training Report:** [Baseline Training Report](TRAINING_REPORT.md)

---

### 2. YOLOv12s — Fine-Tuned Model

YOLOv12s is an attention-centric real-time object detection architecture introduced by Tian et al. (2025).

The architecture incorporates attention mechanisms to improve feature representation and spatial information processing.

In this project, the model was initialized using pretrained COCO weights and fine-tuned on the six waste categories.

The purpose of this experiment was to investigate whether a larger attention-based detector combined with transfer learning could improve waste detection performance.

#### Model Characteristics

| Property | Value |
|---|---|
| Architecture | YOLOv12s |
| Initialization | COCO Pretrained Weights |
| Pretrained Weights | Yes |
| Training Strategy | Fine-Tuning |
| Training Resolution | 512 × 512 |
| Fused Parameters | 9.23 Million |
| Optimizer | AdamW |

**Model Weights:** [yolo12s_512.pt](models/yolo12s_512.pt)

**Training Notebook:** [YOLOv12s Fine-Tuning](notebooks/YOLOv12s_Fine_Tuning.ipynb)

**Research Paper:** [YOLOv12: Attention-Centric Real-Time Object Detectors](https://arxiv.org/abs/2502.12524)

---

## Training Configuration

Both models were trained using GPU-accelerated environments on Kaggle.

### Hyperparameters

| Parameter | YOLOv8n | YOLOv12s |
|---|---|---|
| Training Strategy | From Scratch | Fine-Tuning |
| Pretrained | False | True |
| Image Size | 416 | 512 |
| Maximum Epochs | 80 | 100 |
| Completed Epochs | 80 | 98 |
| Best Epoch | 80 | 78 |
| Batch Size | 64 | 32 |
| Optimizer | SGD | AdamW |
| Initial Learning Rate | 0.01 | 0.0005 |
| Weight Decay | 0.0005 | 0.0005 |
| Warmup Epochs | 3 | 3 |
| Patience | 20 | 20 |
| Mosaic | 1.0 | 0.3 |
| Close Mosaic | 10 | 15 |
| Mixed Precision | Enabled | Enabled |
| Random Seed | 42 | 42 |

### YOLOv12s Training Environment

| Component | Specification |
|---|---|
| Platform | Kaggle Notebooks |
| GPU | 2 × NVIDIA Tesla T4 |
| GPU Memory | 14.56 GiB per GPU |
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| Ultralytics | 8.4.248 |
| Distributed Training | DDP |
| Training Duration | Approximately 91.6 minutes |

### Training History

The YOLOv12s training process stopped at epoch 98 after 20 epochs without improvement in the checkpoint selection criterion.

The best checkpoint was obtained at epoch 78.

- [Training Configuration](reports/yolo12s/training/args.yaml)
- [Training History](reports/yolo12s/training/results.csv)
- [Experiment Settings](reports/yolo12s/training/settings.txt)

---

## Experimental Results

### Validation Resolution Comparison

The fine-tuned YOLOv12s checkpoint was evaluated at two different input resolutions using the validation dataset.

| Image Size | mAP@50 | mAP@50–95 |
|---|---:|---:|
| 416 × 416 | 65.87% | 47.29% |
| **512 × 512** | **67.49%** | **48.69%** |

The 512 × 512 resolution was selected for the final YOLOv12s evaluation based on validation performance.

![Validation Resolution Comparison](reports/yolo12s/figures/validation.png)

[Validation Results CSV](reports/yolo12s/evaluation/validation.csv)

---

### Final Test Results

The models were evaluated on the same test dataset containing 1,567 images and 10,715 annotated objects.

| Metric | YOLOv8n (416) | YOLOv8n (512) | YOLOv12s (512) |
|---|---:|---:|---:|
| Precision | 71.18% | 65.27% | **79.39%** |
| Recall | 52.38% | 50.06% | **59.53%** |
| mAP@50 | 60.04% | 56.35% | **67.78%** |
| mAP@50–95 | 41.64% | 33.98% | **49.22%** |
| Inference Time | **1.85 ms** | 2.65 ms | 10.10 ms |

![Model Performance Comparison](reports/yolo12s/figures/performance.png)

### Performance Improvement

Compared with the original YOLOv8n baseline at 416 × 416, the fine-tuned YOLOv12s model achieved:

| Metric | Improvement |
|---|---:|
| Precision | +8.21 percentage points |
| Recall | +7.15 percentage points |
| mAP@50 | +7.74 percentage points |
| mAP@50–95 | +7.58 percentage points |

The fine-tuned model achieved higher detection performance across all four overall metrics.

The baseline model maintained an advantage in inference speed and computational efficiency.

These experiments compare two complete training approaches. Differences in architecture, initialization, input resolution, and optimization settings prevent attributing the improvement exclusively to transfer learning.

### Inference Time Comparison

![Inference Time Comparison](reports/yolo12s/figures/speed.png)

Inference times were measured on a single NVIDIA Tesla T4 using a batch size of 16. The reported values exclude preprocessing and postprocessing.

### Per-Class Performance

#### Average Precision at IoU 0.50

![Per-Class AP50](reports/yolo12s/figures/AP50.png)

#### Average Precision at IoU 0.50–0.95

![Per-Class AP50-95](reports/yolo12s/figures/AP50-95.png)

### Evaluation Files

- [Overall Test Results](reports/yolo12s/evaluation/test.csv)
- [Per-Class Results](reports/yolo12s/evaluation/classes.csv)
- [YOLOv8n Evaluation — 416](reports/yolo12s/evaluation/YOLOv8n_416)
- [YOLOv8n Evaluation — 512](reports/yolo12s/evaluation/YOLOv8n_512)
- [YOLOv12s Evaluation — 512](reports/yolo12s/evaluation/YOLOv12s_512)

---

### Confusion Matrix

The normalized confusion matrix illustrates detection errors, missed objects, and classification confusion across the six waste categories.

| YOLOv8n | YOLOv12s |
|---|---|
| ![YOLOv8n Confusion Matrix](reports/yolo12s/evaluation/YOLOv8n_416/confusion_matrix_normalized.svg) | ![YOLOv12s Confusion Matrix](reports/yolo12s/evaluation/YOLOv12s_512/confusion_matrix_normalized.svg) |

### Precision-Recall Curves

| YOLOv8n | YOLOv12s |
|---|---|
| ![YOLOv8n PR Curve](reports/yolo12s/evaluation/YOLOv8n_416/BoxPR_curve.svg) | ![YOLOv12s PR Curve](reports/yolo12s/evaluation/YOLOv12s_512/BoxPR_curve.svg) |

### F1-Confidence Curves

| YOLOv8n | YOLOv12s |
|---|---|
| ![YOLOv8n F1 Curve](reports/yolo12s/evaluation/YOLOv8n_416/BoxF1_curve.svg) | ![YOLOv12s F1 Curve](reports/yolo12s/evaluation/YOLOv12s_512/BoxF1_curve.svg) |

---

## Visual Predictions

The following examples compare ground-truth annotations with predictions generated by both models.

The images were selected using a fixed random seed, with one example containing each waste category.

Each comparison contains:

- Left: Ground Truth
- Middle: YOLOv8n
- Right: YOLOv12s

Both detectors use the same input resolution and a confidence threshold of 0.25 for visualization.

### Biodegradable Waste

![Biodegradable Detection](reports/yolo12s/predictions/sample_BIODEGRADABLE.png)

### Cardboard

![Cardboard Detection](reports/yolo12s/predictions/sample_CARDBOARD.png)

### Glass

![Glass Detection](reports/yolo12s/predictions/sample_GLASS.png)

### Metal

![Metal Detection](reports/yolo12s/predictions/sample_METAL.png)

### Paper

![Paper Detection](reports/yolo12s/predictions/sample_PAPER.png)

### Plastic

![Plastic Detection](reports/yolo12s/predictions/sample_PLASTIC.png)

---

## Project Structure

```text
Waste-Classification-Management/
│
├── app/                    # Streamlit application
├── configs/                # Project and training configurations
├── data/                   # Cleaned dataset and metadata
├── kaggle_extracted/       # Extracted Kaggle configurations
├── mlruns/                 # MLflow experiment tracking
├── models/                 # Trained model checkpoints
├── notebooks/              # Data analysis and training notebooks
├── reports/                # Experimental results and visualizations
│   └── yolo12s/
│       ├── training/
│       ├── evaluation/
│       ├── figures/
│       └── predictions/
├── runs/                   # Baseline training outputs
├── scripts/                # Dataset and training scripts
├── src/                    # Core Python modules
├── tests/                  # Automated tests
├── requirements.txt
├── requirements-training.txt
├── requirements-app.txt    # Inference-only dependencies
├── setup_streamlit.bat     # Windows CPU environment setup
├── run_streamlit.bat       # Local application launcher
└── README.md
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Ali-Mo-Sheta/Waste-Classification-Management.git
cd Waste-Classification-Management
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows — Command Prompt**

```cmd
.venv\Scripts\activate.bat
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

For training (the application has a separate, lighter setup described below):

```bash
python -m pip install -r requirements-training.txt
```

For dataset analysis, preprocessing, and testing:

```bash
python -m pip install -r requirements.txt
```

The reported experiments used Ultralytics version 8.4.248.

---

## Running the Application

The Streamlit interface supports both trained waste detectors, real-time image inference, side-by-side comparisons, image upload or camera capture, class counts, bounding boxes, confidence scores, and recycling guidance. CPU-only inference is supported; no dataset download or retraining is needed.

### 1. Confirm the Checkpoints

The model weights are intentionally excluded from Git. Obtain the trusted trained artifacts from the project team and place them under `models/`:

| Model | Checkpoint Path | Training Image Size |
|---|---|---:|
| YOLOv8n (scratch) | `models/best.pt` | 416 |
| YOLOv12s (fine-tuned) | `models/yolo12s_512.pt` | 512 |

One or both checkpoints can be used. The app validates the six-class mapping before inference and only shows recorded checkpoint metrics when the file fingerprint matches the verified artifact.

### 2. Install and Launch (Windows, CPU)

Use Python 3.12 x64. From the repository root, run `setup_streamlit.bat` once to create an isolated `.venv-streamlit` environment and install CPU PyTorch, Ultralytics 8.4.248, and Streamlit. Then run `run_streamlit.bat` and open [http://127.0.0.1:8501](http://127.0.0.1:8501).

Manual PowerShell equivalent:

```powershell
py -3.12 -m venv .venv-streamlit
.\.venv-streamlit\Scripts\python.exe -m pip install --upgrade pip
.\.venv-streamlit\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv-streamlit\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv-streamlit\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

### 3. Application Workflow

1. Select a model or select both models to compare them on the same image.
2. Upload a JPG, PNG, or WEBP image, or use the camera.
3. Set confidence, inference size, and NMS IoU. The defaults are confidence 0.25, NMS IoU 0.40, and class-agnostic NMS enabled.
4. Run detection, review bounding boxes and class counts, and download the annotated PNG or detection CSV.
5. View recorded checkpoint validation metrics in the Model Performance tab.

Class-agnostic NMS may remove conflicting overlapping boxes but cannot correct a wrong class prediction; disabling it is useful when distinct objects overlap. Visual comparison on one image is not a benchmark. The checkpoint performance dashboard is separate from the independent evaluation results reported above.

### Python Inference Example

```python
from ultralytics import YOLO

model = YOLO("models/yolo12s_512.pt")
results = model.predict(
    source="image.jpg",
    imgsz=512,
    conf=0.25,
    iou=0.40,
    agnostic_nms=True,
    device="cpu",
    save=True,
)
results[0].show()
```

For implementation details, local verification, and application limitations, see the [Application Report](APPLICATION_REPORT.md).

---

## Model Training

### YOLOv8n — Training From Scratch

The baseline model can be trained using the existing training script.

```bash
python scripts/train_baseline.py --config configs/baseline.yaml
```

The experiment uses a randomly initialized architecture without pretrained weights.

### YOLOv12s — Fine-Tuning

The fine-tuning workflow is available in the following notebook:

[YOLOv12s Fine-Tuning Notebook](notebooks/YOLOv12s_Fine_Tuning.ipynb)

The notebook includes:

1. Environment configuration.
2. Repository acquisition.
3. Dataset preparation.
4. Model fine-tuning.
5. Validation resolution selection.
6. Final test evaluation.
7. Performance visualization.
8. Training curve analysis.
9. Sample selection.
10. Visual predictions.
11. Results export.

The notebook was designed for Kaggle with Internet access enabled and two Tesla T4 GPUs.

Running the training cell in a fresh session starts a new fine-tuning experiment.

### Reproducibility

The experiments use a fixed dataset split and random seed.

- **Random Seed:** 42
- **Manifest Fingerprint:** `adf0ee1bb4521554`
- **Ultralytics Version:** 8.4.248

The training notebook retrieves the dataset and baseline from the original pinned repository revision.

```text
bf32f73640155a507ed71d1a9af4b8917b772111
```

Exact numerical results may vary across hardware and software environments.

---

## Documentation

Additional technical documentation and experimental reports are available below.

| Document | Description |
|---|---|
| [Dataset Audit](DATASET_AUDIT.md) | Dataset inspection and quality analysis |
| [Project Audit](PROJECT_AUDIT.md) | Project auditing and engineering review |
| [Technical Decisions](TECHNICAL_DECISIONS.md) | Technical and architectural decisions |
| [Training Report](TRAINING_REPORT.md) | YOLOv8n baseline training experiment |
| [Application Report](APPLICATION_REPORT.md) | Streamlit application implementation |
| [Project Changelog](PROJECT_CHANGELOG.md) | Project development history |
| [EDA Report](reports/EDA_REPORT.md) | Exploratory data analysis |
| [Fine-Tuning Results](reports/yolo12s) | YOLOv12s experimental results |

### Running Tests

```bash
python -m pytest -q
```

---

## Limitations

- The dataset contains an imbalanced distribution of waste categories.
- Some images contain small, overlapping, or densely packed objects.
- Annotation disagreements may affect training and evaluation.
- The fine-tuned model requires greater computational resources than the baseline.
- Performance in uncontrolled real-world environments requires additional validation.
- The test split has been used across multiple experiments, which limits its independence for future model selection.

---

## Future Work

- Improve dataset quality and annotation consistency.
- Expand the dataset with challenging real-world waste images.
- Investigate alternative object detection architectures.
- Explore additional hyperparameter optimization strategies.
- Improve small-object detection performance.
- Integrate direct model selection into the Streamlit interface.
- Support side-by-side model comparisons within the application.
- Extend the application to real-time video detection.
- Investigate deployment on edge devices.

---

## References

1. Tian, Y., Ye, Q., and Doermann, D. (2025).
   [YOLOv12: Attention-Centric Real-Time Object Detectors](https://arxiv.org/abs/2502.12524).

2. Ultralytics.
   [YOLO Documentation](https://docs.ultralytics.com/).

3. Ultralytics.
   [YOLOv8 Model Documentation](https://docs.ultralytics.com/models/yolov8/).

4. Kaggle.
   [Garbage Detection Dataset](https://www.kaggle.com/datasets/viswaprakash1990/garbage-detection).

5. Streamlit.
   [Streamlit Documentation](https://docs.streamlit.io/).

6. MLflow.
   [MLflow Documentation](https://mlflow.org/docs/latest/).

---

## Contributors

| Contributor | GitHub |
|---|---|
| Ali | [Ali-Mo-Sheta](https://github.com/Ali-Mo-Sheta) |
| Eslam | [Eslam-Alrifay](https://github.com/Eslam-Alrifay) |
| Basil | [Basil Talaba](https://github.com/Eslam-Alrifay) |

## Supervisor

**Prof. Dr. Ahmed Elharby**

Computer Vision Course Project
