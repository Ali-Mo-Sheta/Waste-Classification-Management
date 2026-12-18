# Model Architecture — YOLOv8n (Trained From Scratch)

## Mandatory Policy

This project uses **YOLOv8n ONLY**, initialized entirely from scratch:

- Architecture config: `yolov8n.yaml`
- Pretrained flag: `pretrained=False`
- Initialization: random weight initialization (`src/training/model.py`)
- No `yolov8n.pt`, no transfer learning, no pretrained backbone, no cross-experiment weight initialization, and no architecture/size comparisons.

Every independent experiment initializes a fresh network and records a SHA-256 `initial_weight_fingerprint` over the first parameter tensors to provide auditable proof of fresh random initialization.

## Architecture Overview

YOLOv8n is the nano single-stage anchor-free object detector from Ultralytics (~3.0M parameters, ~8.1–8.2 GFLOPs depending on input resolution):

1. **Backbone (CSPDarknet-style with C2f + SPPF)**
   - Strided convolutions downsample the input image across 5 stages (`P1`–`P5`).
   - `C2f` (Cross-Stage Partial with 2 convolutions and split bottlenecks) replaces C3 for richer gradient flow with low parameter cost.
   - `SPPF` (Spatial Pyramid Pooling – Fast) aggregates multi-scale context at `P5`.
2. **Neck (PAN-FPN)**
   - Top-down FPN + bottom-up PAN fuses multi-scale features at strides `8`, `16`, and `32` (`P3`, `P4`, `P5`), critical here because the median bounding-box area is ~2% of the image.
3. **Head (Decoupled Anchor-Free)**
   - Separate classification and bounding-box regression branches per scale.
   - Classification uses **BCEWithLogitsLoss**; box regression uses **CIoU + DFL (Distribution Focal Loss)**; positive assignment uses **Task-Aligned Assigner (TAL)**.
   - Configured for `nc=6` classes: `BIODEGRADABLE`, `CARDBOARD`, `GLASS`, `METAL`, `PAPER`, `PLASTIC`.

## Enforcement in Code

`src/training/model.py` enforces the policy via `assert_scratch_config(model_cfg, pretrained)`:
- Rejects any `.pt` or `.pth` path for new training runs.
- Rejects any config filename other than `yolov8n.yaml`.
- Rejects `pretrained != False`.

## Notes on Training From Scratch

Because no pretrained COCO features are loaded, YOLOv8n-from-scratch requires:
- Proper warmup (3–5 epochs) so early random gradients do not destabilize BatchNorm/CIoU.
- Sufficient epochs (80–100 epochs with patience early stopping) for backbone edge/texture filters to emerge.
- Careful regularization (mosaic, HSV jitter, mild MixUp, weight decay) to prevent overfitting on minority classes (`PAPER`, `CARDBOARD`, `PLASTIC`, `METAL`).
