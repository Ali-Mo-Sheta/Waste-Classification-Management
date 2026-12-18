"""Minimal strict YOLOv8n-from-scratch model initializer.

Enforces:
- Architecture MUST be yolov8n.yaml
- pretrained MUST be False
- Checkpoint paths (.pt/.pth) are rejected
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

ALLOWED_MODEL_CFG = "yolov8n.yaml"


def assert_scratch_config(model_cfg: str, pretrained: bool) -> None:
    cfg_name = Path(str(model_cfg)).name.lower()
    if cfg_name.endswith((".pt", ".pth")):
        raise ValueError(
            f"Forbidden checkpoint '{model_cfg}'. "
            f"Training MUST initialize from '{ALLOWED_MODEL_CFG}' with pretrained=False."
        )
    if cfg_name != ALLOWED_MODEL_CFG:
        raise ValueError(
            f"Forbidden model config '{model_cfg}'. Only '{ALLOWED_MODEL_CFG}' is allowed."
        )
    if pretrained is not False:
        raise ValueError("pretrained MUST be False. Transfer learning is forbidden.")


def compute_weight_fingerprint(model: Any) -> str:
    """Short SHA-256 fingerprint of initial parameters to audit random initialization."""
    import torch

    hasher = hashlib.sha256()
    torch_model = getattr(model, "model", model)
    with torch.no_grad():
        for name, param in list(torch_model.named_parameters())[:5]:
            hasher.update(name.encode("utf-8"))
            hasher.update(param.detach().cpu().numpy().tobytes()[:4096])
    return hasher.hexdigest()[:16]


def build_yolov8n_from_scratch(
    model_cfg: str = ALLOWED_MODEL_CFG,
    pretrained: bool = False,
) -> tuple[Any, dict[str, Any]]:
    assert_scratch_config(model_cfg, pretrained)
    from ultralytics import YOLO

    model = YOLO(model_cfg)
    torch_model = model.model
    total_params = sum(p.numel() for p in torch_model.parameters())
    trainable_params = sum(p.numel() for p in torch_model.parameters() if p.requires_grad)
    info = {
        "model_cfg": ALLOWED_MODEL_CFG,
        "pretrained": False,
        "initialization_method": "random_from_yaml",
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "initial_weight_fingerprint": compute_weight_fingerprint(model),
    }
    return model, info
