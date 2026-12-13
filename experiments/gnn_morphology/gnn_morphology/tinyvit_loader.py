"""Read-only TinyViT-21M loader for later feature extraction.

Does not modify the source checkpoint. Training is not invoked from the audit stage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def describe_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    import torch

    path = Path(checkpoint_path)
    info: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else None,
    }
    if not path.exists():
        info["error"] = "checkpoint_missing"
        return info

    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        info["format"] = type(obj).__name__
        return info

    info["format"] = "dict"
    for key in (
        "model_name",
        "experiment",
        "epoch",
        "val_macro_f1",
        "val_accuracy",
        "class_to_idx",
    ):
        if key in obj:
            info[key] = obj[key]
    sd = obj.get("model_state_dict") or obj.get("state_dict")
    info["n_state_dict_keys"] = len(sd) if isinstance(sd, dict) else None
    info["has_classification_head"] = bool(
        isinstance(sd, dict) and any(k.startswith("head.fc") for k in sd)
    )
    info["usage"] = (
        "Load tiny_vit_21m_224.in1k via timm, apply state_dict, freeze parameters, "
        "call forward_features for spatial maps, bypass head for GNN node features."
    )
    return info


def load_frozen_backbone(checkpoint_path: Path, device: str = "cpu"):
    """Create a frozen TinyViT-21M backbone with the experiment checkpoint weights."""
    import timm
    import torch

    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(path)

    model = timm.create_model("tiny_vit_21m_224.in1k", pretrained=False, num_classes=3)
    obj = torch.load(path, map_location="cpu", weights_only=False)
    state = obj["model_state_dict"] if isinstance(obj, dict) and "model_state_dict" in obj else obj
    model.load_state_dict(state, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model.to(device)
