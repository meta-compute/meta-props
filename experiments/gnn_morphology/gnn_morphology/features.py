"""Frozen TinyViT-21M headless feature extraction (CPU/CUDA)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .conditions import CONDITION_ORDER
from .tinyvit_loader import load_frozen_backbone
from .utils import ensure_dir, write_json


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

LABEL_TO_INDEX = {c: i for i, c in enumerate(CONDITION_ORDER)}


def _preprocess(path: Path, banner_top: int | None, input_size: int, crop_databar: bool):
    with Image.open(path) as im:
        im = im.convert("RGB")
        if crop_databar and banner_top is not None and 0 < banner_top < im.height:
            im = im.crop((0, 0, im.width, int(banner_top)))
        tfm = transforms.Compose(
            [
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        return tfm(im)


@torch.no_grad()
def extract_for_image(model, tensor: torch.Tensor, grid: tuple[int, int]):
    """Return node features [N,C], global embedding [C], spatial map [C,H,W]."""
    spatial = model.forward_features(tensor.unsqueeze(0))  # [1,C,h,w]
    # Bypass classification head entirely for morphology features.
    global_emb = model.forward_head(spatial, pre_logits=True).squeeze(0)  # [C]
    pooled = F.adaptive_avg_pool2d(spatial, grid)  # [1,C,gh,gw]
    nodes = pooled.squeeze(0).permute(1, 2, 0).reshape(-1, pooled.shape[1]).contiguous()
    return nodes.cpu(), global_emb.cpu(), spatial.squeeze(0).cpu()


def extract_selected_embeddings(
    selected_csv: Path,
    checkpoint: Path,
    out_dir: Path,
    device: str = "cpu",
    input_size: int = 224,
    grid: tuple[int, int] = (4, 4),
    crop_databar: bool = True,
    expected_channels: int = 576,
) -> dict[str, Any]:
    out_dir = ensure_dir(Path(out_dir))
    emb_dir = ensure_dir(out_dir / "per_image")
    cache_index = out_dir / "embeddings_index.csv"

    rows = list(csv.DictReader(Path(selected_csv).open(encoding="utf-8")))
    model = load_frozen_backbone(checkpoint, device=device)

    # Probe dimensions once
    probe = torch.zeros(1, 3, input_size, input_size, device=device)
    with torch.no_grad():
        spat = model.forward_features(probe)
    channels = int(spat.shape[1])
    if channels != expected_channels:
        raise RuntimeError(f"Unexpected TinyViT channels {channels}, expected {expected_channels}")

    index_rows = []
    for row in rows:
        image_id = row["image_id"]
        out_pt = emb_dir / f"{image_id}.pt"
        source = Path(row["source_path"])
        banner_top = int(float(row["banner_top"])) if row.get("banner_top") else None
        label = row["condition"]
        if label not in LABEL_TO_INDEX:
            raise ValueError(f"Unknown condition {label} for {image_id}")

        if out_pt.exists():
            payload = torch.load(out_pt, map_location="cpu", weights_only=False)
        else:
            tensor = _preprocess(source, banner_top, input_size, crop_databar).to(device)
            nodes, global_emb, spatial = extract_for_image(model, tensor, grid)
            payload = {
                "image_id": image_id,
                "filename": row["filename"],
                "source_path": str(source),
                "condition": label,
                "label_index": LABEL_TO_INDEX[label],
                "magnification": float(row["magnification"]) if row.get("magnification") else None,
                "um_per_px": float(row["um_per_px"]) if row.get("um_per_px") else None,
                "comparable_scale_key": row.get("comparable_scale_key"),
                "node_features": nodes,  # [16, C]
                "global_embedding": global_emb,  # [C]
                "spatial_shape": list(spatial.shape),
                "grid": list(grid),
                "feature_dim": int(nodes.shape[1]),
                "backbone": "tiny_vit_21m_224.in1k",
                "checkpoint": str(checkpoint),
                "head_bypassed": True,
                "frozen": True,
            }
            torch.save(payload, out_pt)

        index_rows.append(
            {
                "image_id": image_id,
                "filename": row["filename"],
                "condition": label,
                "label_index": LABEL_TO_INDEX[label],
                "embedding_path": str(out_pt.resolve()),
                "feature_dim": payload["feature_dim"],
                "n_nodes": int(payload["node_features"].shape[0]),
                "um_per_px": payload.get("um_per_px"),
                "magnification": payload.get("magnification"),
            }
        )

    from .utils import write_csv

    write_csv(cache_index, index_rows)
    meta = {
        "n_images": len(index_rows),
        "feature_dim": channels,
        "grid": list(grid),
        "device": device,
        "checkpoint": str(checkpoint),
        "head_bypassed": True,
        "note": "Node features are TinyViT spatial patches (not classifier logits).",
    }
    write_json(out_dir / "embeddings_meta.json", meta)
    return meta
