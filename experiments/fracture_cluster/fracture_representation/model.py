"""Load the fine-tuned TinyViT and read pre-classifier embeddings.

Checkpoint (inspected): tiny_vit_21m_224.in1k, head.fc (3, 576).
Load path from the fine-tune notebook:
  timm.create_model(model_name, pretrained=False, num_classes=3)
  load_state_dict(checkpoint["model_state_dict"])
Eval preprocessing from that notebook: RGB, bilinear 224, ImageNet mean/std.
Train flips are left off. They were not used when the checkpoint was chosen.
"""

from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from fracture_representation.config import (
    BATCH_SIZE,
    CHECKPOINT,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from fracture_representation.data import ImageRecord


def eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_frozen_tinyvit(checkpoint_path: Path = CHECKPOINT, device: str = "cpu"):
    """Build the training architecture and load weights. Does not train."""
    import timm

    device = str(device)
    if device != "cpu" and not device.startswith("cuda"):
        raise ValueError(f"Unsupported device: {device}. Use 'cpu' or 'cuda'.")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint has no model_state_dict")
    state = checkpoint["model_state_dict"]
    model_name = checkpoint.get("model_name")
    if model_name != "tiny_vit_21m_224.in1k":
        raise ValueError(f"Unexpected model_name: {model_name}")
    if "head.fc.weight" not in state:
        raise ValueError("Checkpoint has no head.fc.weight")
    num_classes = int(state["head.fc.weight"].shape[0])

    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"State dict mismatch: missing={incompatible.missing_keys} "
            f"unexpected={incompatible.unexpected_keys}"
        )

    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.to(device)

    info = {
        "checkpoint": str(checkpoint_path),
        "model_name": model_name,
        "model_key": checkpoint.get("model_key"),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "num_classes_in_checkpoint_head": num_classes,
        "embedding_dim": int(model.num_features),
        "feature": "forward_head(pre_logits=True) after forward_features; head.fc is not applied",
        "pretrained_imagenet_weights_loaded": False,
        "weights_updated": False,
        "device": device,
    }
    return model, info


def open_tensor(image_path: Path, transform) -> torch.Tensor:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    return transform(image)


def embed_batch(model, tensors: list[torch.Tensor]) -> np.ndarray:
    batch = torch.stack(tensors, dim=0)
    with torch.no_grad():
        spatial = model.forward_features(batch)
        embedding = model.forward_head(spatial, pre_logits=True)
    array = embedding.detach().cpu().numpy().astype(np.float32)
    if array.ndim != 2:
        raise RuntimeError(f"Expected (N, D) embeddings, got {array.shape}")
    return array


def l2_normalize(embeddings: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return (embeddings / np.maximum(norms, eps)).astype(np.float32)


def _verify_not_logits(model, tensor: torch.Tensor, embedding: np.ndarray, info: dict) -> dict:
    with torch.no_grad():
        logits = model(tensor.unsqueeze(0))
    logit_dim = int(logits.shape[-1])
    feature_dim = int(embedding.shape[-1])
    if feature_dim != info["embedding_dim"]:
        raise RuntimeError(
            f"Embedding dim {feature_dim} != model.num_features {info['embedding_dim']}"
        )
    if feature_dim == logit_dim:
        raise RuntimeError("Embedding width matches the classifier output; refusing to save logits")
    return {
        "checked_one_image": True,
        "pre_logits_dim": feature_dim,
        "classifier_output_dim": logit_dim,
        "saved_classifier_outputs": False,
    }


def _fail(record: ImageRecord, reason: str, exc: Exception, with_trace: bool = False) -> dict:
    row = {
        "filename": record.filename,
        "metadata_row": record.metadata_row,
        "reason": reason,
        "error": f"{type(exc).__name__}: {exc}",
    }
    if with_trace:
        row["traceback"] = traceback.format_exc(limit=3)
    return row


def extract_embeddings(model, records: list[ImageRecord], model_info: dict, batch_size: int = BATCH_SIZE):
    """One pre-logit embedding per image. Failed files are returned, not raised."""
    torch.set_grad_enabled(False)
    transform = eval_transform()
    weight_before = float(model.head.fc.weight.detach().abs().sum().cpu())
    kept: list[ImageRecord] = []
    chunks: list[np.ndarray] = []
    failed: list[dict] = []
    feature_check = None

    cursor = 0
    while cursor < len(records):
        batch_records = records[cursor : cursor + batch_size]
        cursor += batch_size
        tensors = []
        loaded = []
        for record in batch_records:
            try:
                tensors.append(open_tensor(record.image_path, transform))
                loaded.append(record)
            except Exception as exc:
                failed.append(_fail(record, "load_failed", exc))

        if not tensors:
            continue
        try:
            embeddings = embed_batch(model, tensors)
        except Exception:
            for record, tensor in zip(loaded, tensors):
                try:
                    single = embed_batch(model, [tensor])
                except Exception as exc:
                    failed.append(_fail(record, "forward_failed", exc, with_trace=True))
                    continue
                if feature_check is None:
                    feature_check = _verify_not_logits(model, tensor, single[0], model_info)
                chunks.append(single)
                kept.append(record)
            print(f"embedded {len(kept)} / {len(records)}", flush=True)
            continue

        if embeddings.shape[0] != len(loaded):
            raise RuntimeError("Batch embedding count does not match images")
        if feature_check is None:
            feature_check = _verify_not_logits(model, tensors[0], embeddings[0], model_info)
        if not np.isfinite(embeddings).all():
            for record, vector in zip(loaded, embeddings):
                if np.isfinite(vector).all():
                    chunks.append(vector.reshape(1, -1))
                    kept.append(record)
                else:
                    failed.append(
                        {
                            "filename": record.filename,
                            "metadata_row": record.metadata_row,
                            "reason": "non_finite_embedding",
                        }
                    )
        else:
            chunks.append(embeddings)
            kept.extend(loaded)
        print(f"embedded {len(kept)} / {len(records)}", flush=True)

    if not chunks:
        raise RuntimeError("No embeddings extracted")

    raw = np.concatenate(chunks, axis=0).astype(np.float32)
    weight_after = float(model.head.fc.weight.detach().abs().sum().cpu())
    if weight_before != weight_after:
        raise RuntimeError("Classifier weights changed during extraction")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("A parameter was left trainable")
    return raw, kept, failed, feature_check
