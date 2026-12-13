"""Morphology multi-label classification helpers."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from fracture_representation.config import (
    CHECKPOINT,
    EXPERIMENT_3_2_SIMSIAM,
)
from fracture_representation.model import eval_transform


MORPHOLOGY_LABELS = [
    "dimple_like",
    "faceted",
    "layered",
    "granular",
    "smooth",
    "rough",
    "uniform",
    "heterogeneous",
]


def masked_multilabel_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
    )
    denominator = valid_mask.sum().clamp_min(1.0)
    return (loss * valid_mask).sum() / denominator


def read_morphology_labels(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("morphology_labels.csv has no header")
        missing = [
            column
            for column in ("image_id", "filename", "parent_image", *MORPHOLOGY_LABELS)
            if column not in reader.fieldnames
        ]
        if missing:
            raise ValueError(f"morphology_labels.csv missing columns: {missing}")
        rows = list(reader)

    filenames = [row["filename"].strip() for row in rows]
    if len(filenames) != len(set(filenames)):
        raise ValueError("morphology_labels.csv contains duplicate filenames")

    label_counts = {}
    labelled_image_count = 0
    for label in MORPHOLOGY_LABELS:
        positive = 0
        negative = 0
        ignored = 0
        for row in rows:
            value = (row.get(label) or "").strip()
            if value == "1":
                positive += 1
            elif value == "0":
                negative += 1
            else:
                ignored += 1
        if positive + negative > 0:
            # Counted from usable labels below.
            pass
        label_counts[label] = {
            "positive": positive,
            "negative": negative,
            "ignored": ignored,
            "usable": positive + negative,
        }
    for row in rows:
        if any((row.get(label) or "").strip() in {"0", "1"} for label in MORPHOLOGY_LABELS):
            labelled_image_count += 1

    return {
        "row_count": len(rows),
        "labelled_image_count": labelled_image_count,
        "label_counts": label_counts,
        "rows": rows,
    }


def split_by_parent(
    rows: list[dict],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    parents = sorted({row["parent_image"].strip() for row in rows if row["parent_image"].strip()})
    if not parents:
        return [], []
    rng = random.Random(seed)
    rng.shuffle(parents)

    if len(parents) == 1:
        train = [row for row in rows if row["parent_image"].strip() == parents[0]]
        return train, []

    val_count = max(1, int(round(len(parents) * val_fraction)))
    val_count = min(val_count, len(parents) - 1)
    val_parents = set(parents[:val_count])
    train = [row for row in rows if row["parent_image"].strip() not in val_parents]
    val = [row for row in rows if row["parent_image"].strip() in val_parents]
    return train, val


class MorphologyClassifier(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        feature_dim: int,
        label_count: int = len(MORPHOLOGY_LABELS),
        freeze_encoder: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(not freeze_encoder)
        self.head = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(256, label_count),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        spatial = self.encoder.forward_features(images)
        features = self.encoder.forward_head(spatial, pre_logits=True)
        return self.head(features)


def preferred_encoder() -> tuple[nn.Module, dict]:
    import timm

    adapted_dir = EXPERIMENT_3_2_SIMSIAM
    summary_path = adapted_dir / "summary.json"
    adapted_path = adapted_dir / "checkpoints" / "adapted_tinyvit_encoder.pth"
    if summary_path.is_file():
        summary = __import__("json").loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("training_completed_successfully") is True and adapted_path.is_file():
            payload = torch.load(adapted_path, map_location="cpu", weights_only=True)
            model_name = payload.get("model_name")
            state = payload.get("model_state_dict")
            if model_name != "tiny_vit_21m_224.in1k" or not isinstance(state, dict):
                raise ValueError("Adapted encoder checkpoint has invalid model metadata")
            encoder = timm.create_model(model_name, pretrained=False, num_classes=3)
            encoder.load_state_dict(state, strict=True)
            encoder.to("cpu")
            return encoder, {
                "source": "simsiam_adapted",
                "checkpoint": str(adapted_path),
                "model_name": model_name,
                "embedding_dim": int(payload["embedding_dim"]),
            }

    from fracture_representation.model import load_frozen_tinyvit

    encoder, info = load_frozen_tinyvit(CHECKPOINT, device="cpu")
    info["source"] = "zenodo_original"
    return encoder, info


class LabelledImageDataset(Dataset):
    def __init__(self, rows: list[dict], images_dir: Path, transform=None):
        self.rows = rows
        self.images_dir = Path(images_dir)
        self.transform = transform or eval_transform()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        from PIL import Image

        filename = row["filename"].strip()
        with Image.open(self.images_dir / filename) as source:
            image = source.convert("RGB")
        tensor = self.transform(image)
        targets = []
        mask = []
        for label in MORPHOLOGY_LABELS:
            value = (row.get(label) or "").strip()
            if value in {"0", "1"}:
                targets.append(float(value))
                mask.append(1.0)
            else:
                targets.append(0.0)
                mask.append(0.0)
        return tensor, torch.tensor(targets), torch.tensor(mask)
