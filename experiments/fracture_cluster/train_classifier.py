"""Guarded morphology classifier training. Refuses to train before valid labels."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fracture_representation.morphology_classifier import (
    MORPHOLOGY_LABELS,
    LabelledImageDataset,
    MorphologyClassifier,
    preferred_encoder,
    read_morphology_labels,
    split_by_parent,
)


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "experiment_4_morphology"
LABEL_PATH = OUTPUT_DIR / "morphology_labels.csv"
IMAGES_DIR = ROOT / "images"


def masked_weighted_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    pos_weight: torch.Tensor,
) -> torch.Tensor:
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=pos_weight,
        reduction="none",
    )
    return (loss * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)


def main() -> dict:
    report = read_morphology_labels(LABEL_PATH)
    if report["labelled_image_count"] < 2:
        raise RuntimeError("Training refused: fewer than 2 manually labelled images")

    warnings = []
    pos_weight_values = []
    for label in MORPHOLOGY_LABELS:
        count = report["label_counts"][label]
        positive = count["positive"]
        negative = count["negative"]
        usable = count["usable"]
        if usable == 0 or positive == 0 or negative == 0:
            raise RuntimeError(
                f"Training refused: label '{label}' has no positive/negative usable examples"
            )
        if usable < 10:
            warnings.append(f"{label}: only {usable} usable examples")
        pos_weight_values.append(float(negative / positive))

    train_rows, val_rows = split_by_parent(
        report["rows"],
        val_fraction=0.2,
        seed=42,
    )
    if not val_rows:
        warnings.append("No separate validation set; parent split produced fewer than 2 groups")

    encoder, encoder_info = preferred_encoder()
    model = MorphologyClassifier(
        encoder,
        feature_dim=int(encoder_info["embedding_dim"]),
        freeze_encoder=True,
    )
    model.to("cpu")

    train_loader = DataLoader(
        LabelledImageDataset(train_rows, IMAGES_DIR),
        batch_size=8,
        shuffle=True,
        num_workers=0,
    )

    pos_weight = torch.tensor(pos_weight_values, dtype=torch.float32)
    trainable = [parameter for parameter in model.head.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=1e-4)

    max_epochs = 20
    patience = 4
    history = []
    best_loss = float("inf")
    stale = 0
    checkpoints = OUTPUT_DIR / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    best_path = checkpoints / "morphology_classifier_best.pth"

    for epoch in range(1, max_epochs + 1):
        model.train()
        running = 0.0
        count = 0
        for images, targets, valid_mask in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = masked_weighted_bce(logits, targets, valid_mask, pos_weight)
            loss.backward()
            optimizer.step()
            batch_count = int(images.shape[0])
            running += float(loss.detach()) * batch_count
            count += batch_count

        train_loss = running / max(1, count)
        row = {"epoch": epoch, "train_loss": train_loss}

        if val_rows:
            model.eval()
            val_loader = DataLoader(
                LabelledImageDataset(val_rows, IMAGES_DIR),
                batch_size=8,
                shuffle=False,
                num_workers=0,
            )
            val_running = 0.0
            val_count = 0
            with torch.no_grad():
                for images, targets, valid_mask in val_loader:
                    logits = model(images)
                    loss = masked_weighted_bce(logits, targets, valid_mask, pos_weight)
                    batch_count = int(images.shape[0])
                    val_running += float(loss) * batch_count
                    val_count += batch_count
            val_loss = val_running / max(1, val_count)
            row["val_loss"] = val_loss
            monitored = val_loss
        else:
            monitored = train_loss

        history.append(row)
        if monitored < best_loss:
            best_loss = monitored
            stale = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "encoder_source": encoder_info["source"],
                "encoder_checkpoint": encoder_info["checkpoint"],
                "feature_dim": int(encoder_info["embedding_dim"]),
                "labels": MORPHOLOGY_LABELS,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": row.get("val_loss"),
            }, best_path)
        else:
            stale += 1
            if stale >= patience:
                break

    history_path = OUTPUT_DIR / "training_history.csv"
    fields = ["epoch", "train_loss", "val_loss"]
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([
            {field: row.get(field, "") for field in fields}
            for row in history
        ])

    summary = {
        "training_completed": True,
        "n_labelled_images": report["labelled_image_count"],
        "n_train_images": len(train_rows),
        "n_validation_images": len(val_rows),
        "epochs": len(history),
        "encoder_source": encoder_info["source"],
        "warnings": warnings,
        "checkpoint": str(best_path),
    }
    (OUTPUT_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
