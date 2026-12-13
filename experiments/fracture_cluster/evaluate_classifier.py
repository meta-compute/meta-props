"""Evaluate a trained morphology classifier."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from fracture_representation.morphology_classifier import (
    MORPHOLOGY_LABELS,
    LabelledImageDataset,
    MorphologyClassifier,
    preferred_encoder,
    read_morphology_labels,
)


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "experiment_4_morphology"
LABEL_PATH = OUTPUT_DIR / "morphology_labels.csv"
IMAGES_DIR = ROOT / "images"


def main() -> dict:
    checkpoint_path = OUTPUT_DIR / "checkpoints" / "morphology_classifier_best.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError("Train classifier before evaluation")
    report = read_morphology_labels(LABEL_PATH)
    encoder, _ = preferred_encoder()
    model = MorphologyClassifier(
        encoder,
        feature_dim=int(encoder.num_features),
        freeze_encoder=True,
    )
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()

    rows = [
        row
        for row in report["rows"]
        if any((row.get(label) or "").strip() in {"0", "1"} for label in MORPHOLOGY_LABELS)
    ]
    loader = DataLoader(
        LabelledImageDataset(rows, IMAGES_DIR),
        batch_size=8,
        shuffle=False,
        num_workers=0,
    )

    y_true = []
    y_pred = []
    y_prob = []
    y_mask = []
    filenames = []
    row_offset = 0
    with torch.no_grad():
        for images, targets, valid_mask in loader:
            logits = model(images)
            probabilities = torch.sigmoid(logits)
            y_true.append(targets.numpy())
            y_pred.append((probabilities >= 0.5).numpy())
            y_prob.append(probabilities.numpy())
            y_mask.append(valid_mask.numpy())
            batch_rows = rows[row_offset:row_offset + int(images.shape[0])]
            filenames.extend(row["filename"] for row in batch_rows)
            row_offset += int(images.shape[0])

    true = __import__("numpy").vstack(y_true)
    pred = __import__("numpy").vstack(y_pred)
    prob = __import__("numpy").vstack(y_prob)
    mask = __import__("numpy").vstack(y_mask)

    metric_rows = []
    for index, label in enumerate(MORPHOLOGY_LABELS):
        usable = mask[:, index] == 1
        if not usable.any():
            continue
        y_t = true[usable, index]
        y_p = pred[usable, index]
        tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
        precision, recall, f1, support = precision_recall_fscore_support(
            y_t,
            y_p,
            average="binary",
            zero_division=0,
        )
        metric_rows.append({
            "label": label,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(support),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        })

    metrics_path = OUTPUT_DIR / "per_label_metrics.csv"
    fields = [
        "label",
        "precision",
        "recall",
        "f1",
        "support",
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
    ]
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(metric_rows)

    usable_true = []
    usable_pred = []
    per_label_f1 = []
    for index in range(len(MORPHOLOGY_LABELS)):
        usable = mask[:, index] == 1
        if not usable.any():
            continue
        y_t = true[usable, index]
        y_p = pred[usable, index]
        usable_true.extend(y_t.tolist())
        usable_pred.extend(y_p.tolist())
        per_label_f1.append(float(f1_score(y_t, y_p, average="binary", zero_division=0)))
    macro_f1 = float(__import__("numpy").mean(per_label_f1)) if per_label_f1 else 0.0
    micro_f1 = float(f1_score(usable_true, usable_pred, average="micro", zero_division=0))
    summary = {
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "per_label_metrics": str(metrics_path),
    }
    (OUTPUT_DIR / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
