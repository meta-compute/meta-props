"""Predict morphology probabilities for every original JOM image."""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image

from fracture_representation.morphology_classifier import (
    MORPHOLOGY_LABELS,
    MorphologyClassifier,
    preferred_encoder,
)
from fracture_representation.model import eval_transform


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "experiment_4_morphology"
IMAGES_DIR = ROOT / "images"


class ImageDataset(Dataset):
    def __init__(self, filenames: list[str]):
        self.filenames = filenames
        self.transform = eval_transform()

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(IMAGES_DIR / self.filenames[index]) as source:
            image = source.convert("RGB")
        return self.transform(image)


def main() -> dict:
    checkpoint_path = OUTPUT_DIR / "checkpoints" / "morphology_classifier_best.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError("Train classifier before prediction")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    encoder, _ = preferred_encoder()
    model = MorphologyClassifier(
        encoder,
        feature_dim=int(encoder.num_features),
        freeze_encoder=True,
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()

    filenames = sorted(
        path.name
        for path in IMAGES_DIR.iterdir()
        if path.is_file() and not path.name.startswith(".")
    )
    loader = DataLoader(
        ImageDataset(filenames),
        batch_size=8,
        shuffle=False,
        num_workers=0,
    )

    fields = ["filename"]
    for label in MORPHOLOGY_LABELS:
        fields.extend([
            f"{label}_probability",
            f"{label}_predicted_presence",
            f"{label}_uncertainty",
        ])

    prediction_path = OUTPUT_DIR / "predictions_all_images.csv"
    with prediction_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        offset = 0
        with torch.no_grad():
            for images in loader:
                probabilities = torch.sigmoid(model(images))
                batch = probabilities.cpu().numpy()
                for probabilities_row in batch:
                    output = {"filename": filenames[offset]}
                    for index, label in enumerate(MORPHOLOGY_LABELS):
                        probability = float(probabilities_row[index])
                        output[f"{label}_probability"] = f"{probability:.6f}"
                        output[f"{label}_predicted_presence"] = int(probability >= 0.5)
                        output[f"{label}_uncertainty"] = f"{1.0 - abs(2.0 * probability - 1.0):.6f}"
                    writer.writerow(output)
                    offset += 1

    print(f"Predictions saved: {prediction_path}")
    print(f"Images: {len(filenames)}")
    return {"prediction_csv": str(prediction_path), "n_images": len(filenames)}


if __name__ == "__main__":
    main()
