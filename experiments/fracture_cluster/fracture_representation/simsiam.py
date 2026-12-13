"""CPU SimSiam adaptation of the existing TinyViT checkpoint."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from fracture_representation.config import (
    CHECKPOINT,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SEED,
)
from fracture_representation.data import load_inventory


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_tinyvit_encoder(
    checkpoint_path: Path = CHECKPOINT,
    device: str = "cpu",
) -> tuple[nn.Module, dict]:
    import timm

    checkpoint_path = Path(checkpoint_path)
    if device != "cpu":
        raise ValueError("SimSiam experiment is limited to CPU")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint has no model_state_dict")
    state = checkpoint["model_state_dict"]
    model_name = checkpoint.get("model_name")
    if model_name != "tiny_vit_21m_224.in1k":
        raise ValueError(f"Unexpected model_name: {model_name}")
    if "head.fc.weight" not in state:
        raise ValueError("Checkpoint has no head.fc.weight")

    num_classes = int(state["head.fc.weight"].shape[0])
    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=num_classes,
    )
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"State dict mismatch: missing={incompatible.missing_keys} "
            f"unexpected={incompatible.unexpected_keys}"
        )
    model.train()
    model.to(device)

    info = {
        "checkpoint": str(checkpoint_path),
        "model_name": model_name,
        "model_key": checkpoint.get("model_key"),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "num_classes_in_checkpoint_head": num_classes,
        "embedding_dim": int(model.num_features),
        "feature": "forward_head(pre_logits=True)",
    }
    return model, info


def backbone_features(encoder: nn.Module, images: torch.Tensor) -> torch.Tensor:
    spatial = encoder.forward_features(images)
    return encoder.forward_head(spatial, pre_logits=True)


class ProjectionHead(nn.Module):
    def __init__(self, feature_dim: int, projection_dim: int):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(feature_dim, projection_dim),
            nn.BatchNorm1d(projection_dim),
            nn.ReLU(inplace=True),
            nn.Linear(projection_dim, projection_dim),
            nn.BatchNorm1d(projection_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.model(features)


class PredictionHead(nn.Module):
    def __init__(self, projection_dim: int, prediction_dim: int):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(projection_dim, projection_dim),
            nn.BatchNorm1d(projection_dim),
            nn.ReLU(inplace=True),
            nn.Linear(projection_dim, prediction_dim),
        )

    def forward(self, projections: torch.Tensor) -> torch.Tensor:
        return self.model(projections)


class SimSiam(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        feature_dim: int,
        projection_dim: int = 512,
        prediction_dim: int = 512,
    ):
        super().__init__()
        self.encoder = encoder
        self.feature_dim = feature_dim
        self.projection = ProjectionHead(feature_dim, projection_dim)
        self.prediction = PredictionHead(projection_dim, prediction_dim)

    def forward_heads(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if features.ndim == 4:
            features = torch.nn.functional.adaptive_avg_pool2d(features, 1).flatten(1)
        elif features.ndim != 2:
            raise ValueError(f"Expected 2D or 4D features, got {tuple(features.shape)}")
        if features.shape[1] != self.feature_dim:
            raise RuntimeError(
                f"Feature width {features.shape[1]} != configured {self.feature_dim}"
            )
        projections = self.projection(features)
        predictions = self.prediction(projections)
        return projections, predictions

    def forward(self, view_one: torch.Tensor, view_two: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features_one = backbone_features(self.encoder, view_one)
        features_two = backbone_features(self.encoder, view_two)
        projections_one, predictions_one = self.forward_heads(features_one)
        projections_two, predictions_two = self.forward_heads(features_two)
        return projections_one, predictions_one, projections_two, predictions_two


def negative_cosine_similarity(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -torch.nn.functional.cosine_similarity(
        prediction,
        target.detach(),
        dim=-1,
    ).mean()


def simsiam_loss(
    prediction_one: torch.Tensor,
    projection_two: torch.Tensor,
    prediction_two: torch.Tensor,
    projection_one: torch.Tensor,
) -> torch.Tensor:
    return 0.5 * (
        negative_cosine_similarity(prediction_one, projection_two)
        + negative_cosine_similarity(prediction_two, projection_one)
    )


class JOMAugmentedDataset(Dataset):
    def __init__(self, image_paths: list[Path]):
        self.image_paths = image_paths
        self.view_transform = transforms.Compose(
            [
                transforms.Resize(
                    (IMAGE_SIZE, IMAGE_SIZE),
                    interpolation=InterpolationMode.BILINEAR,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(
                    degrees=2,
                    interpolation=InterpolationMode.BILINEAR,
                ),
                transforms.ColorJitter(
                    brightness=0.05,
                    contrast=0.05,
                ),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.image_paths[index]) as source:
            image = source.convert("RGB")
        view_one = self.view_transform(image)
        view_two = self.view_transform(image)
        if torch.rand(1).item() < 0.15:
            view_one = view_one + 0.01 * torch.randn_like(view_one)
        if torch.rand(1).item() < 0.15:
            view_two = view_two + 0.01 * torch.randn_like(view_two)
        return view_one, view_two


def save_loss_curve(history: list[dict], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        [row["epoch"] for row in history],
        [row["train_loss"] for row in history],
        marker="o",
        linewidth=1.5,
    )
    ax.set_xlabel("epoch")
    ax.set_ylabel("SimSiam loss")
    ax.set_title("CPU SimSiam training loss")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def train_simsiam(
    root: Path,
    output_dir: Path,
    checkpoint_path: Path = CHECKPOINT,
) -> dict:
    set_seeds(SEED)
    records, duplicates, missing, unlisted = load_inventory(
        root / "metadata.csv",
        root / "images",
    )
    if not records:
        raise RuntimeError("No original JOM images found")

    image_paths = [record.image_path for record in records]
    encoder, encoder_info = build_tinyvit_encoder(checkpoint_path, device="cpu")
    network = SimSiam(
        encoder=encoder,
        feature_dim=int(encoder_info["embedding_dim"]),
        projection_dim=512,
        prediction_dim=512,
    )
    network.train()

    dataset = JOMAugmentedDataset(image_paths)
    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )
    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=1e-4,
        weight_decay=1e-4,
    )

    max_epochs = 4
    patience = 2
    best_loss = float("inf")
    stale_epochs = 0
    history: list[dict] = []

    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    best_encoder_path = checkpoints_dir / "adapted_tinyvit_encoder.pth"
    full_checkpoint_path = checkpoints_dir / "simsiam_full.pth"

    for epoch in range(1, max_epochs + 1):
        running_loss = 0.0
        sample_count = 0
        optimizer.zero_grad(set_to_none=True)
        for view_one, view_two in loader:
            projections_one, predictions_one, projections_two, predictions_two = network(
                view_one,
                view_two,
            )
            loss = simsiam_loss(
                predictions_one,
                projections_two,
                predictions_two,
                projections_one,
            )
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            batch_size = int(view_one.shape[0])
            running_loss += float(loss.detach()) * batch_size
            sample_count += batch_size

        train_loss = running_loss / max(1, sample_count)
        history.append({"epoch": epoch, "train_loss": f"{train_loss:.8f}"})
        print(f"epoch {epoch}/{max_epochs} train_loss={train_loss:.6f}", flush=True)

        if train_loss < best_loss:
            best_loss = train_loss
            stale_epochs = 0
            torch.save(
                {
                    "model_name": encoder_info["model_name"],
                    "model_state_dict": network.encoder.state_dict(),
                    "embedding_dim": int(encoder_info["embedding_dim"]),
                    "feature": encoder_info["feature"],
                    "epoch": epoch,
                    "train_loss": best_loss,
                    "source_checkpoint": str(checkpoint_path),
                },
                best_encoder_path,
            )
            torch.save(
                {
                    "model_name": encoder_info["model_name"],
                    "simsiam_state_dict": network.state_dict(),
                    "encoder_state_dict": network.encoder.state_dict(),
                    "embedding_dim": int(encoder_info["embedding_dim"]),
                    "epoch": epoch,
                    "train_loss": best_loss,
                    "source_checkpoint": str(checkpoint_path),
                },
                full_checkpoint_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    training_history_path = output_dir / "training_history.csv"
    with training_history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss"])
        writer.writeheader()
        writer.writerows(history)

    loss_curve_path = output_dir / "loss_curve.png"
    save_loss_curve(
        [
            {"epoch": int(row["epoch"]), "train_loss": float(row["train_loss"])}
            for row in history
        ],
        loss_curve_path,
    )

    config = {
        "experiment": "3_2_simsiam",
        "seed": SEED,
        "device": "cpu",
        "n_original_images_used": len(records),
        "batch_size": 8,
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "max_epochs": max_epochs,
        "early_stopping_patience": patience,
        "source_checkpoint": str(checkpoint_path),
        "model_name": encoder_info["model_name"],
        "embedding_dim": int(encoder_info["embedding_dim"]),
        "projection_dim": 512,
        "prediction_dim": 512,
        "augmentations": [
            "RGB",
            "bilinear resize to 224",
            "horizontal flip",
            "rotation +/-2 degrees",
            "brightness 0.05",
            "contrast 0.05",
            "optional mild Gaussian noise 0.01",
        ],
        "preprocessing": {
            "normalize_mean": list(IMAGENET_MEAN),
            "normalize_std": list(IMAGENET_STD),
        },
        "labels_used": [],
        "cluster_ids_used_as_labels": False,
        "validation_split_used": False,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    first_image = records[0].image_path
    verify_encoder = build_tinyvit_encoder(checkpoint_path, device="cpu")[0]
    saved_payload = torch.load(
        best_encoder_path,
        map_location="cpu",
        weights_only=True,
    )
    verify_encoder.load_state_dict(saved_payload["model_state_dict"], strict=True)
    eval_transform = transforms.Compose(
        [
            transforms.Resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    verify_encoder.eval()
    with Image.open(first_image) as source:
        tensor = eval_transform(source.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        embedding = backbone_features(verify_encoder, tensor)
    if tuple(embedding.shape) != (1, int(encoder_info["embedding_dim"])):
        raise RuntimeError(f"Unexpected independent embedding shape: {embedding.shape}")

    summary = {
        "experiment": "3_2_simsiam",
        "training_completed_successfully": True,
        "n_original_images_used": len(records),
        "n_duplicate_metadata_filenames_skipped": len(duplicates),
        "n_missing_metadata_files_skipped": len(missing),
        "n_unlisted_image_files_skipped": len(unlisted),
        "number_of_training_epochs": len(history),
        "final_training_loss": float(history[-1]["train_loss"]),
        "best_training_loss": best_loss,
        "best_checkpoint_path": str(best_encoder_path),
        "full_simsiam_checkpoint_path": str(full_checkpoint_path),
        "training_history": str(training_history_path),
        "loss_curve": str(loss_curve_path),
        "independent_encoder_load_verified": True,
        "verification_embedding_shape": list(embedding.shape),
        "verification_image": str(first_image),
        "labels_used": False,
        "cluster_ids_used_as_labels": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"Number of original images used: {len(records)}")
    print(f"Number of training epochs: {len(history)}")
    print(f"Final training loss: {float(history[-1]['train_loss']):.6f}")
    print(f"Best checkpoint path: {best_encoder_path}")
    print("Whether training completed successfully: True")
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "outputs" / "experiment_3_2_simsiam"
    summary = train_simsiam(root, output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
