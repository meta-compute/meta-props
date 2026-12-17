"""SimSiam adaptation of the existing TinyViT checkpoint."""

from __future__ import annotations

import csv
import json
import random
import shutil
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


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_tinyvit_encoder(
    checkpoint_path: Path = CHECKPOINT,
    device: str = "cpu",
) -> tuple[nn.Module, dict]:
    import timm

    checkpoint_path = Path(checkpoint_path)
    device = str(device)
    if device != "cpu" and not device.startswith("cuda"):
        raise ValueError(f"Unsupported device: {device}. Use 'cpu' or 'cuda'.")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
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


def load_training_image_paths(
    root: Path,
    split_manifest_path: Path | None = None,
) -> tuple[list[Path], dict[str, int]]:
    """Resolve only train image paths from the fixed parent-level split manifest."""
    root = Path(root)
    images_dir = root / "images"
    if not images_dir.is_dir():
        raise FileNotFoundError(images_dir)

    manifest_path = Path(split_manifest_path) if split_manifest_path else (
        root / "nanowire_style_jom_morphology" / "split_manifest.csv"
    )
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    counts = {"train": 0, "val": 0, "test": 0}
    seen_ids: set[str] = set()
    seen_filenames: set[str] = set()
    training_paths: list[Path] = []
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"sample_id", "filename", "split"}
        missing_columns = required - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"Split manifest missing required columns: {sorted(missing_columns)}"
            )
        for row in reader:
            sample_id = (row.get("sample_id") or "").strip()
            filename = (row.get("filename") or "").strip()
            split = (row.get("split") or "").strip()
            if not sample_id or not filename:
                raise ValueError("Blank sample_id or filename in split manifest")
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate sample_id in split manifest: {sample_id}")
            if filename in seen_filenames:
                raise ValueError(f"Duplicate filename in split manifest: {filename}")
            if split not in counts:
                raise ValueError(f"Unknown split {split!r} for {filename}")
            seen_ids.add(sample_id)
            seen_filenames.add(filename)
            counts[split] += 1
            if split == "train":
                image_path = images_dir / filename
                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"Training image not found: {image_path}"
                    )
                training_paths.append(image_path)

    return training_paths, counts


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
                transforms.RandomResizedCrop(
                    IMAGE_SIZE,
                    scale=(0.85, 1.0),
                    ratio=(0.9, 1.1),
                    interpolation=InterpolationMode.BILINEAR,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.15),
                transforms.RandomRotation(
                    degrees=5,
                    interpolation=InterpolationMode.BILINEAR,
                ),
                transforms.ColorJitter(
                    brightness=0.05,
                    contrast=0.05,
                ),
                transforms.RandomApply(
                    [
                        transforms.GaussianBlur(
                            kernel_size=3,
                            sigma=(0.1, 0.5),
                        )
                    ],
                    p=0.1,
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
    ax.set_title("SimSiam training loss")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def train_simsiam(
    root: Path,
    output_dir: Path,
    checkpoint_path: Path = CHECKPOINT,
    device: str | None = None,
    max_epochs: int = 50,
    batch_size: int = 8,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 5,
    snapshot_every: int = 5,
) -> dict:
    set_seeds(SEED)
    root = Path(root)
    output_dir = Path(output_dir)
    if max_epochs < 1:
        raise ValueError("max_epochs must be >= 1")
    if batch_size < 2:
        raise ValueError("batch_size must be >= 2 for batch normalization")
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("learning_rate must be positive and weight_decay non-negative")
    if warmup_epochs < 0 or warmup_epochs >= max_epochs:
        raise ValueError("warmup_epochs must be >= 0 and less than max_epochs")
    if snapshot_every < 1:
        raise ValueError("snapshot_every must be >= 1")

    split_manifest = (
        root / "nanowire_style_jom_morphology" / "split_manifest.csv"
    )
    image_paths, split_counts = load_training_image_paths(root, split_manifest)
    expected_counts = {"train": 138, "val": 20, "test": 40}
    if split_counts != expected_counts:
        raise ValueError(
            f"Expected fixed split counts {expected_counts}, got {split_counts}"
        )
    if len(image_paths) != expected_counts["train"]:
        raise RuntimeError("SSL training path count does not match train split")

    device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    encoder, encoder_info = build_tinyvit_encoder(checkpoint_path, device=device)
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
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
        pin_memory=device.startswith("cuda"),
    )
    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    config = {
        "experiment": "3_2_simsiam_inductive_retrain",
        "seed": SEED,
        "device": device,
        "n_train_images": len(image_paths),
        "split_counts": split_counts,
        "split_manifest": str(split_manifest),
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "max_epochs": max_epochs,
        "warmup_epochs": warmup_epochs,
        "scheduler": "linear_warmup_then_cosine",
        "snapshot_every_epochs": snapshot_every,
        "checkpoint_selection": "final_epoch; periodic snapshots retained",
        "source_checkpoint": str(checkpoint_path),
        "model_name": encoder_info["model_name"],
        "embedding_dim": int(encoder_info["embedding_dim"]),
        "projection_dim": 512,
        "prediction_dim": 512,
        "augmentations": [
            "RGB",
            "random resized crop scale 0.85-1.0, aspect ratio 0.9-1.1",
            "horizontal flip p=0.5",
            "vertical flip p=0.15",
            "rotation +/-5 degrees",
            "brightness 0.05",
            "contrast 0.05",
            "mild Gaussian blur kernel 3, p=0.1",
        ],
        "preprocessing": {
            "resize": [IMAGE_SIZE, IMAGE_SIZE],
            "normalize_mean": list(IMAGENET_MEAN),
            "normalize_std": list(IMAGENET_STD),
        },
        "labels_used": False,
        "cluster_ids_used_as_labels": False,
        "validation_or_test_used_for_ssl": False,
        "ema_target_used": False,
    }

    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(split_manifest, output_dir / "split_manifest.csv")
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    augmentation_dir = output_dir / "augmentation_examples"
    augmentation_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(7, 7))
    with Image.open(image_paths[0]) as source:
        first_image = source.convert("RGB")
    for axis in axes.ravel():
        view = dataset.view_transform(first_image)
        array = view.permute(1, 2, 0).cpu().numpy()
        mean = np.asarray(IMAGENET_MEAN)
        std = np.asarray(IMAGENET_STD)
        axis.imshow(np.clip(array * std + mean, 0.0, 1.0))
        axis.set_axis_off()
    figure.suptitle("Training augmentation examples")
    figure.tight_layout()
    figure.savefig(augmentation_dir / "train_views.png", dpi=140)
    plt.close(figure)

    history: list[dict] = []
    snapshot_epochs = set(range(snapshot_every, max_epochs + 1, snapshot_every))
    snapshot_epochs.update((0, max_epochs))
    snapshot_paths: dict[int, str] = {}

    def save_snapshot(epoch: int, train_loss: float | None) -> None:
        tag = f"epoch_{epoch:03d}"
        encoder_path = checkpoints_dir / f"{tag}_encoder.pth"
        full_path = checkpoints_dir / f"{tag}_simsiam.pth"
        payload = {
            "model_name": encoder_info["model_name"],
            "model_state_dict": network.encoder.state_dict(),
            "embedding_dim": int(encoder_info["embedding_dim"]),
            "feature": encoder_info["feature"],
            "epoch": epoch,
            "train_loss": train_loss,
            "source_checkpoint": str(checkpoint_path),
            "training_filenames": [path.name for path in image_paths],
            "labels_used": False,
            "cluster_ids_used_as_labels": False,
        }
        torch.save(payload, encoder_path)
        torch.save(
            {
                "model_name": encoder_info["model_name"],
                "simsiam_state_dict": network.state_dict(),
                "encoder_state_dict": network.encoder.state_dict(),
                "epoch": epoch,
                "train_loss": train_loss,
                "source_checkpoint": str(checkpoint_path),
                "config": config,
            },
            full_path,
        )
        snapshot_paths[epoch] = str(encoder_path)

    save_snapshot(0, None)

    def learning_rate_for_epoch(epoch: int) -> float:
        if warmup_epochs and epoch <= warmup_epochs:
            return learning_rate * epoch / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, max_epochs - warmup_epochs)
        return learning_rate * 0.5 * (1.0 + np.cos(np.pi * progress))

    for epoch in range(1, max_epochs + 1):
        current_lr = learning_rate_for_epoch(epoch)
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        network.train()
        running_loss = 0.0
        sample_count = 0
        gradient_norms: list[float] = []
        projection_stds: list[float] = []
        for view_one, view_two in loader:
            view_one = view_one.to(device, non_blocking=True)
            view_two = view_two.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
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
            gradients = [
                parameter.grad.detach().float().norm()
                for parameter in network.parameters()
                if parameter.grad is not None
            ]
            if gradients:
                gradient_norms.append(
                    float(torch.stack(gradients).norm().cpu())
                )
            optimizer.step()

            batch_size = int(view_one.shape[0])
            running_loss += float(loss.detach()) * batch_size
            sample_count += batch_size
            projections = torch.cat(
                (projections_one.detach(), projections_two.detach()),
                dim=0,
            )
            projection_stds.append(
                float(projections.float().std(dim=0, unbiased=False).mean().cpu())
            )

        train_loss = running_loss / max(1, sample_count)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "learning_rate": current_lr,
                "mean_gradient_norm": float(np.mean(gradient_norms)),
                "projection_std_mean": float(np.mean(projection_stds)),
            }
        )
        print(
            f"epoch {epoch}/{max_epochs} train_loss={train_loss:.6f} "
            f"lr={current_lr:.8f}",
            flush=True,
        )
        if epoch in snapshot_epochs:
            save_snapshot(epoch, train_loss)

    training_history_path = output_dir / "training_history.csv"
    with training_history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "epoch",
                "train_loss",
                "learning_rate",
                "mean_gradient_norm",
                "projection_std_mean",
            ],
        )
        writer.writeheader()
        writer.writerows(history)

    loss_curve_path = output_dir / "loss_curve.png"
    save_loss_curve(history, loss_curve_path)
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(
        [row["epoch"] for row in history],
        [row["learning_rate"] for row in history],
        marker="o",
    )
    axis.set_xlabel("epoch")
    axis.set_ylabel("learning rate")
    axis.set_title("SimSiam learning-rate schedule")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "learning_rate_curve.png", dpi=140)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(
        [row["epoch"] for row in history],
        [row["projection_std_mean"] for row in history],
        marker="o",
    )
    axis.set_xlabel("epoch")
    axis.set_ylabel("mean projection standard deviation")
    axis.set_title("SimSiam projection variance diagnostic")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "projection_std_curve.png", dpi=140)
    plt.close(fig)

    final_encoder_path = checkpoints_dir / "adapted_tinyvit_encoder.pth"
    full_checkpoint_path = checkpoints_dir / "simsiam_full.pth"
    final_snapshot = checkpoints_dir / f"epoch_{max_epochs:03d}_encoder.pth"
    final_full_snapshot = checkpoints_dir / f"epoch_{max_epochs:03d}_simsiam.pth"
    shutil.copy2(final_snapshot, final_encoder_path)
    shutil.copy2(final_full_snapshot, full_checkpoint_path)

    verify_encoder = build_tinyvit_encoder(
        final_encoder_path,
        device=device,
    )[0]
    saved_payload = torch.load(
        final_encoder_path,
        map_location=device,
        weights_only=True,
    )
    verify_encoder.load_state_dict(saved_payload["model_state_dict"], strict=True)
    if any(parameter.requires_grad is False for parameter in verify_encoder.parameters()):
        raise RuntimeError("Unexpected frozen parameter in reloaded encoder")

    summary = {
        "experiment": "3_2_simsiam_inductive_retrain",
        "training_completed_successfully": True,
        "n_train_images_used": len(image_paths),
        "split_counts": split_counts,
        "split_manifest": str(output_dir / "split_manifest.csv"),
        "device": device,
        "number_of_training_epochs": len(history),
        "final_training_loss": history[-1]["train_loss"],
        "final_checkpoint_path": str(final_encoder_path),
        "full_simsiam_checkpoint_path": str(full_checkpoint_path),
        "periodic_encoder_checkpoints": snapshot_paths,
        "training_history": str(training_history_path),
        "loss_curve": str(loss_curve_path),
        "learning_rate_curve": str(output_dir / "learning_rate_curve.png"),
        "projection_std_curve": str(output_dir / "projection_std_curve.png"),
        "augmentation_examples": str(augmentation_dir / "train_views.png"),
        "checkpoint_load_verified": True,
        "labels_used": False,
        "cluster_ids_used_as_labels": False,
        "validation_or_test_used_for_ssl": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"Number of training images used: {len(image_paths)}")
    print(f"Number of training epochs: {len(history)}")
    print(f"Final training loss: {float(history[-1]['train_loss']):.6f}")
    print(f"Final encoder checkpoint path: {final_encoder_path}")
    print("Whether training completed successfully: True")
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "simsiam_retrain"
    summary = train_simsiam(root, output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
