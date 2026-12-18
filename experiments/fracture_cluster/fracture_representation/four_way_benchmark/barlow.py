"""Barlow Twins adaptation of final TinyViT stage on unlabelled JOM patches."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from fracture_representation.config import IMAGENET_MEAN, IMAGENET_STD
from fracture_representation.four_way_benchmark.extractor import TinyViTFeatureExtractor
from fracture_representation.four_way_benchmark.patches import iter_image_patches
from fracture_representation.mil_morphology import pick_device


class BarlowTwinsAugment:
    """Physically mild SEM augmentations (no aggressive crops/blur)."""

    def __init__(self, image_size: int = 224):
        self.base = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomApply(
                    [transforms.RandomRotation(degrees=(0, 0))],  # placeholder replaced below
                    p=0.0,
                ),
            ]
        )
        self.to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        self.jitter = transforms.ColorJitter(brightness=0.15, contrast=0.15)
        self.image_size = image_size

    def __call__(self, image: Image.Image) -> torch.Tensor:
        img = image.convert("RGB")
        if np.random.rand() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if np.random.rand() < 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
        k = int(np.random.choice([0, 1, 2, 3]))
        if k:
            img = img.rotate(90 * k, expand=False)
        if np.random.rand() < 0.5:
            img = self.jitter(img)
        return self.to_tensor(img)


class PatchPairDataset(Dataset):
    def __init__(self, patches: list[Image.Image], augment: BarlowTwinsAugment):
        self.patches = patches
        self.augment = augment

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, index: int):
        img = self.patches[index]
        return self.augment(img), self.augment(img)


class BarlowProjection(nn.Module):
    def __init__(self, input_dim: int, proj_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def barlow_twins_loss(z1: torch.Tensor, z2: torch.Tensor, lambda_param: float = 5e-3) -> torch.Tensor:
    z1 = (z1 - z1.mean(0)) / (z1.std(0) + 1e-6)
    z2 = (z2 - z2.mean(0)) / (z2.std(0) + 1e-6)
    n = z1.shape[0]
    c = (z1.T @ z2) / n
    on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
    off_diag = c.pow(2).sum() - torch.diagonal(c).pow(2).sum()
    return on_diag + lambda_param * off_diag


def collect_training_patches(
    image_paths: list[Path],
    patch_size: int,
    banner_mode: str,
    banner_bottom_px: int,
    dark_frac_threshold: float,
    max_patches: int | None = None,
) -> list[Image.Image]:
    patches: list[Image.Image] = []
    for path in image_paths:
        for patch, _ in iter_image_patches(
            Path(path),
            patch_size=patch_size,
            banner_mode=banner_mode,
            banner_bottom_px=banner_bottom_px,
            dark_frac_threshold=dark_frac_threshold,
        ):
            patches.append(patch.copy())
            if max_patches is not None and len(patches) >= max_patches:
                return patches
    return patches


def adapt_barlow_twins_fold(
    zenodo_checkpoint: Path,
    train_image_paths: list[Path],
    val_image_paths: list[Path],
    checkpoint_out: Path,
    cfg: dict,
) -> dict:
    """SSL on train patches only; held-out images excluded from adaptation.

    Uses GPU when available (cfg['ssl_device'] or pick_device()).
    """
    device = pick_device(cfg.get("ssl_device") or cfg.get("feature_device"))
    print(f"  barlow device: {device}", flush=True)
    if device.startswith("cuda"):
        print(f"  barlow gpu: {torch.cuda.get_device_name(0)}", flush=True)

    extractor = TinyViTFeatureExtractor(zenodo_checkpoint, device=device)
    info = extractor.load_checkpoint()
    unfreeze_report = extractor.unfreeze_final_stage()
    encoder = extractor.model
    assert encoder is not None

    train_patches = collect_training_patches(
        train_image_paths,
        patch_size=cfg["patch_size"],
        banner_mode=cfg["banner_mode"],
        banner_bottom_px=cfg["banner_bottom_px"],
        dark_frac_threshold=cfg["banner_dark_frac_threshold"],
    )
    if len(train_patches) < 4:
        raise RuntimeError("Too few training patches for Barlow Twins")

    # Hold out a small SSL validation subset from training patches only (not CV val images)
    rng = np.random.default_rng(cfg["seed"])
    order = rng.permutation(len(train_patches))
    n_ssl_val = max(4, int(0.1 * len(train_patches)))
    val_idx = set(order[:n_ssl_val].tolist())
    ssl_train = [train_patches[i] for i in range(len(train_patches)) if i not in val_idx]
    ssl_val = [train_patches[i] for i in val_idx]

    batch_size = int(cfg.get("barlow_batch_size", 8))
    if device.startswith("cuda"):
        batch_size = max(batch_size, int(cfg.get("ssl_batch_size_gpu", 16)))
    pin = device.startswith("cuda")
    augment = BarlowTwinsAugment(cfg["patch_size"])
    train_loader = DataLoader(
        PatchPairDataset(ssl_train, augment),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=pin,
        num_workers=0,
    )
    val_loader = DataLoader(
        PatchPairDataset(ssl_val, augment),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=pin,
        num_workers=0,
    )
    print(f"  barlow batch_size: {batch_size}  n_train_patches: {len(ssl_train)}", flush=True)

    projector = BarlowProjection(int(info["embedding_dim"]), cfg["barlow_proj_dim"]).to(device)
    params = [p for p in encoder.parameters() if p.requires_grad] + list(projector.parameters())
    optim = torch.optim.AdamW(params, lr=cfg["barlow_lr"], weight_decay=cfg["barlow_weight_decay"])

    best_val = float("inf")
    best_encoder = None
    stale = 0
    history = []

    for epoch in range(1, int(cfg["barlow_epochs"]) + 1):
        encoder.train()
        projector.train()
        # BatchNorm in stages that are frozen should stay eval
        for index, stage in enumerate(encoder.stages):
            if index != len(encoder.stages) - 1:
                stage.eval()
        train_losses = []
        for v1, v2 in train_loader:
            v1 = v1.to(device, non_blocking=pin)
            v2 = v2.to(device, non_blocking=pin)
            optim.zero_grad(set_to_none=True)
            z1 = projector(extractor.backbone_features(v1))
            z2 = projector(extractor.backbone_features(v2))
            loss = barlow_twins_loss(z1, z2, lambda_param=cfg["barlow_lambda"])
            loss.backward()
            optim.step()
            train_losses.append(float(loss.item()))

        encoder.eval()
        projector.eval()
        val_losses = []
        with torch.no_grad():
            for v1, v2 in val_loader:
                v1 = v1.to(device, non_blocking=pin)
                v2 = v2.to(device, non_blocking=pin)
                z1 = projector(extractor.backbone_features(v1))
                z2 = projector(extractor.backbone_features(v2))
                val_losses.append(
                    float(barlow_twins_loss(z1, z2, lambda_param=cfg["barlow_lambda"]).item())
                )
        tr = float(np.mean(train_losses)) if train_losses else float("nan")
        va = float(np.mean(val_losses)) if val_losses else float("nan")
        history.append({"epoch": epoch, "train_loss": tr, "val_ssl_loss": va})
        print(f"  barlow epoch {epoch}/{cfg['barlow_epochs']} train={tr:.4f} val={va:.4f}", flush=True)
        if va < best_val - 1e-6:
            best_val = va
            best_encoder = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= int(cfg["barlow_patience"]):
                break

    if best_encoder is None:
        best_encoder = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}

    checkpoint_out = Path(checkpoint_out)
    checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    # Encoder-only payload compatible with load_frozen_tinyvit (weights_only=True).
    torch.save(
        {
            "model_state_dict": best_encoder,
            "model_name": info["model_name"],
            "model_key": info.get("model_key", "tinyvit_21m"),
            "embedding_dim": int(info["embedding_dim"]),
            "source_checkpoint": str(zenodo_checkpoint),
            "feature": "forward_head(pre_logits=True); Barlow projection discarded",
            "epoch": int(len(history)),
            "train_loss": float(best_val),
        },
        checkpoint_out,
    )
    meta_path = checkpoint_out.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps(
            {
                "unfreeze_report": unfreeze_report,
                "best_val_ssl_loss": best_val,
                "history": history,
                "n_train_images_for_ssl": len(train_image_paths),
                "n_val_images_excluded": len(val_image_paths),
                "val_images_used_in_ssl": False,
                "train_image_filenames": [Path(p).name for p in train_image_paths],
                "excluded_val_filenames": [Path(p).name for p in val_image_paths],
                "projection_discarded": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "checkpoint": str(checkpoint_out),
        "meta_json": str(meta_path),
        "best_val_ssl_loss": best_val,
        "history": history,
        "n_train_patches": len(train_patches),
        "projection_discarded": True,
    }
