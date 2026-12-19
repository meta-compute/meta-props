"""Short supervised fine-tune of TinyViT final stage + multi-label head on JOM labels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from fracture_representation.four_way_benchmark.extractor import TinyViTFeatureExtractor
from fracture_representation.four_way_benchmark.patches import iter_image_patches
from fracture_representation.four_way_benchmark.supervised import (
    MultiLabelMLP,
    positive_weights_from_train,
)
from fracture_representation.mil_morphology import pick_device


class ImagePatchLabelDataset(Dataset):
    """One item = one labelled image; patches loaded on the fly."""

    def __init__(
        self,
        records_paths: list[Path],
        labels: np.ndarray,
        transform,
        patch_size: int,
        banner_mode: str,
        banner_bottom_px: int,
        dark_frac_threshold: float,
        max_patches: int = 8,
    ):
        self.paths = list(records_paths)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.transform = transform
        self.patch_size = patch_size
        self.banner_mode = banner_mode
        self.banner_bottom_px = banner_bottom_px
        self.dark_frac_threshold = dark_frac_threshold
        self.max_patches = max_patches

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = Path(self.paths[index])
        patches: list[Image.Image] = []
        for patch, _ in iter_image_patches(
            path,
            patch_size=self.patch_size,
            banner_mode=self.banner_mode,
            banner_bottom_px=self.banner_bottom_px,
            dark_frac_threshold=self.dark_frac_threshold,
        ):
            patches.append(patch)
            if len(patches) >= self.max_patches:
                break
        if not patches:
            raise RuntimeError(f"No patches for {path}")
        tensors = torch.stack([self.transform(p.convert("RGB")) for p in patches], dim=0)
        y = torch.from_numpy(self.labels[index])
        return tensors, y


def _collate_variable_patches(batch):
    # Keep as list — each image has its own patch tensor (P_i, 3, H, W)
    xs = [b[0] for b in batch]
    ys = torch.stack([b[1] for b in batch], dim=0)
    return xs, ys


def adapt_supervised_final_stage(
    zenodo_checkpoint: Path,
    train_paths: list[Path],
    train_labels: np.ndarray,
    val_paths: list[Path],
    val_labels: np.ndarray,
    checkpoint_out: Path,
    cfg: dict,
) -> dict:
    """Fine-tune stages[-1] + MLP head with weighted BCE; save adapted encoder."""
    device = pick_device(cfg.get("supervised_device") or cfg.get("feature_device"))
    print(f"  supervised-adapt device: {device}", flush=True)
    if device.startswith("cuda"):
        print(f"  supervised-adapt gpu: {torch.cuda.get_device_name(0)}", flush=True)

    extractor = TinyViTFeatureExtractor(zenodo_checkpoint, device=device)
    info = extractor.load_checkpoint()
    unfreeze_report = extractor.unfreeze_final_stage()
    encoder = extractor.model
    assert encoder is not None

    head = MultiLabelMLP(
        int(info["embedding_dim"]),
        n_labels=train_labels.shape[1],
        hidden=int(cfg.get("mlp_hidden", 128)),
        dropout=float(cfg.get("mlp_dropout", 0.3)),
    ).to(device)

    max_patches = int(cfg.get("supervised_adapt_max_patches", 8))
    train_ds = ImagePatchLabelDataset(
        train_paths,
        train_labels,
        extractor.transform,
        patch_size=cfg["patch_size"],
        banner_mode=cfg["banner_mode"],
        banner_bottom_px=cfg["banner_bottom_px"],
        dark_frac_threshold=cfg["banner_dark_frac_threshold"],
        max_patches=max_patches,
    )
    val_ds = ImagePatchLabelDataset(
        val_paths,
        val_labels,
        extractor.transform,
        patch_size=cfg["patch_size"],
        banner_mode=cfg["banner_mode"],
        banner_bottom_px=cfg["banner_bottom_px"],
        dark_frac_threshold=cfg["banner_dark_frac_threshold"],
        max_patches=max_patches,
    )
    bs = int(cfg.get("supervised_adapt_batch_size", 4))
    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        num_workers=0,
        collate_fn=_collate_variable_patches,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=bs,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_variable_patches,
    )

    pos_weight = positive_weights_from_train(train_labels).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    backbone_lr = float(cfg.get("supervised_adapt_backbone_lr", 1e-5))
    head_lr = float(cfg.get("supervised_adapt_head_lr", 1e-3))
    optim = torch.optim.AdamW(
        [
            {"params": [p for p in encoder.parameters() if p.requires_grad], "lr": backbone_lr},
            {"params": head.parameters(), "lr": head_lr},
        ],
        weight_decay=float(cfg.get("supervised_weight_decay", 1e-4)),
    )

    epochs = int(cfg.get("supervised_adapt_epochs", 15))
    patience = int(cfg.get("supervised_adapt_patience", 5))
    best_val = float("inf")
    best_encoder = None
    stale = 0
    history = []

    def _forward_batch(xs: list[torch.Tensor]) -> torch.Tensor:
        feats = []
        for x in xs:
            x = x.to(device)
            f = extractor.backbone_features(x).mean(dim=0)
            feats.append(f)
        return torch.stack(feats, dim=0)

    for epoch in range(1, epochs + 1):
        encoder.train()
        head.train()
        for index, stage in enumerate(encoder.stages):
            if index != len(encoder.stages) - 1:
                stage.eval()
        train_losses = []
        for xs, ys in train_loader:
            ys = ys.to(device)
            optim.zero_grad(set_to_none=True)
            emb = _forward_batch(xs)
            loss = criterion(head(emb), ys)
            loss.backward()
            optim.step()
            train_losses.append(float(loss.item()))

        encoder.eval()
        head.eval()
        val_losses = []
        with torch.no_grad():
            for xs, ys in val_loader:
                ys = ys.to(device)
                emb = _forward_batch(xs)
                val_losses.append(float(criterion(head(emb), ys).item()))
        tr = float(np.mean(train_losses)) if train_losses else float("nan")
        va = float(np.mean(val_losses)) if val_losses else float("nan")
        history.append({"epoch": epoch, "train_loss": tr, "val_loss": va})
        print(f"  supervised-adapt epoch {epoch}/{epochs} train={tr:.4f} val={va:.4f}", flush=True)
        if va < best_val - 1e-6:
            best_val = va
            best_encoder = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_encoder is None:
        best_encoder = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}

    checkpoint_out = Path(checkpoint_out)
    checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_encoder,
            "model_name": info["model_name"],
            "model_key": info.get("model_key", "tinyvit_21m"),
            "embedding_dim": int(info["embedding_dim"]),
            "source_checkpoint": str(zenodo_checkpoint),
            "feature": "forward_head(pre_logits=True); supervised head discarded after adapt",
            "epoch": int(len(history)),
            "train_loss": float(best_val),
        },
        checkpoint_out,
    )
    meta = {
        "unfreeze_report": unfreeze_report,
        "best_val_loss": best_val,
        "history": history,
        "n_train": len(train_paths),
        "n_val": len(val_paths),
        "device": device,
        "max_patches": max_patches,
        "pos_weight": pos_weight.detach().cpu().tolist(),
    }
    meta_path = checkpoint_out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "checkpoint": str(checkpoint_out),
        "meta_json": str(meta_path),
        "best_val_loss": best_val,
        "history": history,
        "device": device,
    }
