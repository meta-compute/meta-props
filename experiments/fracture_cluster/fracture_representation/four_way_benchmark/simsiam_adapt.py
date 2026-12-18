"""SimSiam adaptation of final TinyViT stage (same leakage rules as Barlow)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from fracture_representation.four_way_benchmark.barlow import (
    BarlowTwinsAugment,
    PatchPairDataset,
    collect_training_patches,
)
from fracture_representation.four_way_benchmark.extractor import TinyViTFeatureExtractor
from fracture_representation.mil_morphology import pick_device
from fracture_representation.simsiam import (
    PredictionHead,
    ProjectionHead,
    simsiam_loss,
)


def adapt_simsiam_fold(
    zenodo_checkpoint: Path,
    train_image_paths: list[Path],
    val_image_paths: list[Path],
    checkpoint_out: Path,
    cfg: dict,
) -> dict:
    """SimSiam SSL on train patches; val/test images excluded. GPU when available."""
    device = pick_device(cfg.get("ssl_device") or cfg.get("feature_device"))
    print(f"  simsiam device: {device}", flush=True)
    if device.startswith("cuda"):
        print(f"  simsiam gpu: {torch.cuda.get_device_name(0)}", flush=True)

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
        raise RuntimeError("Too few training patches for SimSiam")

    rng = np.random.default_rng(cfg["seed"])
    order = rng.permutation(len(train_patches))
    n_ssl_val = max(4, int(0.1 * len(train_patches)))
    val_idx = set(order[:n_ssl_val].tolist())
    ssl_train = [train_patches[i] for i in range(len(train_patches)) if i not in val_idx]
    ssl_val = [train_patches[i] for i in val_idx]

    batch_size = int(cfg.get("simsiam_batch_size", cfg.get("barlow_batch_size", 8)))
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
    print(f"  simsiam batch_size: {batch_size}  n_train_patches: {len(ssl_train)}", flush=True)

    feat_dim = int(info["embedding_dim"])
    proj_dim = int(cfg.get("simsiam_proj_dim", 512))
    projection = ProjectionHead(feat_dim, proj_dim).to(device)
    prediction = PredictionHead(proj_dim, proj_dim).to(device)

    params = (
        [p for p in encoder.parameters() if p.requires_grad]
        + list(projection.parameters())
        + list(prediction.parameters())
    )
    optim = torch.optim.AdamW(
        params,
        lr=float(cfg.get("simsiam_lr", cfg.get("barlow_lr", 1e-4))),
        weight_decay=float(cfg.get("simsiam_weight_decay", cfg.get("barlow_weight_decay", 1e-4))),
    )

    epochs = int(cfg.get("simsiam_epochs", cfg.get("barlow_epochs", 15)))
    patience = int(cfg.get("simsiam_patience", cfg.get("barlow_patience", 5)))
    best_val = float("inf")
    best_encoder = None
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        encoder.train()
        projection.train()
        prediction.train()
        for index, stage in enumerate(encoder.stages):
            if index != len(encoder.stages) - 1:
                stage.eval()
        train_losses = []
        for v1, v2 in train_loader:
            v1 = v1.to(device, non_blocking=pin)
            v2 = v2.to(device, non_blocking=pin)
            optim.zero_grad(set_to_none=True)
            f1 = extractor.backbone_features(v1)
            f2 = extractor.backbone_features(v2)
            z1 = projection(f1)
            z2 = projection(f2)
            p1 = prediction(z1)
            p2 = prediction(z2)
            loss = simsiam_loss(p1, z2, p2, z1)
            loss.backward()
            optim.step()
            train_losses.append(float(loss.item()))

        encoder.eval()
        projection.eval()
        prediction.eval()
        val_losses = []
        with torch.no_grad():
            for v1, v2 in val_loader:
                v1 = v1.to(device, non_blocking=pin)
                v2 = v2.to(device, non_blocking=pin)
                f1 = extractor.backbone_features(v1)
                f2 = extractor.backbone_features(v2)
                z1 = projection(f1)
                z2 = projection(f2)
                p1 = prediction(z1)
                p2 = prediction(z2)
                val_losses.append(float(simsiam_loss(p1, z2, p2, z1).item()))
        tr = float(np.mean(train_losses)) if train_losses else float("nan")
        va = float(np.mean(val_losses)) if val_losses else float("nan")
        history.append({"epoch": epoch, "train_loss": tr, "val_ssl_loss": va})
        print(f"  simsiam epoch {epoch}/{epochs} train={tr:.4f} val={va:.4f}", flush=True)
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
            "feature": "forward_head(pre_logits=True); SimSiam proj/pred discarded",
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
                "device": device,
                "batch_size": batch_size,
                "projection_prediction_discarded": True,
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
        "device": device,
        "projection_prediction_discarded": True,
    }
