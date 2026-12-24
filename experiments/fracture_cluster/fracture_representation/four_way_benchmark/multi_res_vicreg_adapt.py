"""Multi-resolution VICReg adaptation (cross-scale views of the same patch).

Inspired by self-supervised multi-resolution SEM morphology learning:
each patch yields a near-native view and a downscaled→upsampled view; VICReg
pulls those embeddings together while keeping SEM-safe augs and last-stage
TinyViT unfreeze (198-image friendly).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from fracture_representation.four_way_benchmark.barlow import collect_training_patches
from fracture_representation.four_way_benchmark.extractor import TinyViTFeatureExtractor
from fracture_representation.four_way_benchmark.vicreg_adapt import (
    SEMSafeAugment,
    VICRegProjector,
    vicreg_loss,
)
from fracture_representation.mil_morphology import pick_device


def _resize_pyramid_view(image: Image.Image, scale: float, out_size: int) -> Image.Image:
    """Downscale by `scale`, then upsample back to out_size (physical-scale proxy)."""
    img = image.convert("RGB")
    w, h = img.size
    scale = float(np.clip(scale, 0.35, 0.95))
    nw, nh = max(8, int(w * scale)), max(8, int(h * scale))
    small = img.resize((nw, nh), Image.BILINEAR)
    return small.resize((out_size, out_size), Image.BILINEAR)


class MultiResPatchPairDataset(Dataset):
    """View1 ≈ native-res SEM-safe aug; View2 ≈ random pyramid scale + SEM-safe aug."""

    def __init__(
        self,
        patches: list[Image.Image],
        augment: SEMSafeAugment,
        scale_low: float = 0.5,
        scale_high: float = 0.75,
        out_size: int = 224,
    ):
        self.patches = patches
        self.augment = augment
        self.scale_low = scale_low
        self.scale_high = scale_high
        self.out_size = out_size

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, index: int):
        img = self.patches[index].convert("RGB")
        if img.size != (self.out_size, self.out_size):
            img = img.resize((self.out_size, self.out_size), Image.BILINEAR)
        scale = float(np.random.uniform(self.scale_low, self.scale_high))
        view_hi = self.augment(img)
        view_lo = self.augment(_resize_pyramid_view(img, scale, self.out_size))
        return view_hi, view_lo


def adapt_multi_res_vicreg(
    zenodo_checkpoint: Path,
    train_image_paths: list[Path],
    excluded_image_paths: list[Path],
    checkpoint_out: Path,
    cfg: dict,
) -> dict:
    """VICReg with multi-res positive pairs; val/test parents excluded from SSL."""
    device = pick_device(cfg.get("ssl_device") or cfg.get("feature_device"))
    print(f"  multi-res vicreg device: {device}", flush=True)
    if device.startswith("cuda"):
        print(f"  multi-res vicreg gpu: {torch.cuda.get_device_name(0)}", flush=True)

    extractor = TinyViTFeatureExtractor(zenodo_checkpoint, device=device)
    info = extractor.load_checkpoint()
    unfreeze_report = extractor.unfreeze_final_stage()
    encoder = extractor.model
    assert encoder is not None

    preserve_lambda = float(cfg.get("vicreg_preserve_lambda", 0.05))
    frozen_extractor = None
    if preserve_lambda > 0:
        frozen_extractor = TinyViTFeatureExtractor(zenodo_checkpoint, device=device)
        frozen_extractor.load_checkpoint()
        frozen_extractor.freeze_encoder()

    train_patches = collect_training_patches(
        train_image_paths,
        patch_size=cfg["patch_size"],
        banner_mode=cfg["banner_mode"],
        banner_bottom_px=cfg["banner_bottom_px"],
        dark_frac_threshold=cfg["banner_dark_frac_threshold"],
    )
    if len(train_patches) < 4:
        raise RuntimeError("Too few training patches for multi-res VICReg")

    rng = np.random.default_rng(cfg["seed"])
    order = rng.permutation(len(train_patches))
    n_ssl_val = max(4, int(0.1 * len(train_patches)))
    val_idx = set(order[:n_ssl_val].tolist())
    ssl_train = [train_patches[i] for i in range(len(train_patches)) if i not in val_idx]
    ssl_val = [train_patches[i] for i in val_idx]

    micro_bs = int(cfg.get("vicreg_micro_batch", cfg.get("ssl_batch_size_gpu", 16)))
    target_bs = int(cfg.get("vicreg_target_batch", 128))
    accum_steps = max(1, target_bs // max(micro_bs, 1))
    pin = device.startswith("cuda")
    out_size = int(cfg["patch_size"])
    scale_low = float(cfg.get("multi_res_scale_low", 0.5))
    scale_high = float(cfg.get("multi_res_scale_high", 0.75))
    augment = SEMSafeAugment(out_size)
    train_loader = DataLoader(
        MultiResPatchPairDataset(ssl_train, augment, scale_low, scale_high, out_size),
        batch_size=micro_bs,
        shuffle=True,
        drop_last=True,
        pin_memory=pin,
        num_workers=0,
    )
    val_loader = DataLoader(
        MultiResPatchPairDataset(ssl_val, augment, scale_low, scale_high, out_size),
        batch_size=micro_bs,
        shuffle=False,
        drop_last=False,
        pin_memory=pin,
        num_workers=0,
    )
    print(
        f"  multi-res vicreg micro_batch={micro_bs} accum={accum_steps} "
        f"effective≈{micro_bs * accum_steps} n_train_patches={len(ssl_train)} "
        f"scale=[{scale_low},{scale_high}]",
        flush=True,
    )

    feat_dim = int(info["embedding_dim"])
    proj_dim = int(cfg.get("vicreg_proj_dim", 512))
    projector = VICRegProjector(feat_dim, proj_dim).to(device)
    backbone_lr = float(cfg.get("vicreg_backbone_lr", 1e-5))
    head_lr = float(cfg.get("vicreg_head_lr", 1e-4))
    params = [
        {"params": [p for p in encoder.parameters() if p.requires_grad], "lr": backbone_lr},
        {"params": list(projector.parameters()), "lr": head_lr},
    ]
    optim = torch.optim.AdamW(params, weight_decay=float(cfg.get("vicreg_weight_decay", 1e-4)))

    epochs = int(cfg.get("vicreg_epochs", 20))
    patience = int(cfg.get("vicreg_patience", 5))
    sim_c = float(cfg.get("vicreg_sim_coeff", 25.0))
    std_c = float(cfg.get("vicreg_std_coeff", 25.0))
    cov_c = float(cfg.get("vicreg_cov_coeff", 1.0))

    best_val = float("inf")
    best_encoder = None
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        encoder.train()
        projector.train()
        for index, stage in enumerate(encoder.stages):
            if index != len(encoder.stages) - 1:
                stage.eval()

        train_losses = []
        optim.zero_grad(set_to_none=True)
        step_in_accum = 0
        for v1, v2 in train_loader:
            v1 = v1.to(device, non_blocking=pin)
            v2 = v2.to(device, non_blocking=pin)
            f1 = extractor.backbone_features(v1)
            f2 = extractor.backbone_features(v2)
            z1 = projector(f1)
            z2 = projector(f2)
            loss = vicreg_loss(z1, z2, sim_coeff=sim_c, std_coeff=std_c, cov_coeff=cov_c)
            if frozen_extractor is not None and preserve_lambda > 0:
                with torch.no_grad():
                    t1 = frozen_extractor.backbone_features(v1)
                loss = loss + preserve_lambda * F.mse_loss(f1, t1)
            loss = loss / accum_steps
            loss.backward()
            step_in_accum += 1
            if step_in_accum >= accum_steps:
                optim.step()
                optim.zero_grad(set_to_none=True)
                step_in_accum = 0
            train_losses.append(float(loss.item() * accum_steps))
        if step_in_accum > 0:
            optim.step()
            optim.zero_grad(set_to_none=True)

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
                    float(vicreg_loss(z1, z2, sim_coeff=sim_c, std_coeff=std_c, cov_coeff=cov_c).item())
                )
        tr = float(np.mean(train_losses)) if train_losses else float("nan")
        va = float(np.mean(val_losses)) if val_losses else float("nan")
        history.append({"epoch": epoch, "train_loss": tr, "val_ssl_loss": va})
        print(f"  multi-res vicreg epoch {epoch}/{epochs} train={tr:.4f} val={va:.4f}", flush=True)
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
            "feature": "forward_head(pre_logits=True); multi-res VICReg projector discarded",
            "epoch": int(len(history)),
            "train_loss": float(best_val),
            "adaptation": "multi_res_vicreg",
        },
        checkpoint_out,
    )
    meta = {
        "adaptation": "multi_res_vicreg",
        "unfreeze_report": unfreeze_report,
        "best_val_ssl_loss": best_val,
        "history": history,
        "n_train_images_for_ssl": len(train_image_paths),
        "n_excluded_images": len(excluded_image_paths),
        "val_images_used_in_ssl": False,
        "device": device,
        "micro_batch": micro_bs,
        "accum_steps": accum_steps,
        "effective_batch": micro_bs * accum_steps,
        "preserve_lambda": preserve_lambda,
        "projector_discarded": True,
        "augment": "SEMSafeAugment + multi-res pyramid",
        "multi_res_scale_low": scale_low,
        "multi_res_scale_high": scale_high,
    }
    meta_path = checkpoint_out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "checkpoint": str(checkpoint_out),
        "meta_json": str(meta_path),
        "best_val_ssl_loss": best_val,
        "history": history,
        "device": device,
        "effective_batch": micro_bs * accum_steps,
    }
