"""Reusable TinyViT feature extractor wrapping the original Zenodo checkpoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from fracture_representation.mil_morphology import pick_device
from fracture_representation.model import eval_transform, load_frozen_tinyvit


class TinyViTFeatureExtractor:
    """Load Zenodo TinyViT; expose backbone features only (pre-logits).

    Does not use brittle/ductile head.fc, SimSiam proj, or SimSiam pred.
    """

    def __init__(self, checkpoint_path: Path, device: str | None = None):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = pick_device(device)
        self.model: nn.Module | None = None
        self.info: dict = {}
        self.transform = eval_transform()

    def load_checkpoint(self) -> dict:
        model, info = load_frozen_tinyvit(self.checkpoint_path, device=self.device)
        self.model = model
        self.info = {
            **info,
            "uses_old_brittle_ductile_head": False,
            "uses_simsiam_projection_head": False,
            "uses_simsiam_prediction_head": False,
            "feature": "forward_features → forward_head(pre_logits=True)",
            "n_parameters": int(sum(p.numel() for p in model.parameters())),
            "missing_keys": [],
            "unexpected_keys": [],
            "load_strict": True,
        }
        return self.info

    def freeze_encoder(self) -> None:
        if self.model is None:
            raise RuntimeError("Call load_checkpoint() first")
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.model.eval()

    def unfreeze_final_stage(self) -> dict:
        """Freeze stem + stages 0–2; unfreeze TinyViT stages[3] only."""
        if self.model is None:
            raise RuntimeError("Call load_checkpoint() first")
        self.freeze_encoder()
        trainable = []
        # Stem
        for parameter in self.model.patch_embed.parameters():
            parameter.requires_grad_(False)
        # Stages 0,1,2 frozen; stage 3 trainable
        for index, stage in enumerate(self.model.stages):
            train = index == len(self.model.stages) - 1
            for parameter in stage.parameters():
                parameter.requires_grad_(train)
                if train:
                    trainable.append(parameter.numel())
        # Keep classification head frozen/unused
        for parameter in self.model.head.parameters():
            parameter.requires_grad_(False)
        self.model.train()
        report = {
            "frozen": ["patch_embed", "stages.0", "stages.1", "stages.2", "head"],
            "trainable": ["stages.3"],
            "n_trainable_parameters": int(sum(trainable)),
        }
        self.info["partial_unfreeze"] = report
        return report

    def backbone_features(self, images: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            raise RuntimeError("Call load_checkpoint() first")
        spatial = self.model.forward_features(images)
        return self.model.forward_head(spatial, pre_logits=True)

    @torch.no_grad()
    def extract_patch_embeddings(
        self,
        patches: list[Image.Image] | torch.Tensor,
        batch_size: int = 8,
    ) -> np.ndarray:
        """Embed a list of PIL patches or a pre-stacked tensor. CPU-friendly batches."""
        if self.model is None:
            raise RuntimeError("Call load_checkpoint() first")
        self.model.eval()
        if isinstance(patches, torch.Tensor):
            tensor = patches
            vectors = []
            for start in range(0, len(tensor), batch_size):
                batch = tensor[start : start + batch_size].to(self.device)
                feat = self.backbone_features(batch).detach().cpu().numpy().astype(np.float32)
                vectors.append(feat)
            return np.concatenate(vectors, axis=0) if vectors else np.zeros((0, self.info["embedding_dim"]), np.float32)

        vectors = []
        for start in range(0, len(patches), batch_size):
            batch_imgs = patches[start : start + batch_size]
            batch = torch.stack([self.transform(p.convert("RGB")) for p in batch_imgs], dim=0)
            batch = batch.to(self.device)
            feat = self.backbone_features(batch).detach().cpu().numpy().astype(np.float32)
            vectors.append(feat)
        if not vectors:
            return np.zeros((0, int(self.info.get("embedding_dim", 576))), np.float32)
        return np.concatenate(vectors, axis=0)

    @torch.no_grad()
    def extract_image_embeddings(
        self,
        image_paths: list[Path],
        patch_size: int = 224,
        banner_mode: str = "fixed_bottom_px",
        banner_bottom_px: int = 96,
        dark_frac_threshold: float = 0.35,
        batch_size: int = 4,
    ) -> tuple[np.ndarray, list[dict]]:
        """One mean-pooled embedding per original image from its 224 patches."""
        from fracture_representation.four_way_benchmark.patches import iter_image_patches

        if self.model is None:
            raise RuntimeError("Call load_checkpoint() first")
        self.freeze_encoder()
        embeddings = []
        meta = []
        dim = int(self.info.get("embedding_dim", 576))
        for index, image_path in enumerate(image_paths):
            patch_list = []
            coords = []
            for patch, rec in iter_image_patches(
                Path(image_path),
                patch_size=patch_size,
                banner_mode=banner_mode,
                banner_bottom_px=banner_bottom_px,
                dark_frac_threshold=dark_frac_threshold,
            ):
                patch_list.append(patch)
                coords.append(rec)
            if not patch_list:
                raise RuntimeError(f"No patches for {image_path}")
            patch_emb = self.extract_patch_embeddings(patch_list, batch_size=batch_size)
            image_emb = patch_emb.mean(axis=0)
            embeddings.append(image_emb)
            meta.append(
                {
                    "filename": Path(image_path).name,
                    "image_path": str(image_path),
                    "embedding_row": index,
                    "n_patches": len(patch_list),
                    "patch_coords_json": str(
                        [
                            {
                                "row": c["row"],
                                "col": c["col"],
                                "x0": c["x0"],
                                "y0": c["y0"],
                                "x1": c["x1"],
                                "y1": c["y1"],
                            }
                            for c in coords
                        ]
                    ),
                }
            )
            del patch_list, patch_emb
            if (index + 1) % 10 == 0 or (index + 1) == len(image_paths):
                print(f"embedded {index + 1}/{len(image_paths)} images", flush=True)
        return np.stack(embeddings, axis=0).astype(np.float32), meta

    def state_dict_encoder_only(self) -> dict:
        if self.model is None:
            raise RuntimeError("Call load_checkpoint() first")
        return self.model.state_dict()
