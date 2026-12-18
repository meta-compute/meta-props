"""Improved SimSiam adaptation and four-way morphology comparison helpers."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, hamming_loss
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from fracture_representation.four_way_benchmark.extractor import TinyViTFeatureExtractor
from fracture_representation.four_way_benchmark.metrics import evaluate_multilabel
from fracture_representation.four_way_benchmark.patches import iter_image_patches
from fracture_representation.four_way_benchmark.prototypes import (
    build_label_prototypes,
    score_with_prototypes,
)
from fracture_representation.four_way_benchmark.supervised import (
    predict_multilabel_head,
    train_multilabel_head,
)
from fracture_representation.four_way_benchmark.data import label_matrix
from fracture_representation.simsiam import PredictionHead, ProjectionHead, simsiam_loss


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SEMAugment:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(
            mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
        )

    def __call__(self, patch: Image.Image) -> torch.Tensor:
        patch = patch.convert("RGB")
        if self.rng.random() < 0.5:
            patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.rng.random() < 0.5:
            patch = patch.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        k = int(self.rng.integers(0, 4))
        if k:
            patch = patch.rotate(90 * k, expand=False)
        arr = np.asarray(patch).astype(np.float32)
        brightness = float(self.rng.uniform(0.94, 1.06))
        contrast = float(self.rng.uniform(0.94, 1.06))
        arr = (arr - arr.mean()) * contrast + arr.mean()
        arr = arr * brightness
        arr = arr + self.rng.normal(0.0, 1.0, arr.shape)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        patch = Image.fromarray(arr)
        return self.normalize(self.to_tensor(patch))


def _patches_by_image(paths, cfg):
    out = {}
    for path in paths:
        out[Path(path)] = [
            patch
            for patch, _ in iter_image_patches(
                Path(path),
                patch_size=cfg["patch_size"],
                banner_mode=cfg["banner_mode"],
                banner_bottom_px=cfg["banner_bottom_px"],
                dark_frac_threshold=cfg["banner_dark_frac_threshold"],
            )
        ]
    return out


def _sample_epoch(patches_by_image, rng, n_per_image):
    selected = []
    for patches in patches_by_image.values():
        if not patches:
            continue
        n = min(len(patches), int(rng.integers(n_per_image[0], n_per_image[1] + 1)))
        indices = rng.choice(len(patches), size=n, replace=len(patches) < n)
        selected.extend(patches[int(i)] for i in indices)
    return selected


def adapt_improved_simsiam(
    zenodo_checkpoint: Path,
    train_paths,
    val_paths,
    out_dir: Path,
    cfg: dict,
    preserve_lambda: float = 0.0,
    name: str = "standard",
) -> dict:
    """Adapt final TinyViT stage with balanced patch sampling."""
    set_seeds(cfg["seed"])
    device = str(cfg.get("ssl_device") or "cpu")
    out_dir = Path(out_dir)
    checkpoint_out = out_dir / "checkpoints" / f"improved_{name}_simsiam.pth"
    checkpoint_out.parent.mkdir(parents=True, exist_ok=True)

    extractor = TinyViTFeatureExtractor(Path(zenodo_checkpoint), device=device)
    info = extractor.load_checkpoint()
    freeze_report = extractor.unfreeze_final_stage()
    encoder = extractor.model

    original = None
    if preserve_lambda > 0:
        original_extractor = TinyViTFeatureExtractor(Path(zenodo_checkpoint), device=device)
        original_extractor.load_checkpoint()
        original_extractor.freeze_encoder()
        original = original_extractor.model

    train_patches = _patches_by_image(train_paths, cfg)
    val_patches = _patches_by_image(val_paths, cfg)
    if not train_patches:
        raise RuntimeError("No training patches available")

    feat_dim = int(info["embedding_dim"])
    proj_dim = int(cfg.get("simsiam_proj_dim", 512))
    projection = ProjectionHead(feat_dim, proj_dim).to(device)
    prediction = PredictionHead(proj_dim, proj_dim).to(device)
    backbone_params = [p for p in encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(cfg.get("simsiam_backbone_lr", 1e-5))},
            {"params": list(projection.parameters()) + list(prediction.parameters()),
             "lr": float(cfg.get("simsiam_head_lr", 1e-4))},
        ],
        weight_decay=float(cfg.get("simsiam_weight_decay", 1e-4)),
    )
    augment = SEMAugment(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    history = []
    best_val = float("inf")
    best_state = None
    stale = 0
    epochs = int(cfg.get("simsiam_epochs", 30))

    for epoch in range(1, epochs + 1):
        encoder.train()
        projection.train()
        prediction.train()
        patches = _sample_epoch(train_patches, rng, (4, 8))
        rng.shuffle(patches)
        train_losses, preservation_losses = [], []
        for start in range(0, len(patches), int(cfg.get("simsiam_batch_size", 8))):
            batch = patches[start:start + int(cfg.get("simsiam_batch_size", 8))]
            if len(batch) < 2:
                continue
            v1 = torch.stack([augment(p) for p in batch]).to(device)
            v2 = torch.stack([augment(p) for p in batch]).to(device)
            optimizer.zero_grad(set_to_none=True)
            f1, f2 = extractor.backbone_features(v1), extractor.backbone_features(v2)
            z1, z2 = projection(f1), projection(f2)
            loss = simsiam_loss(prediction(z1), z2, prediction(z2), z1)
            if original is not None:
                with torch.no_grad():
                    original_features = extractor.backbone_features(v1) if False else original.forward_head(original.forward_features(v1), pre_logits=True)
                    original_features = torch.nn.functional.normalize(original_features, dim=-1)
                adapted_features = torch.nn.functional.normalize(f1, dim=-1)
                preservation = (1.0 - (adapted_features * original_features).sum(dim=-1)).mean()
                loss = loss + float(preserve_lambda) * preservation
                preservation_losses.append(float(preservation.item()))
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        encoder.eval()
        projection.eval()
        prediction.eval()
        val_losses = []
        val_patches_flat = _sample_epoch(val_patches, rng, (4, 8))
        with torch.no_grad():
            for start in range(0, len(val_patches_flat), int(cfg.get("simsiam_batch_size", 8))):
                batch = val_patches_flat[start:start + int(cfg.get("simsiam_batch_size", 8))]
                if len(batch) < 2:
                    continue
                v1 = torch.stack([augment(p) for p in batch]).to(device)
                v2 = torch.stack([augment(p) for p in batch]).to(device)
                z1, z2 = projection(extractor.backbone_features(v1)), projection(extractor.backbone_features(v2))
                val_losses.append(float(simsiam_loss(prediction(z1), z2, prediction(z2), z1).item()))
        tr = float(np.mean(train_losses)) if train_losses else float("nan")
        va = float(np.mean(val_losses)) if val_losses else float("nan")
        pr = float(np.mean(preservation_losses)) if preservation_losses else None
        history.append({"epoch": epoch, "train_loss": tr, "val_loss": va, "preservation_loss": pr,
                        "n_original_images": len(train_patches), "n_patches": len(patches),
                        "lr": optimizer.param_groups[0]["lr"]})
        if va < best_val:
            best_val, stale = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
        else:
            stale += 1
            if stale >= int(cfg.get("simsiam_patience", 5)):
                break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
    torch.save({
        "model_state_dict": best_state,
        "model_name": info["model_name"],
        "model_key": info.get("model_key", "tinyvit_21m"),
        "embedding_dim": int(info["embedding_dim"]),
        "source_checkpoint": str(zenodo_checkpoint),
        "preservation_lambda": float(preserve_lambda),
    }, checkpoint_out)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs" / f"{name}_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "logs" / f"{name}_checkpoint_selection.json").write_text(
        json.dumps({"best_val_loss": best_val, "checkpoint": str(checkpoint_out),
                    "epochs": len(history), "unfreeze_report": freeze_report}, indent=2),
        encoding="utf-8",
    )
    return {"checkpoint": checkpoint_out, "history": history, "best_val_loss": best_val}


def extract_adapted_embeddings(checkpoint: Path, records, out_dir: Path, cfg: dict) -> np.ndarray:
    extractor = TinyViTFeatureExtractor(Path(checkpoint), device=str(cfg.get("feature_device") or "cpu"))
    extractor.load_checkpoint()
    extractor.freeze_encoder()
    X, _ = extractor.extract_image_embeddings(
        [r.image_path for r in records],
        patch_size=cfg["patch_size"],
        banner_mode=cfg["banner_mode"],
        banner_bottom_px=cfg["banner_bottom_px"],
        dark_frac_threshold=cfg["banner_dark_frac_threshold"],
        batch_size=cfg["feature_batch_size"],
    )
    np.save(out_dir / "embeddings" / f"{Path(checkpoint).stem}.npy", X)
    return X


def _complete_metrics(Y_true, probs, threshold, base):
    pred = (probs >= threshold).astype(np.int64)
    per_label = {}
    for j, name in enumerate(("dimple", "faceted", "intergranular", "tear")):
        tp = int(((Y_true[:, j] == 1) & (pred[:, j] == 1)).sum())
        fp = int(((Y_true[:, j] == 0) & (pred[:, j] == 1)).sum())
        fn = int(((Y_true[:, j] == 1) & (pred[:, j] == 0)).sum())
        tn = int(((Y_true[:, j] == 0) & (pred[:, j] == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        available = bool(base["per_label"][name].get("available", True))
        per_label[name] = {
            "f1": base["per_label"][name]["f1"],
            "precision": precision if available else None,
            "recall": recall if available else None,
            "average_precision": (
                float(average_precision_score(Y_true[:, j], probs[:, j]))
                if available and len(np.unique(Y_true[:, j])) > 1 and np.isfinite(probs[:, j]).all()
                else None
            ),
            "confusion_matrix": (
                {"tn": tn, "fp": fp, "fn": fn, "tp": tp} if available else None
            ),
        }
    available_columns = [
        j for j, name in enumerate(("dimple", "faceted", "intergranular", "tear"))
        if base["per_label"][name].get("available", True)
    ]
    return {
        **base,
        "micro_f1": (
            float(f1_score(Y_true[:, available_columns], pred[:, available_columns],
                           average="micro", zero_division=0))
            if available_columns else None
        ),
        "per_label": per_label,
        "mAP": float(np.mean([v["average_precision"] for v in per_label.values()
                              if v["average_precision"] is not None])) if per_label else None,
        "hamming_loss": (
            float(hamming_loss(Y_true[:, available_columns], pred[:, available_columns]))
            if available_columns else None
        ),
        "exact_match_ratio": (
            float(np.mean(np.all(Y_true[:, available_columns] == pred[:, available_columns], axis=1)))
            if available_columns else None
        ),
    }


def run_downstream_comparison(
    records,
    train_idx,
    val_idx,
    test_idx,
    zenodo_x,
    zenodo_meta,
    improved_x,
    standard_x,
    out_dir: Path,
    cfg: dict,
) -> dict:
    """Run MLP and shared-support prototype comparisons for Zenodo and SimSiam embeddings."""
    out_dir = Path(out_dir)
    Y = np.asarray(label_matrix(records), dtype=np.int64)
    # Zenodo cache/meta is in RECORDS order in the notebook.
    name_to_row = {m.get("filename") or m.get("image_id"): i for i, m in enumerate(zenodo_meta)}
    zenodo_rows = [name_to_row[r.filename] for r in records]
    zenodo_x = zenodo_x[zenodo_rows]
    variants = {"Zenodo": zenodo_x, "Standard_SimSiam": standard_x, "Regularised_SimSiam": improved_x}
    results = {}
    for encoder_name, X in variants.items():
        mlp_dir = out_dir / "checkpoints" / f"{encoder_name}_mlp"
        mlp_dir.mkdir(parents=True, exist_ok=True)
        train_multilabel_head(
            X[train_idx], Y[train_idx], X[val_idx], Y[val_idx],
            checkpoint_path=mlp_dir / "head.pth", device=cfg["supervised_device"],
            hidden=cfg["mlp_hidden"], dropout=cfg["mlp_dropout"],
            epochs=cfg["supervised_epochs"], lr=cfg["supervised_lr"],
            weight_decay=cfg["supervised_weight_decay"], patience=cfg["supervised_patience"],
            seed=cfg["seed"],
        )
        probs = predict_multilabel_head(mlp_dir / "head.pth", X[test_idx], device=cfg["supervised_device"])
        mlp_base = evaluate_multilabel(Y[test_idx], probs, threshold=cfg["decision_threshold"])
        results[f"{encoder_name}_MLP"] = _complete_metrics(
            Y[test_idx], probs, cfg["decision_threshold"], mlp_base)

        support = np.asarray([i for i, r in enumerate(records) if r.included_in_40 and i in set(map(int, train_idx))],
                             dtype=np.int64)
        prototypes = build_label_prototypes(X[support], Y[support])
        scores, available = score_with_prototypes(X[test_idx], prototypes)
        finite_scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        proto_probs = 1.0 / (1.0 + np.exp(-5.0 * finite_scores))
        proto_base = evaluate_multilabel(
            Y[test_idx], proto_probs, threshold=cfg["decision_threshold"], available_labels=available)
        results[f"{encoder_name}_Prototype"] = _complete_metrics(
            Y[test_idx], proto_probs, cfg["decision_threshold"], proto_base)

        pred_dir = out_dir / "predictions" / encoder_name
        pred_dir.mkdir(parents=True, exist_ok=True)
        for classifier_name, classifier_probs in (("MLP", probs), ("Prototype", proto_probs)):
            with (pred_dir / f"{classifier_name}_test_predictions.csv").open(
                    "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["image_id", "filename", *[f"true_{x}" for x in ("dimple", "faceted", "intergranular", "tear")],
                                 *[f"prob_{x}" for x in ("dimple", "faceted", "intergranular", "tear")]])
                for local, record_idx in enumerate(test_idx):
                    r = records[int(record_idx)]
                    writer.writerow([r.image_id, r.filename,
                                     *Y[int(record_idx)].tolist(),
                                     *[float(v) for v in classifier_probs[local]]])

    rows = []
    for key, metrics in results.items():
        per = metrics.get("per_label", {})
        rows.append({
            "Experiment": key,
            "Macro-F1": metrics.get("macro_f1"),
            "Micro-F1": metrics.get("micro_f1"),
            "Dimple F1": per.get("dimple", {}).get("f1"),
            "Faceted F1": per.get("faceted", {}).get("f1"),
            "Intergranular F1": per.get("intergranular", {}).get("f1"),
            "Tear F1": per.get("tear", {}).get("f1"),
            "mAP": metrics.get("mAP"),
            "Hamming loss": metrics.get("hamming_loss"),
            "Exact match": metrics.get("exact_match_ratio"),
        })
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "metrics" / "improved_four_way_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "metrics" / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
