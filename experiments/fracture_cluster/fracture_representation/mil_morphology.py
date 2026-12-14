"""Experiment 5: attention MIL multi-label morphology on original SEM images.

Labels belong to the parent image only. Patches are bag members, not
independent labelled samples. Softmax is used across patches for attention;
sigmoid is used on the four morphology logits.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from fracture_representation.config import (
    CHECKPOINT,
    EXPERIMENT_5_MIL_MORPHOLOGY,
    IMAGE_SIZE,
    IMAGES_DIR,
    METADATA_CSV,
    MORPHOLOGY_LABELS_CSV,
    SEED,
    SIMSIAM_ADAPTED_ENCODER,
)
from fracture_representation.model import eval_transform, load_frozen_tinyvit


# CSV column -> internal name (CSV itself is never rewritten)
CSV_LABEL_COLUMNS = ("dimple", "faceted", "inter-granular", "tear")
LABEL_NAMES = ("dimple", "faceted", "inter_granular", "tear")
LABEL_CSV_TO_INTERNAL = dict(zip(CSV_LABEL_COLUMNS, LABEL_NAMES))
EXPECTED_LABELLED_COUNT = 43  # current morphology_labels.csv; brief mentioned 44


@dataclass(frozen=True)
class LabelledImage:
    image_id: str
    filename: str
    parent_image: str
    image_path: Path
    labels: dict[str, int]


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_experiment_dir(explicit: str | Path | None = None) -> Path:
    """Prefer Kaggle clone path, then cwd, then this package's parent."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    candidates.extend(
        [
            Path("/kaggle/working/meta-props/experiments/fracture_cluster"),
            Path.cwd(),
            Path(__file__).resolve().parents[1],
        ]
    )
    for path in candidates:
        if (path / "fracture_representation").is_dir() and (path / "images").is_dir():
            return path.resolve()
    raise FileNotFoundError(
        "Could not locate experiments/fracture_cluster. "
        "Expected fracture_representation/ and images/ under the experiment root."
    )


def validate_morphology_labels(
    label_csv: Path,
    images_dir: Path,
    expected_count: int | None = EXPECTED_LABELLED_COUNT,
) -> dict:
    """Load and hard-validate the ground-truth CSV. Does not modify the file."""
    label_csv = Path(label_csv)
    images_dir = Path(images_dir)
    if not label_csv.is_file():
        raise FileNotFoundError(f"Ground-truth CSV not found: {label_csv}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    with label_csv.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No header in {label_csv}")
        required = ("image_id", "filename", "parent_image", *CSV_LABEL_COLUMNS)
        missing_cols = [col for col in required if col not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        rows = list(reader)

    if not rows:
        raise ValueError("morphology_labels.csv has no data rows")
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(
            f"Expected {expected_count} labelled images, found {len(rows)} in {label_csv}"
        )

    filenames = [row["filename"].strip() for row in rows]
    if any(not name for name in filenames):
        raise ValueError("Blank filename in morphology_labels.csv")
    if len(filenames) != len(set(filenames)):
        raise ValueError("Duplicate filename entries in morphology_labels.csv")

    image_ids = [row["image_id"].strip() for row in rows]
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("Duplicate image_id entries in morphology_labels.csv")

    labelled: list[LabelledImage] = []
    label_counts = {name: {"positive": 0, "negative": 0} for name in LABEL_NAMES}

    for row_index, row in enumerate(rows):
        filename = row["filename"].strip()
        parent = row["parent_image"].strip()
        if not parent:
            raise ValueError(f"Row {row_index}: blank parent_image")
        if parent != filename:
            raise ValueError(
                f"Row {row_index}: filename {filename!r} does not match "
                f"parent_image {parent!r}. Labels belong to the parent image."
            )
        image_path = images_dir / filename
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Labelled image not found under images/: {filename}"
            )

        labels: dict[str, int] = {}
        for csv_col, internal in LABEL_CSV_TO_INTERNAL.items():
            raw = (row.get(csv_col) or "").strip()
            if raw not in {"0", "1"}:
                raise ValueError(
                    f"Row {row_index} ({filename}): label {csv_col!r} must be 0 or 1, "
                    f"got {raw!r}"
                )
            value = int(raw)
            labels[internal] = value
            if value == 1:
                label_counts[internal]["positive"] += 1
            else:
                label_counts[internal]["negative"] += 1

        labelled.append(
            LabelledImage(
                image_id=row["image_id"].strip(),
                filename=filename,
                parent_image=parent,
                image_path=image_path,
                labels=labels,
            )
        )

    return {
        "label_csv": str(label_csv),
        "images_dir": str(images_dir),
        "n_labelled": len(labelled),
        "label_names": list(LABEL_NAMES),
        "csv_label_columns": list(CSV_LABEL_COLUMNS),
        "label_counts": label_counts,
        "records": labelled,
        "csv_unchanged": True,
    }


def _axis_bounds(length: int, n_parts: int) -> list[tuple[int, int]]:
    if n_parts < 1:
        raise ValueError("grid size must be >= 1")
    if length < n_parts:
        raise ValueError(f"image side {length} is smaller than grid size {n_parts}")
    base = length // n_parts
    rem = length % n_parts
    bounds: list[tuple[int, int]] = []
    start = 0
    for index in range(n_parts):
        size = base + (rem if index == n_parts - 1 else 0)
        if size <= 0:
            raise ValueError("refusing empty patch")
        bounds.append((start, start + size))
        start += size
    if start != length:
        raise RuntimeError("patch bounds do not cover the full axis")
    return bounds


def extract_patches_for_image(
    image_path: Path,
    parent_image: str,
    patch_dir: Path,
    grid_rows: int = 3,
    grid_cols: int = 3,
) -> list[dict]:
    """Split one original image into a non-overlapping grid. Original is not modified."""
    patch_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        width, height = image.size
        row_bounds = _axis_bounds(height, grid_rows)
        col_bounds = _axis_bounds(width, grid_cols)
        stem = Path(parent_image).stem
        records: list[dict] = []
        for row_index, (y0, y1) in enumerate(row_bounds):
            for col_index, (x0, x1) in enumerate(col_bounds):
                patch = image.crop((x0, y0, x1, y1))
                if patch.size[0] == 0 or patch.size[1] == 0:
                    raise ValueError(
                        f"Empty patch for {parent_image} at r{row_index}c{col_index}"
                    )
                patch_name = f"{stem}__r{row_index}_c{col_index}.jpg"
                dest = patch_dir / patch_name
                patch.save(dest, quality=95)
                records.append(
                    {
                        "parent_image": parent_image,
                        "patch_filename": patch_name,
                        "patch_path": str(dest),
                        "row": row_index,
                        "col": col_index,
                        "x0": x0,
                        "y0": y0,
                        "x1": x1,
                        "y1": y1,
                        "width": x1 - x0,
                        "height": y1 - y0,
                    }
                )
    return records


def create_patch_bags(
    records: list[LabelledImage],
    output_dir: Path,
    grid_rows: int = 3,
    grid_cols: int = 3,
) -> dict:
    """Create patches for every labelled parent. Labels stay on the parent only."""
    patch_dir = Path(output_dir) / "patches"
    patch_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    for record in records:
        parent_patches = extract_patches_for_image(
            record.image_path,
            record.parent_image,
            patch_dir,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
        )
        for patch in parent_patches:
            patch["image_id"] = record.image_id
            # Parent labels are stored for bag-level training only; not as patch labels.
            for name in LABEL_NAMES:
                patch[f"parent_{name}"] = record.labels[name]
            manifest.append(patch)

    manifest_path = Path(output_dir) / "patches_manifest.csv"
    fieldnames = list(manifest[0].keys()) if manifest else [
        "parent_image",
        "patch_filename",
        "patch_path",
        "row",
        "col",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest)

    return {
        "patch_dir": str(patch_dir),
        "manifest_csv": str(manifest_path),
        "n_parents": len(records),
        "n_patches": len(manifest),
        "grid_rows": grid_rows,
        "grid_cols": grid_cols,
        "labels_copied_to_patches": False,
        "original_images_modified": False,
        "manifest": manifest,
    }


def resolve_encoder_checkpoint(
    experiment_dir: Path,
    prefer_simsiam: bool = True,
) -> Path:
    simsiam = experiment_dir / "outputs" / "experiment_3_2_simsiam" / "checkpoints" / "adapted_tinyvit_encoder.pth"
    zenodo = experiment_dir / "models" / "tinyvit_21m_finetune_best.pth"
    if prefer_simsiam and simsiam.is_file():
        return simsiam
    if zenodo.is_file():
        return zenodo
    if SIMSIAM_ADAPTED_ENCODER.is_file():
        return SIMSIAM_ADAPTED_ENCODER
    if CHECKPOINT.is_file():
        return CHECKPOINT
    raise FileNotFoundError("No TinyViT checkpoint found (SimSiam adapted or Zenodo).")


def pick_device(preferred: str | None = None) -> str:
    """Use CUDA when available (Kaggle GPU). Fall back to CPU otherwise."""
    if preferred:
        preferred = str(preferred)
        if preferred.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return preferred
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tinyvit_encoder(checkpoint_path: Path, device: str | None = None, freeze: bool = True):
    """Load TinyViT from SimSiam-adapted or Zenodo checkpoint. Head.fc is unused."""
    device = pick_device(device)
    model, info = load_frozen_tinyvit(Path(checkpoint_path), device=device)
    if not freeze:
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        model.train()
    info["checkpoint_source"] = str(checkpoint_path)
    info["uses_old_brittle_ductile_head"] = False
    info["feature"] = "forward_head(pre_logits=True); classification head bypassed"
    info["device"] = device
    return model, info


def backbone_features(encoder: nn.Module, images: torch.Tensor) -> torch.Tensor:
    spatial = encoder.forward_features(images)
    return encoder.forward_head(spatial, pre_logits=True)


class AttentionMIL(nn.Module):
    """Shared TinyViT encoder + attention pooling + 4 independent logits."""

    def __init__(
        self,
        encoder: nn.Module,
        feature_dim: int,
        n_labels: int = 4,
        attention_hidden: int = 128,
        freeze_encoder: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad_(False)
            self.encoder.eval()

        self.attention_v = nn.Linear(feature_dim, attention_hidden)
        self.attention_u = nn.Linear(attention_hidden, 1)
        self.classifier = nn.Linear(feature_dim, n_labels)

    def encode_patches(self, patches: torch.Tensor) -> torch.Tensor:
        # patches: (bag, n_patches, C, H, W) or (n_patches, C, H, W)
        squeezed = False
        if patches.ndim == 4:
            patches = patches.unsqueeze(0)
            squeezed = True
        bag, n_patches, channels, height, width = patches.shape
        flat = patches.reshape(bag * n_patches, channels, height, width)
        if self.freeze_encoder:
            with torch.no_grad():
                features = backbone_features(self.encoder, flat)
        else:
            features = backbone_features(self.encoder, flat)
        features = features.reshape(bag, n_patches, -1)
        if squeezed:
            features = features.squeeze(0)
        return features

    def attention_pool(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # features: (bag, n_patches, D) or (n_patches, D)
        squeezed = False
        if features.ndim == 2:
            features = features.unsqueeze(0)
            squeezed = True
        scores = self.attention_u(torch.tanh(self.attention_v(features))).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.sum(features * weights.unsqueeze(-1), dim=1)
        if squeezed:
            return pooled.squeeze(0), weights.squeeze(0)
        return pooled, weights

    def forward(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encode_patches(patches)
        pooled, weights = self.attention_pool(features)
        logits = self.classifier(pooled)
        return logits, weights

    def unfreeze_last_stage(self) -> None:
        self.freeze_encoder = False
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        for parameter in self.encoder.stages[-1].parameters():
            parameter.requires_grad_(True)
        self.encoder.stages[-1].train()


class ParentBagDataset(Dataset):
    """One item = one parent image bag. Labels are parent-level only."""

    def __init__(
        self,
        records: list[LabelledImage],
        patch_manifest: list[dict],
        transform=None,
    ):
        self.records = records
        self.transform = transform or eval_transform()
        by_parent: dict[str, list[dict]] = {}
        for patch in patch_manifest:
            by_parent.setdefault(patch["parent_image"], []).append(patch)
        self.bags: list[dict] = []
        for record in records:
            patches = sorted(
                by_parent[record.parent_image],
                key=lambda row: (int(row["row"]), int(row["col"])),
            )
            if not patches:
                raise ValueError(f"No patches for parent {record.parent_image}")
            self.bags.append({"record": record, "patches": patches})

    def __len__(self) -> int:
        return len(self.bags)

    def __getitem__(self, index: int):
        bag = self.bags[index]
        record: LabelledImage = bag["record"]
        tensors = []
        for patch in bag["patches"]:
            with Image.open(patch["patch_path"]) as source:
                image = source.convert("RGB")
            tensors.append(self.transform(image))
        patches = torch.stack(tensors, dim=0)
        labels = torch.tensor(
            [record.labels[name] for name in LABEL_NAMES],
            dtype=torch.float32,
        )
        return {
            "patches": patches,
            "labels": labels,
            "filename": record.filename,
            "parent_image": record.parent_image,
            "image_id": record.image_id,
        }


def mil_collate(batch: list[dict]) -> dict:
    # Variable patch counts are not expected with a fixed grid, but keep it safe.
    n_patches = [item["patches"].shape[0] for item in batch]
    if len(set(n_patches)) != 1:
        raise ValueError(f"Unequal patch counts in batch: {n_patches}")
    return {
        "patches": torch.stack([item["patches"] for item in batch], dim=0),
        "labels": torch.stack([item["labels"] for item in batch], dim=0),
        "filename": [item["filename"] for item in batch],
        "parent_image": [item["parent_image"] for item in batch],
        "image_id": [item["image_id"] for item in batch],
    }


def label_matrix(records: list[LabelledImage]) -> np.ndarray:
    return np.asarray(
        [[record.labels[name] for name in LABEL_NAMES] for record in records],
        dtype=np.int64,
    )


def make_parent_folds(
    records: list[LabelledImage],
    n_splits: int = 5,
    seed: int = SEED,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict]:
    """Parent-level folds. Prefer multilabel stratification; else group K-fold."""
    y = label_matrix(records)
    indices = np.arange(len(records))
    info: dict = {"n_splits_requested": n_splits, "method": None}

    # Reject folds that leave a label with zero positives in train (unstable heads).
    def fold_ok(train_idx: np.ndarray, val_idx: np.ndarray) -> bool:
        if len(train_idx) == 0 or len(val_idx) == 0:
            return False
        y_train = y[train_idx]
        # Train must see both classes for every label when the corpus has both.
        for col in range(y.shape[1]):
            if y[:, col].sum() == 0 or y[:, col].sum() == len(y):
                continue
            if y_train[:, col].sum() == 0 or y_train[:, col].sum() == len(train_idx):
                return False
        return True

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

        ms = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        candidate = list(ms.split(indices, y))
        if all(fold_ok(tr, va) for tr, va in candidate):
            splits = [(np.asarray(tr), np.asarray(va)) for tr, va in candidate]
            info["method"] = "multilabel_stratified_kfold"
    except Exception as exc:
        info["stratified_error"] = f"{type(exc).__name__}: {exc}"

    if not splits:
        from sklearn.model_selection import KFold

        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        candidate = list(kf.split(indices))
        if all(fold_ok(tr, va) for tr, va in candidate):
            splits = [(np.asarray(tr), np.asarray(va)) for tr, va in candidate]
            info["method"] = "group_kfold_parent_index"
        else:
            # Fewer folds if 5 is unstable for rare labels.
            for alt in (4, 3):
                kf = KFold(n_splits=alt, shuffle=True, random_state=seed)
                candidate = list(kf.split(indices))
                if all(fold_ok(tr, va) for tr, va in candidate):
                    splits = [(np.asarray(tr), np.asarray(va)) for tr, va in candidate]
                    info["method"] = f"group_kfold_parent_index_n{alt}"
                    info["n_splits_used"] = alt
                    break

    if not splits:
        raise RuntimeError(
            "Could not build stable parent-level folds for all four labels. "
            "Inspect label counts before forcing a split."
        )

    info["n_splits_used"] = len(splits)
    info["fold_label_distributions"] = []
    for fold_id, (train_idx, val_idx) in enumerate(splits, start=1):
        dist = {"fold": fold_id, "n_train": int(len(train_idx)), "n_val": int(len(val_idx))}
        for offset, name in enumerate(LABEL_NAMES):
            dist[f"train_{name}_pos"] = int(y[train_idx, offset].sum())
            dist[f"train_{name}_neg"] = int(len(train_idx) - y[train_idx, offset].sum())
            dist[f"val_{name}_pos"] = int(y[val_idx, offset].sum())
            dist[f"val_{name}_neg"] = int(len(val_idx) - y[val_idx, offset].sum())
        info["fold_label_distributions"].append(dist)
    return splits, info


def class_pos_weight(train_records: list[LabelledImage]) -> torch.Tensor:
    y = label_matrix(train_records).astype(np.float32)
    pos = y.sum(axis=0)
    neg = len(train_records) - pos
    weights = neg / np.clip(pos, 1.0, None)
    return torch.tensor(weights, dtype=torch.float32)


def train_one_fold(
    model: AttentionMIL,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    pos_weight: torch.Tensor | None,
    checkpoint_path: Path,
    stage2_epochs: int = 0,
    stage2_lr: float = 1e-5,
) -> dict:
    model.to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=None if pos_weight is None else pos_weight.to(device)
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)

    history: list[dict] = []
    best_val = float("inf")
    best_state = None
    stale = 0

    def run_epoch(loader: DataLoader, train: bool) -> float:
        if train:
            model.attention_v.train()
            model.attention_u.train()
            model.classifier.train()
            if not model.freeze_encoder:
                model.encoder.stages[-1].train()
        else:
            model.eval()
        total = 0.0
        count = 0
        for batch in loader:
            patches = batch["patches"].to(device)
            labels = batch["labels"].to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(train):
                logits, _ = model(patches)
                loss = criterion(logits, labels)
                if train:
                    loss.backward()
                    optimizer.step()
            total += float(loss.detach()) * labels.shape[0]
            count += labels.shape[0]
        return total / max(1, count)

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(train_loader, train=True)
        val_loss = run_epoch(val_loader, train=False)
        history.append(
            {
                "epoch": epoch,
                "stage": 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )
        print(
            f"  epoch {epoch}/{epochs} train={train_loss:.4f} val={val_loss:.4f}",
            flush=True,
        )
        if val_loss < best_val:
            best_val = val_loss
            stale = 0
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= patience:
                break

    if stage2_epochs > 0 and best_state is not None:
        model.load_state_dict(best_state)
        model.unfreeze_last_stage()
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=stage2_lr, weight_decay=weight_decay)
        stale = 0
        for epoch in range(1, stage2_epochs + 1):
            train_loss = run_epoch(train_loader, train=True)
            val_loss = run_epoch(val_loader, train=False)
            history.append(
                {
                    "epoch": epoch,
                    "stage": 2,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                }
            )
            print(
                f"  stage2 epoch {epoch}/{stage2_epochs} "
                f"train={train_loss:.4f} val={val_loss:.4f}",
                flush=True,
            )
            if val_loss < best_val:
                best_val = val_loss
                stale = 0
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            else:
                stale += 1
                if stale >= patience:
                    break

    if best_state is None:
        raise RuntimeError("Training produced no checkpoint")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "best_val_loss": best_val,
            "label_names": list(LABEL_NAMES),
            "feature_dim": int(model.classifier.in_features),
        },
        checkpoint_path,
    )
    model.load_state_dict(best_state)
    return {"history": history, "best_val_loss": best_val, "checkpoint": str(checkpoint_path)}


@torch.no_grad()
def predict_loader(model: AttentionMIL, loader: DataLoader, device: str) -> list[dict]:
    model.eval()
    rows: list[dict] = []
    for batch in loader:
        patches = batch["patches"].to(device)
        logits, weights = model(patches)
        probs = torch.sigmoid(logits).cpu().numpy()
        weights_np = weights.cpu().numpy()
        labels = batch["labels"].numpy()
        for i in range(probs.shape[0]):
            row = {
                "image_id": batch["image_id"][i],
                "filename": batch["filename"][i],
                "parent_image": batch["parent_image"][i],
            }
            for offset, name in enumerate(LABEL_NAMES):
                row[f"prob_{name}"] = float(probs[i, offset])
                row[f"pred_{name}"] = int(probs[i, offset] >= 0.5)
                row[f"true_{name}"] = int(labels[i, offset])
            row["attention_weights"] = weights_np[i].tolist()
            rows.append(row)
    return rows


def _safe_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_pred = (y_prob >= threshold).astype(int)
    out = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "support_positive": int(y_true.sum()),
        "support_negative": int((1 - y_true).sum()),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if len(np.unique(y_true)) < 2:
        out["roc_auc"] = None
        out["average_precision"] = None
        out["metric_note"] = "unavailable_single_class_in_eval_set"
    else:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        out["average_precision"] = float(average_precision_score(y_true, y_prob))
        out["metric_note"] = None
    return out


def evaluate_predictions(rows: list[dict], threshold: float = 0.5) -> dict:
    from sklearn.metrics import f1_score

    y_true = np.asarray([[row[f"true_{name}"] for name in LABEL_NAMES] for row in rows])
    y_prob = np.asarray([[row[f"prob_{name}"] for name in LABEL_NAMES] for row in rows])
    y_pred = (y_prob >= threshold).astype(int)
    per_label = {}
    for offset, name in enumerate(LABEL_NAMES):
        per_label[name] = _safe_binary_metrics(y_true[:, offset], y_prob[:, offset], threshold)
    return {
        "threshold": threshold,
        "n_images": len(rows),
        "per_label": per_label,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
    }


def save_confusion_matrices(metrics: dict, output_dir: Path, prefix: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in metrics["per_label"].items():
        matrix = np.asarray(values["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(3.5, 3))
        ax.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, int(value), ha="center", va="center")
        ax.set_xticks([0, 1], ["pred0", "pred1"])
        ax.set_yticks([0, 1], ["true0", "true1"])
        ax.set_title(f"{prefix} {name}")
        fig.tight_layout()
        fig.savefig(output_dir / f"{prefix}_{name}.png", dpi=120)
        plt.close(fig)


def save_attention_map(
    image_path: Path,
    patch_rows: list[dict],
    attention_weights: list[float],
    dest: Path,
    title: str,
) -> None:
    """Overlay MIL attention on the parent image. Not a morphology ground-truth map."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        width, height = image.size
    heat = np.zeros((height, width), dtype=np.float32)
    weights = np.asarray(attention_weights, dtype=np.float32)
    if len(weights) != len(patch_rows):
        raise ValueError("attention weight count does not match patches")
    for patch, weight in zip(patch_rows, weights):
        heat[int(patch["y0"]) : int(patch["y1"]), int(patch["x0"]) : int(patch["x1"])] = weight
    if heat.max() > 0:
        heat = heat / heat.max()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image)
    axes[0].set_title("original")
    axes[0].axis("off")
    axes[1].imshow(image)
    for patch in patch_rows:
        axes[1].add_patch(
            plt.Rectangle(
                (patch["x0"], patch["y0"]),
                patch["x1"] - patch["x0"],
                patch["y1"] - patch["y0"],
                fill=False,
                edgecolor="yellow",
                linewidth=0.8,
            )
        )
    axes[1].set_title("patch grid")
    axes[1].axis("off")
    axes[2].imshow(image)
    axes[2].imshow(heat, cmap="magma", alpha=0.45, vmin=0, vmax=1)
    axes[2].set_title("MIL attention (not GT morphology)")
    axes[2].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(dest, dpi=140)
    plt.close(fig)


def list_jom_images(images_dir: Path, metadata_csv: Path | None = None) -> list[Path]:
    images_dir = Path(images_dir)
    if metadata_csv is not None and Path(metadata_csv).is_file():
        with Path(metadata_csv).open(newline="", encoding="utf-8-sig") as handle:
            names = [row["filename"].strip() for row in csv.DictReader(handle)]
        paths = []
        missing = []
        for name in names:
            path = images_dir / name
            if path.is_file():
                paths.append(path)
            else:
                missing.append(name)
        if missing:
            raise FileNotFoundError(f"Metadata images missing from disk: {missing[:5]}")
        return paths
    return sorted(images_dir.glob("*.jpg"))


def ensure_patches_for_parents(
    parent_filenames: list[str],
    images_dir: Path,
    patch_dir: Path,
    existing_manifest: list[dict],
    grid_rows: int = 3,
    grid_cols: int = 3,
) -> list[dict]:
    by_parent = {row["parent_image"] for row in existing_manifest}
    manifest = list(existing_manifest)
    for filename in parent_filenames:
        if filename in by_parent:
            continue
        image_path = Path(images_dir) / filename
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        created = extract_patches_for_image(
            image_path,
            filename,
            Path(patch_dir),
            grid_rows=grid_rows,
            grid_cols=grid_cols,
        )
        for row in created:
            row["image_id"] = ""
            for name in LABEL_NAMES:
                row[f"parent_{name}"] = ""
            manifest.append(row)
    return manifest


class InferenceBagDataset(Dataset):
    def __init__(self, parent_filenames: list[str], patch_manifest: list[dict], transform=None):
        self.transform = transform or eval_transform()
        by_parent: dict[str, list[dict]] = {}
        for patch in patch_manifest:
            by_parent.setdefault(patch["parent_image"], []).append(patch)
        self.bags = []
        for filename in parent_filenames:
            patches = sorted(
                by_parent[filename],
                key=lambda row: (int(row["row"]), int(row["col"])),
            )
            if not patches:
                raise ValueError(f"No patches for {filename}")
            self.bags.append({"filename": filename, "patches": patches})

    def __len__(self) -> int:
        return len(self.bags)

    def __getitem__(self, index: int):
        bag = self.bags[index]
        tensors = []
        for patch in bag["patches"]:
            with Image.open(patch["patch_path"]) as source:
                image = source.convert("RGB")
            tensors.append(self.transform(image))
        return {
            "patches": torch.stack(tensors, dim=0),
            "filename": bag["filename"],
            "parent_image": bag["filename"],
            "image_id": "",
            "labels": torch.zeros(len(LABEL_NAMES), dtype=torch.float32),
        }


def write_readme(output_dir: Path) -> None:
    text = """# Experiment 5 — MIL multi-label morphology

Attention-based Multiple Instance Learning for four parent-level morphology labels:

- dimple
- faceted
- inter_granular (CSV column `inter-granular`)
- tear

## Rules

- Labels belong to the original parent image only.
- Patches are bag members, not independent labelled samples.
- Outputs use independent sigmoid probabilities (not softmax over labels).
- Softmax is used only across patches inside one bag for attention.
- Train/validation splits are by parent image.
- This experiment does not predict brittle / ductile / mixed.
- Ground-truth `morphology_labels.csv` is never overwritten.
- Attention maps are not morphology ground truth.

## Outputs

See checkpoints/, cross_validation/, attention_maps/, predictions/, and config.json.
"""
    (Path(output_dir) / "README.md").write_text(text, encoding="utf-8")


def default_config(experiment_dir: Path) -> dict:
    return {
        "experiment": "experiment_5_mil_morphology",
        "seed": SEED,
        "device": pick_device(),
        "grid_rows": 3,
        "grid_cols": 3,
        "image_size": IMAGE_SIZE,
        "batch_size": 2,
        "epochs": 25,
        "patience": 5,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "stage2_epochs": 5,
        "stage2_lr": 1e-5,
        "n_folds": 5,
        "threshold": 0.5,
        "prefer_simsiam_checkpoint": True,
        "use_pos_weight": True,
        "attention_hidden": 128,
        "expected_labelled_count": EXPECTED_LABELLED_COUNT,
        "label_csv": str(
            experiment_dir / "outputs" / "experiment_4_morphology" / "morphology_labels.csv"
        ),
        "images_dir": str(experiment_dir / "images"),
        "metadata_csv": str(experiment_dir / "metadata.csv"),
        "output_dir": str(experiment_dir / "outputs" / "experiment_5_mil_morphology"),
        "notes": [
            "Parent-level multi-label MIL.",
            "Do not treat attention overlays as ground-truth morphology maps.",
            "Do not copy parent labels onto individual patches for supervised patch loss.",
        ],
    }
