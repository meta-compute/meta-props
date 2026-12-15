"""Experiment 6: frozen TinyViT linear probe for dominant morphology (few-shot).

Primary protocol (nanowire-style):
  freeze encoder -> cache one embedding per original image -> linear classifier.

SimSiam adaptation used all 198 unlabelled JOM images, so labelled hold-outs may
already have entered unsupervised adaptation. Treat results as transductive
domain-adaptation evaluation, not a fully inductive test.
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
    EXPERIMENT_6_FEWSHOT_LINEAR_PROBE,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGES_DIR,
    PRELIMINARY_DOMINANT_ANNOTATIONS_CSV,
    SEED,
    SIMSIAM_ADAPTED_ENCODER,
)
from fracture_representation.mil_morphology import pick_device
from fracture_representation.model import eval_transform, load_frozen_tinyvit
from fracture_representation.simsiam import backbone_features


DEFAULT_DOMINANT_CLASSES = (
    "dimple_dominated",
    "faceted_dominated",
    "intergranular_dominated",
    "tearing_dominated",
    "mixed",
    "unclear",
)

BUDGET_FLAGS = {
    40: "included_in_40",
    120: "included_in_120",
    198: "included_in_all_198",
}

TRANSDUCTIVE_NOTE = (
    "The SimSiam encoder was adapted on all 198 unlabelled JOM images. "
    "Held-out labelled images may already have contributed to unsupervised "
    "adaptation. This is a transductive domain-adaptation evaluation, not a "
    "fully inductive test. A strict inductive redo would re-run SimSiam inside "
    "each training fold without held-out images."
)


@dataclass(frozen=True)
class AnnotationRow:
    sample_id: str
    filename: str
    image_path: Path
    dominant_morphology: str
    dimple_visible: str
    facets_visible: str
    intergranular_evidence: str
    tearing_ridges_visible: str
    confidence: str
    visual_evidence: str
    review_status: str
    included_in_40: bool
    included_in_120: bool
    included_in_all_198: bool
    sampling_stratum: str


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_experiment_dir(explicit: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    candidates.extend(
        [
            Path("/kaggle/working/meta-props/experiments/fracture_cluster"),
            Path.cwd(),
            Path.cwd() / "experiments" / "fracture_cluster",
            Path(__file__).resolve().parents[1],
        ]
    )
    for path in candidates:
        if (path / "fracture_representation").is_dir() and (path / "images").is_dir():
            return path.resolve()
    raise FileNotFoundError(
        "Could not locate experiments/fracture_cluster "
        "(need fracture_representation/ and images/)."
    )


def _truthy(value: str | int | float | bool) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _visibility_to_text(value: str) -> str:
    raw = str(value).strip().lower()
    if raw in {"1", "1.0", "yes", "y", "true"}:
        return "yes"
    if raw in {"0", "0.0", "no", "n", "false"}:
        return "no"
    return "uncertain"


def _filename_from_archive(path_value: str) -> str:
    return Path(str(path_value).replace("\\", "/")).name


def load_preliminary_annotations(
    annotation_csv: Path,
    images_dir: Path,
    class_names: tuple[str, ...] | list[str] = DEFAULT_DOMINANT_CLASSES,
) -> dict:
    """Load the provided preliminary CSV. Does not modify the source file."""
    annotation_csv = Path(annotation_csv)
    images_dir = Path(images_dir)
    if not annotation_csv.is_file():
        raise FileNotFoundError(annotation_csv)
    if not images_dir.is_dir():
        raise FileNotFoundError(images_dir)

    with annotation_csv.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No header in {annotation_csv}")
        required = {
            "sample_id",
            "original_archive_path",
            "included_in_40",
            "included_in_120",
            "included_in_all_198",
            "dominant_morphology",
            "dimple_visible",
            "facets_visible",
            "intergranular_evidence",
            "tearing_ridges_visible",
            "confidence",
            "visual_evidence",
            "review_status",
        }
        missing_cols = sorted(required - set(reader.fieldnames))
        if missing_cols:
            raise ValueError(f"Annotation CSV missing columns: {missing_cols}")
        raw_rows = list(reader)

    if len(raw_rows) != 198:
        raise ValueError(f"Expected 198 annotation rows, found {len(raw_rows)}")

    allowed = set(class_names)
    records: list[AnnotationRow] = []
    seen_ids: set[str] = set()
    seen_files: set[str] = set()
    blank_labels = []

    for row in raw_rows:
        sample_id = row["sample_id"].strip()
        filename = _filename_from_archive(row["original_archive_path"])
        label = row["dominant_morphology"].strip()
        if not sample_id:
            raise ValueError("Blank sample_id in annotations")
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id: {sample_id}")
        if filename in seen_files:
            raise ValueError(f"Duplicate filename: {filename}")
        if not label:
            blank_labels.append(sample_id)
            continue
        if label not in allowed:
            raise ValueError(
                f"{sample_id}: dominant_morphology {label!r} not in configured classes {sorted(allowed)}"
            )
        image_path = images_dir / filename
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found for {sample_id}: {image_path}")

        confidence = row["confidence"].strip().lower()
        if confidence not in {"high", "medium", "low"}:
            raise ValueError(f"{sample_id}: invalid confidence {confidence!r}")

        seen_ids.add(sample_id)
        seen_files.add(filename)
        records.append(
            AnnotationRow(
                sample_id=sample_id,
                filename=filename,
                image_path=image_path,
                dominant_morphology=label,
                dimple_visible=_visibility_to_text(row["dimple_visible"]),
                facets_visible=_visibility_to_text(row["facets_visible"]),
                intergranular_evidence=_visibility_to_text(row["intergranular_evidence"]),
                tearing_ridges_visible=_visibility_to_text(row["tearing_ridges_visible"]),
                confidence=confidence,
                visual_evidence=row.get("visual_evidence") or "",
                review_status=row.get("review_status") or "",
                included_in_40=_truthy(row["included_in_40"]),
                included_in_120=_truthy(row["included_in_120"]),
                included_in_all_198=_truthy(row["included_in_all_198"]),
                sampling_stratum=(row.get("sampling_stratum") or "").strip(),
            )
        )

    if blank_labels:
        raise ValueError(
            "Blank dominant_morphology for samples (not silently labelled): "
            + ", ".join(blank_labels[:10])
        )

    n40 = sum(r.included_in_40 for r in records)
    n120 = sum(r.included_in_120 for r in records)
    n198 = sum(r.included_in_all_198 for r in records)
    if n40 != 40 or n120 != 120 or n198 != 198:
        raise ValueError(
            f"Budget flags unexpected: included_in_40={n40}, "
            f"included_in_120={n120}, included_in_all_198={n198}"
        )

    # Cumulative check
    for row in records:
        if row.included_in_40 and not row.included_in_120:
            raise ValueError(f"{row.sample_id}: in 40-set but not 120-set")
        if row.included_in_120 and not row.included_in_all_198:
            raise ValueError(f"{row.sample_id}: in 120-set but not all-198")

    present_classes = sorted({r.dominant_morphology for r in records})
    class_counts = {
        name: sum(r.dominant_morphology == name for r in records) for name in class_names
    }
    return {
        "source_csv": str(annotation_csv),
        "n_records": len(records),
        "records": records,
        "class_names": list(class_names),
        "present_classes": present_classes,
        "class_counts_all": class_counts,
        "budget_counts": {"40": n40, "120": n120, "198": n198},
        "source_csv_unchanged": True,
    }


def write_normalized_annotation_tables(records: list[AnnotationRow], output_dir: Path) -> dict:
    """Write the experiment annotation table without altering the source CSV."""
    ann_dir = Path(output_dir) / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    dominant_path = ann_dir / "dominant_morphology_annotations.csv"
    visibility_path = ann_dir / "feature_visibility_annotations.csv"

    dominant_fields = [
        "sample_id",
        "filename",
        "dominant_morphology",
        "dimple_visible",
        "facets_visible",
        "intergranular_evidence",
        "tearing_ridges_visible",
        "confidence",
        "visual_evidence",
        "review_status",
        "included_in_40",
        "included_in_120",
        "included_in_all_198",
        "sampling_stratum",
    ]
    with dominant_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=dominant_fields)
        writer.writeheader()
        for row in records:
            writer.writerow(
                {
                    "sample_id": row.sample_id,
                    "filename": row.filename,
                    "dominant_morphology": row.dominant_morphology,
                    "dimple_visible": row.dimple_visible,
                    "facets_visible": row.facets_visible,
                    "intergranular_evidence": row.intergranular_evidence,
                    "tearing_ridges_visible": row.tearing_ridges_visible,
                    "confidence": row.confidence,
                    "visual_evidence": row.visual_evidence,
                    "review_status": row.review_status,
                    "included_in_40": int(row.included_in_40),
                    "included_in_120": int(row.included_in_120),
                    "included_in_all_198": int(row.included_in_all_198),
                    "sampling_stratum": row.sampling_stratum,
                }
            )

    visibility_fields = [
        "sample_id",
        "filename",
        "dimple_visible",
        "facets_visible",
        "intergranular_evidence",
        "tearing_ridges_visible",
        "confidence",
        "review_status",
    ]
    with visibility_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=visibility_fields)
        writer.writeheader()
        for row in records:
            writer.writerow(
                {
                    "sample_id": row.sample_id,
                    "filename": row.filename,
                    "dimple_visible": row.dimple_visible,
                    "facets_visible": row.facets_visible,
                    "intergranular_evidence": row.intergranular_evidence,
                    "tearing_ridges_visible": row.tearing_ridges_visible,
                    "confidence": row.confidence,
                    "review_status": row.review_status,
                }
            )

    return {
        "dominant_morphology_annotations": str(dominant_path),
        "feature_visibility_annotations": str(visibility_path),
    }


def budget_records(records: list[AnnotationRow], budget: int) -> list[AnnotationRow]:
    if budget not in BUDGET_FLAGS:
        raise ValueError(f"Unsupported budget {budget}")
    attr = {
        40: "included_in_40",
        120: "included_in_120",
        198: "included_in_all_198",
    }[budget]
    selected = [row for row in records if getattr(row, attr)]
    if len(selected) != budget:
        raise ValueError(f"Budget {budget} selected {len(selected)} rows")
    return selected


def class_counts(records: list[AnnotationRow], class_names: list[str]) -> dict[str, int]:
    return {name: sum(r.dominant_morphology == name for r in records) for name in class_names}


def resolve_encoder_checkpoint(experiment_dir: Path, which: str = "simsiam") -> Path:
    simsiam = (
        experiment_dir
        / "outputs"
        / "experiment_3_2_simsiam"
        / "checkpoints"
        / "adapted_tinyvit_encoder.pth"
    )
    zenodo = experiment_dir / "models" / "tinyvit_21m_finetune_best.pth"
    if which == "simsiam":
        if simsiam.is_file():
            return simsiam
        if SIMSIAM_ADAPTED_ENCODER.is_file():
            return SIMSIAM_ADAPTED_ENCODER
        raise FileNotFoundError("SimSiam-adapted TinyViT checkpoint not found")
    if which == "original":
        if zenodo.is_file():
            return zenodo
        if CHECKPOINT.is_file():
            return CHECKPOINT
        raise FileNotFoundError("Original Zenodo TinyViT checkpoint not found")
    raise ValueError(f"Unknown encoder choice: {which}")


def load_frozen_encoder(checkpoint_path: Path, device: str | None = None):
    device = pick_device(device)
    model, info = load_frozen_tinyvit(Path(checkpoint_path), device=device)
    info["checkpoint_source"] = str(checkpoint_path)
    info["frozen"] = True
    info["uses_old_brittle_ductile_head"] = False
    info["uses_simsiam_projection_head"] = False
    info["feature"] = (
        "backbone forward_head(pre_logits=True); "
        "classification head and SimSiam proj/pred heads bypassed"
    )
    return model, info


@torch.no_grad()
def extract_embeddings(
    records: list[AnnotationRow],
    encoder: nn.Module,
    device: str,
    batch_size: int = 8,
) -> tuple[np.ndarray, list[dict]]:
    """One embedding per original image. Encoder stays frozen/eval."""
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    transform = eval_transform()
    meta_rows: list[dict] = []
    vectors: list[np.ndarray] = []

    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        tensors = []
        for row in batch:
            with Image.open(row.image_path) as source:
                image = source.convert("RGB")
            tensors.append(transform(image))
        images = torch.stack(tensors, dim=0).to(device)
        features = backbone_features(encoder, images).detach().cpu().numpy().astype(np.float32)
        for offset, row in enumerate(batch):
            vectors.append(features[offset])
            meta_rows.append(
                {
                    "sample_id": row.sample_id,
                    "filename": row.filename,
                    "dominant_morphology": row.dominant_morphology,
                    "included_in_40": int(row.included_in_40),
                    "included_in_120": int(row.included_in_120),
                    "included_in_all_198": int(row.included_in_all_198),
                    "embedding_row": start + offset,
                }
            )
        print(f"embedded {min(start + batch_size, len(records))} / {len(records)}", flush=True)

    return np.stack(vectors, axis=0), meta_rows


def save_embedding_cache(
    output_dir: Path,
    name: str,
    embeddings: np.ndarray,
    meta_rows: list[dict],
    checkpoint_path: Path,
    encoder_info: dict,
) -> dict:
    emb_dir = Path(output_dir) / "embeddings" / name
    emb_dir.mkdir(parents=True, exist_ok=True)
    npy_path = emb_dir / "embeddings.npy"
    meta_path = emb_dir / "embeddings_meta.csv"
    info_path = emb_dir / "embedding_info.json"
    np.save(npy_path, embeddings)
    with meta_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(meta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(meta_rows)
    info = {
        "name": name,
        "n_images": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "checkpoint": str(checkpoint_path),
        "encoder_info": encoder_info,
        "preprocessing": {
            "resize": [IMAGE_SIZE, IMAGE_SIZE],
            "normalize_mean": list(IMAGENET_MEAN),
            "normalize_std": list(IMAGENET_STD),
            "color": "RGB",
        },
        "one_embedding_per_original_image": True,
        "patches_used": False,
        "condition_magnification_as_features": False,
        "transductive_note": TRANSDUCTIVE_NOTE if "simsiam" in name else None,
    }
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return {"embeddings_npy": str(npy_path), "meta_csv": str(meta_path), "info_json": str(info_path)}


def load_embedding_cache(output_dir: Path, name: str) -> tuple[np.ndarray, list[dict], dict]:
    emb_dir = Path(output_dir) / "embeddings" / name
    embeddings = np.load(emb_dir / "embeddings.npy")
    with (emb_dir / "embeddings_meta.csv").open(newline="", encoding="utf-8") as handle:
        meta_rows = list(csv.DictReader(handle))
    info = json.loads((emb_dir / "embedding_info.json").read_text(encoding="utf-8"))
    if len(meta_rows) != len(embeddings):
        raise RuntimeError("Embedding meta row count does not match embeddings.npy")
    return embeddings, meta_rows, info


def make_identical_folds(
    records: list[AnnotationRow],
    n_splits: int = 5,
    seed: int = SEED,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict]:
    """Stratified folds over all annotated images; reused across budgets."""
    from sklearn.model_selection import StratifiedKFold, KFold

    y = np.asarray([r.dominant_morphology for r in records])
    indices = np.arange(len(records))
    info: dict = {"n_splits_requested": n_splits}

    # Drop empty configured classes for stratification.
    present, counts = np.unique(y, return_counts=True)
    min_count = int(counts.min()) if len(counts) else 0
    n_splits_use = min(n_splits, min_count) if min_count >= 2 else 0
    splits: list[tuple[np.ndarray, np.ndarray]] = []

    if n_splits_use >= 2:
        try:
            skf = StratifiedKFold(n_splits=n_splits_use, shuffle=True, random_state=seed)
            splits = [(np.asarray(tr), np.asarray(va)) for tr, va in skf.split(indices, y)]
            info["method"] = "stratified_kfold"
            info["n_splits_used"] = n_splits_use
        except ValueError as exc:
            info["stratified_error"] = f"{type(exc).__name__}: {exc}"

    if not splits:
        n_splits_use = min(n_splits, max(2, len(records) // 5))
        kf = KFold(n_splits=n_splits_use, shuffle=True, random_state=seed)
        splits = [(np.asarray(tr), np.asarray(va)) for tr, va in kf.split(indices)]
        info["method"] = "kfold_fallback_not_stratified"
        info["n_splits_used"] = n_splits_use
        info["limitation"] = (
            "Class counts were too small for reliable stratified folds; "
            "used plain K-fold. Per-fold class balance may vary."
        )

    info["fold_class_counts"] = []
    for fold_id, (train_idx, val_idx) in enumerate(splits, start=1):
        train_labels = y[train_idx]
        val_labels = y[val_idx]
        info["fold_class_counts"].append(
            {
                "fold": fold_id,
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
                "train": {cls: int((train_labels == cls).sum()) for cls in present},
                "val": {cls: int((val_labels == cls).sum()) for cls in present},
            }
        )
    return splits, info


class LinearProbe(nn.Module):
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class EmbeddingDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]


def fit_standardizer(train_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_standardizer(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float32)


def train_linear_probe(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    n_classes: int,
    device: str,
    epochs: int = 200,
    lr: float = 1e-2,
    weight_decay: float = 1e-3,
    patience: int = 20,
    checkpoint_path: Path | None = None,
) -> dict:
    mean, std = fit_standardizer(train_x)
    train_xs = apply_standardizer(train_x, mean, std)
    val_xs = apply_standardizer(val_x, mean, std)

    model = LinearProbe(train_xs.shape[1], n_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_loader = DataLoader(
        EmbeddingDataset(train_xs, train_y),
        batch_size=min(32, max(1, len(train_xs))),
        shuffle=True,
    )
    val_loader = DataLoader(
        EmbeddingDataset(val_xs, val_y),
        batch_size=min(64, max(1, len(val_xs))),
        shuffle=False,
    )

    best_val = float("inf")
    best_state = None
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        count = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(yb)
            count += len(yb)
        train_loss = total / max(1, count)

        model.eval()
        total = 0.0
        count = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                loss = criterion(model(xb), yb)
                total += float(loss.detach()) * len(yb)
                count += len(yb)
        val_loss = total / max(1, count)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            stale = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is None:
        raise RuntimeError("Linear probe training produced no checkpoint")
    model.load_state_dict(best_state)
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": best_state,
                "mean": mean,
                "std": std,
                "n_classes": n_classes,
                "best_val_loss": best_val,
            },
            checkpoint_path,
        )
    return {
        "model": model,
        "mean": mean,
        "std": std,
        "best_val_loss": best_val,
        "history": history,
        "checkpoint": None if checkpoint_path is None else str(checkpoint_path),
    }


@torch.no_grad()
def predict_linear_probe(
    model: LinearProbe,
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    class_names: list[str],
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    xs = apply_standardizer(x, mean, std)
    logits = model(torch.tensor(xs, dtype=torch.float32, device=device))
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    pred_idx = probs.argmax(axis=1)
    return pred_idx, probs


def evaluate_multiclass(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
    )

    labels = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = {}
    for name in class_names:
        values = report.get(name, {})
        per_class[name] = {
            "precision": float(values.get("precision", 0.0)),
            "recall": float(values.get("recall", 0.0)),
            "f1": float(values.get("f1-score", 0.0)),
            "support": int(values.get("support", 0)),
        }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)
        ),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def save_confusion_matrix(matrix: list[list[int]], class_names: list[str], path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for (i, j), value in np.ndenumerate(arr):
        ax.text(j, i, int(value), ha="center", va="center", fontsize=8)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_learning_curve(summary_rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    budgets = [row["budget"] for row in summary_rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].errorbar(
        budgets,
        [row["macro_f1_mean"] for row in summary_rows],
        yerr=[row["macro_f1_std"] for row in summary_rows],
        marker="o",
        capsize=4,
    )
    axes[0].set_title("Macro F1 vs labelled budget")
    axes[0].set_xlabel("labelled images")
    axes[0].set_ylabel("macro F1")
    axes[1].errorbar(
        budgets,
        [row["balanced_accuracy_mean"] for row in summary_rows],
        yerr=[row["balanced_accuracy_std"] for row in summary_rows],
        marker="o",
        capsize=4,
        color="#c45c26",
    )
    axes[1].set_title("Balanced accuracy vs labelled budget")
    axes[1].set_xlabel("labelled images")
    axes[1].set_ylabel("balanced accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_per_class_f1(summary: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    class_names = summary["class_names"]
    budgets = summary["budgets"]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(class_names))
    width = 0.25
    for i, budget in enumerate(budgets):
        means = [summary["per_class_f1"][str(budget)][name]["mean"] for name in class_names]
        stds = [summary["per_class_f1"][str(budget)][name]["std"] for name in class_names]
        ax.bar(x + (i - 1) * width, means, width, yerr=stds, capsize=3, label=f"n={budget}")
    ax.set_xticks(x, class_names, rotation=30, ha="right")
    ax.set_ylabel("F1")
    ax.set_title("Per-class F1 across labelled budgets")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def label_indices(records: list[AnnotationRow], class_to_idx: dict[str, int]) -> np.ndarray:
    return np.asarray([class_to_idx[r.dominant_morphology] for r in records], dtype=np.int64)


def run_budget_cv(
    records: list[AnnotationRow],
    embeddings: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    class_names: list[str],
    budget: int,
    encoder_name: str,
    output_dir: Path,
    device: str,
    epochs: int = 200,
    lr: float = 1e-2,
    weight_decay: float = 1e-3,
    patience: int = 20,
) -> dict:
    """Identical outer folds; train only on fold-train ∩ budget set."""
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    y_all = label_indices(records, class_to_idx)
    budget_mask = np.asarray(
        [
            (
                row.included_in_40
                if budget == 40
                else row.included_in_120
                if budget == 120
                else row.included_in_all_198
            )
            for row in records
        ],
        dtype=bool,
    )

    exp_dir = Path(output_dir) / f"experiment_{budget if budget != 198 else 'all'}" / encoder_name
    pred_dir = exp_dir / "predictions"
    ckpt_dir = exp_dir / "checkpoints"
    cm_dir = Path(output_dir) / "plots" / "confusion_matrices" / encoder_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    fold_metrics = []
    all_pred_rows = []
    histories = []

    for fold_id, (train_idx, val_idx) in enumerate(folds, start=1):
        train_budget_idx = np.asarray([i for i in train_idx if budget_mask[i]], dtype=int)
        if len(train_budget_idx) == 0:
            raise RuntimeError(f"Budget {budget} fold {fold_id}: empty nested train set")

        train_x = embeddings[train_budget_idx]
        train_y = y_all[train_budget_idx]
        val_x = embeddings[val_idx]
        val_y = y_all[val_idx]

        train_counts = {
            name: int((train_y == class_to_idx[name]).sum()) for name in class_names
        }
        missing = [name for name, count in train_counts.items() if count == 0 and any(y_all == class_to_idx[name])]
        result = train_linear_probe(
            train_x,
            train_y,
            val_x,
            val_y,
            n_classes=len(class_names),
            device=device,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            checkpoint_path=ckpt_dir / f"fold_{fold_id}.pth",
        )
        pred_idx, probs = predict_linear_probe(
            result["model"],
            val_x,
            result["mean"],
            result["std"],
            class_names,
            device,
        )
        metrics = evaluate_multiclass(val_y, pred_idx, class_names)
        metrics["fold"] = fold_id
        metrics["n_train_budget"] = int(len(train_budget_idx))
        metrics["n_val"] = int(len(val_idx))
        metrics["train_class_counts"] = train_counts
        metrics["train_missing_classes"] = missing
        metrics["best_val_loss"] = result["best_val_loss"]
        fold_metrics.append(metrics)
        save_confusion_matrix(
            metrics["confusion_matrix"],
            class_names,
            cm_dir / f"budget{budget}_fold{fold_id}.png",
            title=f"{encoder_name} budget={budget} fold={fold_id}",
        )
        for h in result["history"]:
            histories.append({"fold": fold_id, **h})

        for local_i, global_i in enumerate(val_idx):
            row = records[int(global_i)]
            pred_row = {
                "fold": fold_id,
                "budget": budget,
                "encoder": encoder_name,
                "sample_id": row.sample_id,
                "filename": row.filename,
                "true_label": row.dominant_morphology,
                "pred_label": class_names[int(pred_idx[local_i])],
            }
            for c_i, name in enumerate(class_names):
                pred_row[f"prob_{name}"] = float(probs[local_i, c_i])
            all_pred_rows.append(pred_row)

        print(
            f"[{encoder_name}] budget={budget} fold={fold_id} "
            f"train={len(train_budget_idx)} val={len(val_idx)} "
            f"macro_f1={metrics['macro_f1']:.3f}",
            flush=True,
        )

    def _agg(key: str) -> tuple[float, float]:
        vals = [m[key] for m in fold_metrics]
        return float(np.mean(vals)), float(np.std(vals))

    macro_mean, macro_std = _agg("macro_f1")
    bal_mean, bal_std = _agg("balanced_accuracy")
    acc_mean, acc_std = _agg("accuracy")
    w_mean, w_std = _agg("weighted_f1")

    per_class_f1 = {}
    for name in class_names:
        vals = [m["per_class"][name]["f1"] for m in fold_metrics]
        per_class_f1[name] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    summary = {
        "encoder": encoder_name,
        "budget": budget,
        "n_folds": len(folds),
        "class_names": class_names,
        "budget_class_counts": class_counts(budget_records(records, budget), class_names),
        "accuracy_mean": acc_mean,
        "accuracy_std": acc_std,
        "balanced_accuracy_mean": bal_mean,
        "balanced_accuracy_std": bal_std,
        "macro_f1_mean": macro_mean,
        "macro_f1_std": macro_std,
        "weighted_f1_mean": w_mean,
        "weighted_f1_std": w_std,
        "per_class_f1": per_class_f1,
        "fold_metrics": fold_metrics,
        "transductive_note": TRANSDUCTIVE_NOTE if encoder_name.startswith("simsiam") else None,
        "protocol": (
            "Identical outer folds over all annotated images; "
            "train subset = fold-train intersect labelled budget; "
            "encoder frozen; linear probe only."
        ),
    }

    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (pred_dir / "oof_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_pred_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_pred_rows)
    with (exp_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["fold", "epoch", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(histories)
    with (exp_dir / "fold_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "fold",
            "n_train_budget",
            "n_val",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "weighted_f1",
            "best_val_loss",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for m in fold_metrics:
            writer.writerow({k: m[k] for k in fields})

    return summary


def write_readme(output_dir: Path) -> None:
    text = f"""# Experiment 6 — Few-shot linear probe on frozen TinyViT

Primary protocol (nanowire-style downstream classification):

1. Load SimSiam-adapted TinyViT (or original Zenodo TinyViT for comparison).
2. Freeze the encoder.
3. Extract one backbone embedding per original SEM image.
4. Train a linear classifier on frozen embeddings.
5. Compare labelled budgets 40 / 120 / 198 with identical outer folds.

## Important

{TRANSDUCTIVE_NOTE}

- Do not use K=4 cluster IDs as morphology labels.
- Do not use condition or magnification as classifier inputs.
- Do not convert old binary multi-labels into dominant morphology.
- Primary experiment does not fine-tune TinyViT.
"""
    (Path(output_dir) / "README.md").write_text(text, encoding="utf-8")


def default_config(experiment_dir: Path) -> dict:
    return {
        "experiment": "experiment_6_fewshot_linear_probe",
        "seed": SEED,
        "device": pick_device(),
        "batch_size_embed": 16 if torch.cuda.is_available() else 8,
        "n_folds": 5,
        "budgets": [40, 120, 198],
        "class_names": list(DEFAULT_DOMINANT_CLASSES),
        "linear_probe": {
            "epochs": 200,
            "lr": 1e-2,
            "weight_decay": 1e-3,
            "patience": 20,
        },
        "run_original_encoder_comparison": True,
        "run_optional_finetune_comparison": False,
        "annotation_csv": str(
            experiment_dir / "JOM_all_198_preliminary_morphology_annotations.csv"
        ),
        "images_dir": str(experiment_dir / "images"),
        "output_dir": str(experiment_dir / "outputs" / "experiment_6_fewshot_linear_probe"),
        "transductive_note": TRANSDUCTIVE_NOTE,
        "primary_protocol": "frozen_encoder_linear_probe",
    }
