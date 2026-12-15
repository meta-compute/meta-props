"""Nanowire-style multi-label morphology probe on frozen TinyViT features.

Compares original Zenodo TinyViT vs SimSiam-adapted JOM TinyViT.
Uses backbone forward_head(pre_logits=True) only — never brittle/ductile
logits or SimSiam proj/pred heads.

SimSiam was adapted on all 198 JOM images → transductive domain adaptation.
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

from fracture_representation.config import (
    CHECKPOINT,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PRELIMINARY_DOMINANT_ANNOTATIONS_CSV,
    SEED,
    SIMSIAM_ADAPTED_ENCODER,
)
from fracture_representation.mil_morphology import backbone_features, pick_device
from fracture_representation.model import eval_transform, load_frozen_tinyvit

# Internal names <-> CSV visibility columns (CSV never rewritten)
MORPHOLOGY_NAMES = ("dimple", "faceted", "intergranular", "tear")
CSV_VISIBILITY_COLUMNS = (
    "dimple_visible",
    "facets_visible",
    "intergranular_evidence",
    "tearing_ridges_visible",
)
LABEL_CSV_TO_INTERNAL = dict(zip(CSV_VISIBILITY_COLUMNS, MORPHOLOGY_NAMES))

TARGET_BUDGETS = (1, 2, 4, 8, 16, 32)  # plus "all"
DEFAULT_N_SEEDS = 20
DEFAULT_TRAIN_SIZE = 0.7
DEFAULT_VAL_SIZE = 0.1
DEFAULT_TEST_SIZE = 0.2
DEFAULT_SPLIT_SEED = 42

TRANSDUCTIVE_NOTE = (
    "The SimSiam encoder was adapted on all 198 unlabelled JOM images. "
    "Held-out classifier test images were already seen during self-supervised "
    "adaptation. This is TRANSDUCTIVE domain adaptation, not a fully inductive "
    "test. A strict inductive redo would re-run SimSiam without test images."
)


@dataclass(frozen=True)
class MultiLabelRow:
    sample_id: str
    filename: str
    image_path: Path
    labels: dict[str, int]  # morphology -> 0/1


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


def resolve_output_dir(experiment_dir: Path) -> Path:
    """New experiment folder under fracture_cluster (not under outputs/)."""
    return Path(experiment_dir) / "nanowire_style_jom_morphology"


def _filename_from_archive(path_value: str) -> str:
    return Path(str(path_value).replace("\\", "/")).name


def _binary_01(value: object, sample_id: str, column: str) -> int:
    raw = str(value).strip()
    if raw in {"1", "1.0"}:
        return 1
    if raw in {"0", "0.0"}:
        return 0
    raise ValueError(f"{sample_id}: {column}={value!r} is not 0/1 (no -1 allowed)")


def load_multilabel_annotations(
    annotation_csv: Path,
    images_dir: Path,
    expected_count: int = 198,
) -> dict:
    """Load all-198 multi-label visibility annotations. Does not modify the CSV."""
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
        required = {"sample_id", "original_archive_path", *CSV_VISIBILITY_COLUMNS}
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise ValueError(f"Annotation CSV missing columns: {missing}")
        raw_rows = list(reader)

    if len(raw_rows) != expected_count:
        raise ValueError(f"Expected {expected_count} rows, found {len(raw_rows)}")

    records: list[MultiLabelRow] = []
    seen_ids: set[str] = set()
    seen_files: set[str] = set()
    missing_images: list[str] = []

    for row in raw_rows:
        sample_id = row["sample_id"].strip()
        filename = _filename_from_archive(row["original_archive_path"])
        if not sample_id:
            raise ValueError("Blank sample_id")
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id: {sample_id}")
        if filename in seen_files:
            raise ValueError(f"Duplicate filename: {filename}")
        image_path = images_dir / filename
        if not image_path.is_file():
            missing_images.append(f"{sample_id}:{filename}")
            continue
        labels = {
            LABEL_CSV_TO_INTERNAL[col]: _binary_01(row[col], sample_id, col)
            for col in CSV_VISIBILITY_COLUMNS
        }
        seen_ids.add(sample_id)
        seen_files.add(filename)
        records.append(
            MultiLabelRow(
                sample_id=sample_id,
                filename=filename,
                image_path=image_path,
                labels=labels,
            )
        )

    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} images missing on disk (not silently dropped): "
            + "; ".join(missing_images[:10])
        )
    if len(records) != expected_count:
        raise ValueError(f"Matched {len(records)} images, expected {expected_count}")

    label_counts = {
        name: {
            "positive": int(sum(r.labels[name] == 1 for r in records)),
            "negative": int(sum(r.labels[name] == 0 for r in records)),
        }
        for name in MORPHOLOGY_NAMES
    }
    return {
        "records": records,
        "n_images": len(records),
        "label_counts": label_counts,
        "annotation_csv": str(annotation_csv),
        "images_dir": str(images_dir),
        "label_names": list(MORPHOLOGY_NAMES),
        "csv_columns": list(CSV_VISIBILITY_COLUMNS),
        "mutually_exclusive": False,
        "uses_condition_temperature_scale_as_labels": False,
        "uses_cluster_as_labels": False,
    }


def label_matrix(records: list[MultiLabelRow]) -> np.ndarray:
    return np.asarray(
        [[r.labels[name] for name in MORPHOLOGY_NAMES] for r in records],
        dtype=np.int64,
    )


def resolve_encoder_checkpoint(experiment_dir: Path, which: str) -> Path:
    simsiam = (
        Path(experiment_dir)
        / "outputs"
        / "experiment_3_2_simsiam"
        / "checkpoints"
        / "adapted_tinyvit_encoder.pth"
    )
    zenodo = Path(experiment_dir) / "models" / "tinyvit_21m_finetune_best.pth"
    if which == "simsiam":
        if simsiam.is_file():
            return simsiam
        if SIMSIAM_ADAPTED_ENCODER.is_file():
            return SIMSIAM_ADAPTED_ENCODER
        raise FileNotFoundError("SimSiam-adapted TinyViT checkpoint not found")
    if which in {"original", "zenodo"}:
        if zenodo.is_file():
            return zenodo
        if CHECKPOINT.is_file():
            return CHECKPOINT
        raise FileNotFoundError("Original Zenodo TinyViT checkpoint not found")
    raise ValueError(f"Unknown encoder: {which}")


def load_frozen_encoder(checkpoint_path: Path, device: str | None = None):
    """Load TinyViT; feature = forward_head(pre_logits=True)."""
    device = pick_device(device)
    model, info = load_frozen_tinyvit(Path(checkpoint_path), device=device)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info.update(
        {
            "checkpoint_source": str(checkpoint_path),
            "frozen": True,
            "n_parameters": int(n_params),
            "n_trainable_parameters": int(n_trainable),
            "uses_old_brittle_ductile_head": False,
            "uses_simsiam_projection_head": False,
            "uses_simsiam_prediction_head": False,
            "feature": (
                "backbone forward_head(pre_logits=True); "
                "classification head and SimSiam proj/pred heads bypassed"
            ),
            "missing_keys": [],
            "unexpected_keys": [],
            "load_strict": True,
        }
    )
    return model, info


@torch.no_grad()
def extract_features(
    records: list[MultiLabelRow],
    encoder: nn.Module,
    device: str,
    encoder_name: str,
    batch_size: int = 8,
) -> tuple[np.ndarray, list[dict]]:
    """One feature vector per original image. Encoder frozen/eval. No patches."""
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
        if not np.isfinite(features).all():
            bad = [batch[i].sample_id for i in range(len(batch)) if not np.isfinite(features[i]).all()]
            raise RuntimeError(f"Non-finite features for: {bad}")
        for offset, row in enumerate(batch):
            vectors.append(features[offset])
            meta = {
                "sample_id": row.sample_id,
                "filename": row.filename,
                "encoder_name": encoder_name,
                "feature_row": start + offset,
            }
            for name in MORPHOLOGY_NAMES:
                meta[name] = int(row.labels[name])
            meta_rows.append(meta)
        print(f"[{encoder_name}] {min(start + batch_size, len(records))} / {len(records)}", flush=True)

    X = np.stack(vectors, axis=0)
    ids = [m["sample_id"] for m in meta_rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate sample_id in feature meta")
    if len(ids) != len(records):
        raise RuntimeError(f"Feature count {len(ids)} != records {len(records)}")
    return X, meta_rows


def save_feature_cache(
    output_dir: Path,
    name: str,
    features: np.ndarray,
    meta_rows: list[dict],
    checkpoint_path: Path,
    encoder_info: dict,
) -> dict:
    feat_dir = Path(output_dir) / "features" / name
    feat_dir.mkdir(parents=True, exist_ok=True)
    npy_path = feat_dir / "features.npy"
    meta_path = feat_dir / "features_meta.csv"
    info_path = feat_dir / "feature_info.json"
    np.save(npy_path, features)
    with meta_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(meta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(meta_rows)
    info = {
        "name": name,
        "n_images": int(features.shape[0]),
        "feature_dim": int(features.shape[1]),
        "checkpoint": str(checkpoint_path),
        "encoder_info": encoder_info,
        "preprocessing": {
            "resize": [IMAGE_SIZE, IMAGE_SIZE],
            "normalize_mean": list(IMAGENET_MEAN),
            "normalize_std": list(IMAGENET_STD),
            "color": "RGB",
            "patches_used": False,
        },
        "transductive_note": TRANSDUCTIVE_NOTE if "simsiam" in name else None,
    }
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return {
        "features_npy": str(npy_path),
        "meta_csv": str(meta_path),
        "info_json": str(info_path),
        "feature_dim": int(features.shape[1]),
        "n_images": int(features.shape[0]),
    }


def load_feature_cache(output_dir: Path, name: str) -> tuple[np.ndarray, list[dict], dict]:
    feat_dir = Path(output_dir) / "features" / name
    features = np.load(feat_dir / "features.npy")
    with (feat_dir / "features_meta.csv").open(newline="", encoding="utf-8") as handle:
        meta_rows = list(csv.DictReader(handle))
    info = json.loads((feat_dir / "feature_info.json").read_text(encoding="utf-8"))
    if len(meta_rows) != len(features):
        raise RuntimeError("Feature meta row count does not match features.npy")
    return features, meta_rows, info


def _binary_partition(
    indices: np.ndarray,
    Y: np.ndarray,
    holdout_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Split indices into (keep, holdout) with multilabel-aware stratification."""
    from sklearn.model_selection import train_test_split

    indices = np.asarray(indices, dtype=np.int64)
    Y_sub = Y[indices]
    keep = holdout = None
    method = "random_shuffle_split_fallback"

    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

        splitter = MultilabelStratifiedShuffleSplit(
            n_splits=1, test_size=holdout_size, random_state=seed
        )
        keep_local, hold_local = next(splitter.split(np.arange(len(indices)), Y_sub))
        keep = indices[keep_local]
        holdout = indices[hold_local]
        method = "multilabel_stratified_shuffle_split"
    except Exception:
        keys = np.asarray(["".join(map(str, row)) for row in Y_sub])
        uniq, counts = np.unique(keys, return_counts=True)
        if len(uniq[counts < 2]) == 0 and len(uniq) >= 2:
            try:
                keep, holdout = train_test_split(
                    indices,
                    test_size=holdout_size,
                    random_state=seed,
                    stratify=keys,
                )
                method = "sklearn_stratify_label_string"
            except ValueError:
                keep = holdout = None
        if keep is None:
            keep, holdout = train_test_split(
                indices, test_size=holdout_size, random_state=seed, stratify=None
            )
            method = "random_shuffle_split_fallback"

    return np.asarray(keep, dtype=np.int64), np.asarray(holdout, dtype=np.int64), method


def _label_counts_for_indices(Y: np.ndarray, idx: np.ndarray) -> dict:
    return {
        name: {
            "positive": int(Y[idx, i].sum()),
            "negative": int((Y[idx, i] == 0).sum()),
        }
        for i, name in enumerate(MORPHOLOGY_NAMES)
    }


def make_fixed_train_test_split(
    records: list[MultiLabelRow],
    train_size: float = DEFAULT_TRAIN_SIZE,
    val_size: float = DEFAULT_VAL_SIZE,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SPLIT_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Fixed multilabel-aware 70/10/20 train/val/test split.

    Same splits reused for all budgets/encoders. Val is held out of label-budget
    training; primary metrics stay on test. Threshold stays 0.5 unless tuned on val.
    """
    total = train_size + val_size + test_size
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"train+val+test must sum to 1.0, got {total}")

    Y = label_matrix(records)
    indices = np.arange(len(records))
    info: dict = {
        "train_size": train_size,
        "val_size": val_size,
        "test_size": test_size,
        "seed": seed,
        "n_total": len(records),
    }

    # Step 1: carve test (20%) from all.
    rest_idx, test_idx, method_test = _binary_partition(
        indices, Y, holdout_size=test_size, seed=seed
    )
    # Step 2: from remaining (~80%), carve val so overall val ≈ 10%.
    val_fraction_of_rest = val_size / (train_size + val_size)
    train_idx, val_idx, method_val = _binary_partition(
        rest_idx, Y, holdout_size=val_fraction_of_rest, seed=seed + 1
    )

    train_idx = np.asarray(train_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)

    sets = [set(map(int, train_idx)), set(map(int, val_idx)), set(map(int, test_idx))]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise RuntimeError("Train/val/test leakage: overlapping indices")
    if len(train_idx) + len(val_idx) + len(test_idx) != len(records):
        raise RuntimeError("Split does not cover all images")

    methods = {method_test, method_val}
    if methods == {"multilabel_stratified_shuffle_split"}:
        info["method"] = "multilabel_stratified_70_10_20"
    elif "random_shuffle_split_fallback" in methods:
        info["method"] = "random_shuffle_70_10_20_fallback"
        info["limitation"] = (
            "Multilabel stratification unavailable or unstable; used unstratified "
            "splits. Train/val/test sets are still fixed across all runs."
        )
    else:
        info["method"] = "label_string_or_mixed_70_10_20"
    info["method_test_step"] = method_test
    info["method_val_step"] = method_val

    info["n_train"] = int(len(train_idx))
    info["n_val"] = int(len(val_idx))
    info["n_test"] = int(len(test_idx))
    info["train_label_counts"] = _label_counts_for_indices(Y, train_idx)
    info["val_label_counts"] = _label_counts_for_indices(Y, val_idx)
    info["test_label_counts"] = _label_counts_for_indices(Y, test_idx)
    return train_idx, val_idx, test_idx, info


def save_split_manifest(
    output_dir: Path,
    records: list[MultiLabelRow],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    split_info: dict,
) -> Path:
    path = Path(output_dir) / "split_manifest.csv"
    train_set = set(map(int, train_idx))
    val_set = set(map(int, val_idx))
    test_set = set(map(int, test_idx))
    rows = []
    for i, row in enumerate(records):
        if i in train_set:
            split = "train"
        elif i in val_set:
            split = "val"
        elif i in test_set:
            split = "test"
        else:
            raise RuntimeError(f"Index {i} missing from split")
        item = {
            "sample_id": row.sample_id,
            "filename": row.filename,
            "split": split,
            "index": i,
        }
        for name in MORPHOLOGY_NAMES:
            item[name] = int(row.labels[name])
        rows.append(item)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (Path(output_dir) / "split_info.json").write_text(
        json.dumps(split_info, indent=2), encoding="utf-8"
    )
    return path


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray, kind: str) -> float | None:
    """Return AUC or None when undefined (single class in y_true)."""
    if len(np.unique(y_true)) < 2:
        return None
    from sklearn.metrics import average_precision_score, roc_auc_score

    if kind == "roc":
        return float(roc_auc_score(y_true, y_score))
    if kind == "ap":
        return float(average_precision_score(y_true, y_score))
    raise ValueError(kind)


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    from sklearn.metrics import (
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    y_pred = (y_prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "average_precision": _safe_auc(y_true, y_prob, "ap"),
        "roc_auc": _safe_auc(y_true, y_prob, "roc"),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "n_test_pos": int(y_true.sum()),
        "n_test_neg": int((y_true == 0).sum()),
        "roc_auc_unavailable_reason": (
            None
            if _safe_auc(y_true, y_prob, "roc") is not None
            else "test set has only one class for this morphology"
        ),
    }


def sample_budget_indices(
    y_train: np.ndarray,
    train_idx: np.ndarray,
    morphology_index: int,
    budget: int | str,
    seed: int,
) -> tuple[np.ndarray | None, dict]:
    """Sample train indices for one morphology/budget. Returns absolute indices."""
    labels = y_train[:, morphology_index]
    pos_local = np.where(labels == 1)[0]
    neg_local = np.where(labels == 0)[0]
    meta = {
        "n_train_pos_available": int(len(pos_local)),
        "n_train_neg_available": int(len(neg_local)),
        "budget_requested": budget,
        "skipped": False,
        "skip_reason": None,
    }
    if len(pos_local) < 1 or len(neg_local) < 1:
        meta["skipped"] = True
        meta["skip_reason"] = "need at least one positive and one negative in train"
        return None, meta

    rng = np.random.default_rng(seed)
    if budget == "all":
        n_pos = len(pos_local)
    else:
        n_pos = int(budget)
        if len(pos_local) < n_pos:
            meta["skipped"] = True
            meta["skip_reason"] = (
                f"only {len(pos_local)} train positives available for budget {n_pos}"
            )
            return None, meta

    chosen_pos = rng.choice(pos_local, size=n_pos, replace=False)
    # Use all available training negatives (consistent across encoders/seeds budgets).
    chosen_neg = neg_local
    chosen_local = np.concatenate([chosen_pos, chosen_neg])
    absolute = train_idx[chosen_local]
    meta.update(
        {
            "n_pos_used": int(n_pos),
            "n_neg_used": int(len(chosen_neg)),
            "pos_absolute_indices": absolute[:n_pos].tolist(),
            "neg_absolute_indices": absolute[n_pos:].tolist(),
            "train_absolute_indices": absolute.tolist(),
        }
    )
    return absolute, meta


def fit_binary_logistic(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    C: float = 1.0,
) -> tuple[np.ndarray, object, object]:
    """Scale on train subset only; OvR binary logistic regression."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)
    clf = LogisticRegression(
        penalty="l2",
        C=C,
        class_weight="balanced",
        max_iter=2000,
        solver="lbfgs",
        random_state=0,
    )
    clf.fit(Xtr, y_train)
    proba = clf.predict_proba(Xte)[:, 1]
    return proba.astype(np.float64), clf, scaler


def run_label_efficiency(
    records: list[MultiLabelRow],
    features_by_encoder: dict[str, np.ndarray],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    output_dir: Path,
    n_seeds: int = DEFAULT_N_SEEDS,
    budgets: tuple = TARGET_BUDGETS,
    C: float = 1.0,
    threshold: float = 0.5,
) -> dict:
    """Main nanowire-style experiment. Same samples for every encoder."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    Y = label_matrix(records)
    y_train_full = Y[train_idx]
    y_test = Y[test_idx]
    sample_ids = [r.sample_id for r in records]

    encoder_names = list(features_by_encoder.keys())
    for name, X in features_by_encoder.items():
        if X.shape[0] != len(records):
            raise ValueError(f"{name}: feature rows {X.shape[0]} != {len(records)}")

    per_seed_rows: list[dict] = []
    sampling_rows: list[dict] = []
    skip_rows: list[dict] = []

    seed_list = list(range(n_seeds))
    budget_list = list(budgets) + ["all"]

    for morphology_i, morphology in enumerate(MORPHOLOGY_NAMES):
        for budget in budget_list:
            for seed in seed_list:
                sampled_idx, sample_meta = sample_budget_indices(
                    y_train_full, train_idx, morphology_i, budget, seed
                )
                base_sample = {
                    "morphology": morphology,
                    "budget": budget if budget != "all" else "all",
                    "seed": seed,
                    **{
                        k: sample_meta[k]
                        for k in (
                            "n_train_pos_available",
                            "n_train_neg_available",
                            "n_pos_used",
                            "n_neg_used",
                            "skipped",
                            "skip_reason",
                        )
                        if k in sample_meta
                    },
                }
                if sample_meta["skipped"]:
                    skip_rows.append(base_sample)
                    sampling_rows.append(
                        {
                            **base_sample,
                            "sample_ids_pos": "",
                            "sample_ids_neg": "",
                        }
                    )
                    continue

                pos_ids = [sample_ids[i] for i in sample_meta["pos_absolute_indices"]]
                neg_ids = [sample_ids[i] for i in sample_meta["neg_absolute_indices"]]
                sampling_rows.append(
                    {
                        **base_sample,
                        "sample_ids_pos": "|".join(pos_ids),
                        "sample_ids_neg": "|".join(neg_ids),
                    }
                )

                y_tr = Y[sampled_idx, morphology_i]
                y_te = y_test[:, morphology_i]

                for encoder_name, X in features_by_encoder.items():
                    X_tr = X[sampled_idx]
                    X_te = X[test_idx]
                    y_prob, _, _ = fit_binary_logistic(X_tr, y_tr, X_te, C=C)
                    metrics = _binary_metrics(y_te, y_prob, threshold=threshold)
                    row = {
                        "encoder": encoder_name,
                        "morphology": morphology,
                        "budget": budget if budget != "all" else "all",
                        "seed": seed,
                        "n_pos_used": sample_meta["n_pos_used"],
                        "n_neg_used": sample_meta["n_neg_used"],
                        "threshold": threshold,
                        **metrics,
                    }
                    # Also store multilabel-style macro/micro over all morphologies
                    # at this budget/seed using independent binary preds (computed later
                    # in aggregation when all four morphologies succeed for same seed).
                    per_seed_rows.append(row)

    # Macro/micro F1 across morphologies for each encoder/budget/seed where all 4 ran
    macro_rows: list[dict] = []
    grouped: dict[tuple, dict[str, dict]] = {}
    for row in per_seed_rows:
        key = (row["encoder"], row["budget"], row["seed"])
        grouped.setdefault(key, {})[row["morphology"]] = row

    for (encoder, budget, seed), by_morph in grouped.items():
        if len(by_morph) != len(MORPHOLOGY_NAMES):
            continue
        f1s = [by_morph[m]["f1"] for m in MORPHOLOGY_NAMES]
        # Rebuild micro from confusion counts
        tp = sum(by_morph[m]["tp"] for m in MORPHOLOGY_NAMES)
        fp = sum(by_morph[m]["fp"] for m in MORPHOLOGY_NAMES)
        fn = sum(by_morph[m]["fn"] for m in MORPHOLOGY_NAMES)
        micro_p = tp / (tp + fp) if (tp + fp) else 0.0
        micro_r = tp / (tp + fn) if (tp + fn) else 0.0
        micro_f1 = (
            2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0
        )
        macro_rows.append(
            {
                "encoder": encoder,
                "budget": budget,
                "seed": seed,
                "macro_f1": float(np.mean(f1s)),
                "micro_f1": float(micro_f1),
                **{f"f1_{m}": by_morph[m]["f1"] for m in MORPHOLOGY_NAMES},
                **{
                    f"ap_{m}": by_morph[m]["average_precision"]
                    for m in MORPHOLOGY_NAMES
                },
            }
        )

    per_seed_path = output_dir / "per_seed_metrics.csv"
    _write_csv(per_seed_path, per_seed_rows)
    macro_path = output_dir / "per_seed_macro_metrics.csv"
    _write_csv(macro_path, macro_rows)
    sampling_path = output_dir / "label_budget_sampling_manifest.csv"
    _write_csv(sampling_path, sampling_rows)
    skip_path = output_dir / "skipped_experiments.csv"
    _write_csv(skip_path, skip_rows)

    aggregated = aggregate_metrics(per_seed_rows, macro_rows)
    agg_path = output_dir / "aggregated_metrics.csv"
    _write_csv(agg_path, aggregated)

    return {
        "per_seed_metrics": str(per_seed_path),
        "per_seed_macro_metrics": str(macro_path),
        "aggregated_metrics": str(agg_path),
        "sampling_manifest": str(sampling_path),
        "skipped": str(skip_path),
        "n_per_seed_rows": len(per_seed_rows),
        "n_skipped": len(skip_rows),
    }


def aggregate_metrics(per_seed_rows: list[dict], macro_rows: list[dict]) -> list[dict]:
    rows: list[dict] = []

    def _budget_sort_key(budget):
        return (0, int(budget)) if str(budget).isdigit() else (1, 0)

    def _agg(group: list[dict], keys: list[str]) -> dict:
        out = {}
        for key in keys:
            vals = [g[key] for g in group if g.get(key) is not None]
            if not vals:
                out[f"{key}_mean"] = None
                out[f"{key}_std"] = None
                out[f"{key}_n"] = 0
            else:
                arr = np.asarray(vals, dtype=np.float64)
                out[f"{key}_mean"] = float(arr.mean())
                out[f"{key}_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
                out[f"{key}_n"] = int(len(arr))
        return out

    # Per morphology
    from collections import defaultdict

    buckets: dict[tuple, list] = defaultdict(list)
    for row in per_seed_rows:
        buckets[(row["encoder"], row["morphology"], row["budget"])].append(row)
    for (encoder, morphology, budget), group in sorted(
        buckets.items(),
        key=lambda item: (item[0][0], item[0][1], _budget_sort_key(item[0][2])),
    ):
        rows.append(
            {
                "level": "per_morphology",
                "encoder": encoder,
                "morphology": morphology,
                "budget": budget,
                **_agg(
                    group,
                    ["precision", "recall", "f1", "average_precision", "roc_auc"],
                ),
            }
        )

    macro_buckets: dict[tuple, list] = defaultdict(list)
    for row in macro_rows:
        macro_buckets[(row["encoder"], row["budget"])].append(row)
    for (encoder, budget), group in sorted(
        macro_buckets.items(),
        key=lambda item: (item[0][0], _budget_sort_key(item[0][1])),
    ):
        rows.append(
            {
                "level": "macro",
                "encoder": encoder,
                "morphology": "ALL",
                "budget": budget,
                **_agg(group, ["macro_f1", "micro_f1"]),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    # Union of keys to keep stable headers
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_learning_curves(aggregated_csv: Path, output_dir: Path) -> list[str]:
    """Mean±std curves vs positive budget for original vs adapted encoders."""
    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    with Path(aggregated_csv).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return []

    def budget_sort_key(b: str):
        return (0, int(b)) if str(b).isdigit() else (1, 0)

    saved: list[str] = []

    def _series(level: str, morphology: str, metric_mean: str, metric_std: str):
        out = {}
        for row in rows:
            if row.get("level") != level:
                continue
            if morphology != "ALL" and row.get("morphology") != morphology:
                continue
            if morphology == "ALL" and row.get("morphology") != "ALL":
                continue
            enc = row["encoder"]
            out.setdefault(enc, []).append(
                (
                    row["budget"],
                    _float_or_nan(row.get(metric_mean)),
                    _float_or_nan(row.get(metric_std)),
                )
            )
        for enc in out:
            out[enc] = sorted(out[enc], key=lambda t: budget_sort_key(t[0]))
        return out

    def _draw(series, title, ylabel, filename):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for enc, points in series.items():
            if not points:
                continue
            xs = list(range(len(points)))
            labels = [str(p[0]) for p in points]
            means = [p[1] for p in points]
            stds = [p[2] for p in points]
            ax.errorbar(xs, means, yerr=stds, marker="o", capsize=3, label=enc)
            ax.set_xticks(xs)
            ax.set_xticklabels(labels)
        ax.set_xlabel("Positive labelled training examples per morphology")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        path = plots_dir / filename
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(str(path))

    _draw(
        _series("macro", "ALL", "macro_f1_mean", "macro_f1_std"),
        "Macro-F1 learning curve",
        "Macro-F1",
        "learning_curve_macro_f1.png",
    )
    for morphology in MORPHOLOGY_NAMES:
        _draw(
            _series("per_morphology", morphology, "f1_mean", "f1_std"),
            f"{morphology} F1 learning curve",
            "F1",
            f"learning_curve_f1_{morphology}.png",
        )
        _draw(
            _series(
                "per_morphology",
                morphology,
                "average_precision_mean",
                "average_precision_std",
            ),
            f"{morphology} average precision learning curve",
            "Average precision",
            f"learning_curve_ap_{morphology}.png",
        )
    return saved


def _float_or_nan(value) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def save_confusion_matrices_summary(
    per_seed_csv: Path,
    output_dir: Path,
) -> Path:
    """Aggregate mean confusion counts across seeds for each encoder/morph/budget."""
    from collections import defaultdict

    with Path(per_seed_csv).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    buckets: dict[tuple, list] = defaultdict(list)
    for row in rows:
        key = (row["encoder"], row["morphology"], row["budget"])
        buckets[key].append(row)

    out_rows = []
    for (encoder, morphology, budget), group in sorted(buckets.items()):
        def mean_int(field):
            return float(np.mean([float(g[field]) for g in group]))

        out_rows.append(
            {
                "encoder": encoder,
                "morphology": morphology,
                "budget": budget,
                "n_seeds": len(group),
                "tp_mean": mean_int("tp"),
                "fp_mean": mean_int("fp"),
                "tn_mean": mean_int("tn"),
                "fn_mean": mean_int("fn"),
            }
        )
    path = Path(output_dir) / "confusion_matrices_mean.csv"
    _write_csv(path, out_rows)
    return path


def train_final_multilabel_classifier(
    features: np.ndarray,
    records: list[MultiLabelRow],
    output_dir: Path,
    encoder_name: str = "simsiam",
    checkpoint_path: Path | None = None,
    C: float = 1.0,
    threshold: float = 0.5,
) -> dict:
    """Fit on ALL 198 labels. Exploratory only — not held-out test performance."""
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.multioutput import MultiOutputClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    Y = label_matrix(records)
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                MultiOutputClassifier(
                    LogisticRegression(
                        penalty="l2",
                        C=C,
                        class_weight="balanced",
                        max_iter=2000,
                        solver="lbfgs",
                        random_state=0,
                    )
                ),
            ),
        ]
    )
    pipe.fit(features, Y)

    final_dir = Path(output_dir) / "final_classifier"
    final_dir.mkdir(parents=True, exist_ok=True)
    model_path = final_dir / "final_multilabel_logistic.joblib"
    joblib.dump(pipe, model_path)

    config = {
        "encoder_name": encoder_name,
        "encoder_checkpoint": str(checkpoint_path) if checkpoint_path else None,
        "n_train_images": len(records),
        "uses_all_198_labels": True,
        "held_out_test": False,
        "warning": (
            "Training performance on these 198 images is NOT test performance. "
            "Do not report train metrics as generalization."
        ),
        "morphology_label_names": list(MORPHOLOGY_NAMES),
        "decision_threshold": threshold,
        "classifier": "MultiOutputClassifier(LogisticRegression L2 balanced)",
        "C": C,
        "feature_dim": int(features.shape[1]),
        "preprocessing": {
            "resize": [IMAGE_SIZE, IMAGE_SIZE],
            "normalize_mean": list(IMAGENET_MEAN),
            "normalize_std": list(IMAGENET_STD),
            "scaler": "StandardScaler fit on all 198",
        },
        "transductive_note": TRANSDUCTIVE_NOTE,
    }
    config_path = final_dir / "final_classifier_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return {
        "model_path": str(model_path),
        "config_path": str(config_path),
        "config": config,
    }


def plot_pca(
    features: np.ndarray,
    records: list[MultiLabelRow],
    output_dir: Path,
    encoder_name: str,
) -> list[str]:
    """Exploratory PCA coloured by each morphology. Not proof of accuracy."""
    from sklearn.decomposition import PCA

    plots_dir = Path(output_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    Y = label_matrix(records)
    xy = PCA(n_components=2, random_state=0).fit_transform(features)
    saved = []
    for i, name in enumerate(MORPHOLOGY_NAMES):
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for val, marker, label in [(0, "o", "absent"), (1, "s", "present")]:
            mask = Y[:, i] == val
            ax.scatter(
                xy[mask, 0],
                xy[mask, 1],
                marker=marker,
                s=28,
                alpha=0.75,
                label=f"{name}={label}",
            )
        ax.set_title(f"PCA — {encoder_name} — {name} (exploratory)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        path = plots_dir / f"pca_{encoder_name}_{name}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        saved.append(str(path))
    return saved


def write_experiment_config(output_dir: Path, config: dict) -> Path:
    path = Path(output_dir) / "experiment_config.json"
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return path


def write_results_summary(
    output_dir: Path,
    annotation_report: dict,
    split_info: dict,
    feature_reports: dict,
    run_report: dict,
    final_report: dict,
) -> Path:
    path = Path(output_dir) / "RESULTS.md"
    lines = [
        "# Nanowire-style JOM morphology learning",
        "",
        "## Question",
        "",
        "Does SimSiam adaptation on JOM images make TinyViT better at recognising "
        "fracture morphology when only a small number of labelled images are available?",
        "",
        "## Important: transductive adaptation",
        "",
        TRANSDUCTIVE_NOTE,
        "",
        "## Data",
        "",
        f"- Annotation CSV: `{annotation_report['annotation_csv']}`",
        f"- Images matched: **{annotation_report['n_images']}** / 198",
        f"- Labels: multi-label 0/1 for {', '.join(MORPHOLOGY_NAMES)}",
        f"- Label counts: `{json.dumps(annotation_report['label_counts'])}`",
        "",
        "## Split",
        "",
        f"- Method: `{split_info.get('method')}`",
        f"- Train: {split_info.get('n_train')} | Val: {split_info.get('n_val')} | "
        f"Test: {split_info.get('n_test')} (70:10:20)",
        f"- Train counts: `{json.dumps(split_info.get('train_label_counts'))}`",
        f"- Val counts: `{json.dumps(split_info.get('val_label_counts'))}`",
        f"- Test counts: `{json.dumps(split_info.get('test_label_counts'))}`",
        "",
        "## Encoders / features",
        "",
    ]
    for name, report in feature_reports.items():
        lines.append(
            f"- **{name}**: dim={report.get('feature_dim')}, "
            f"n={report.get('n_images')}, file=`{report.get('features_npy')}`"
        )
    lines.extend(
        [
            "",
            "## Label-efficiency run",
            "",
            f"- Per-seed metrics: `{run_report.get('per_seed_metrics')}`",
            f"- Aggregated: `{run_report.get('aggregated_metrics')}`",
            f"- Sampling manifest: `{run_report.get('sampling_manifest')}`",
            f"- Skipped rows: {run_report.get('n_skipped')}",
            "",
            "## Final exploratory classifier (all 198, SimSiam)",
            "",
            f"- Model: `{final_report.get('model_path')}`",
            f"- Config: `{final_report.get('config_path')}`",
            "",
            "**Do not report final-model training performance as test performance.**",
            "",
            "## How to read results",
            "",
            "Compare `original_zenodo` vs `simsiam_adapted` rows in "
            "`aggregated_metrics.csv` and the learning-curve plots. "
            "All outcomes are valid; adaptation is not assumed to win.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def default_nanowire_config(experiment_dir: Path) -> dict:
    experiment_dir = Path(experiment_dir)
    output_dir = resolve_output_dir(experiment_dir)
    return {
        "experiment_dir": str(experiment_dir),
        "output_dir": str(output_dir),
        "annotation_csv": str(
            experiment_dir / "JOM_all_198_preliminary_morphology_annotations.csv"
        ),
        "images_dir": str(experiment_dir / "images"),
        "expected_count": 198,
        "train_size": DEFAULT_TRAIN_SIZE,
        "val_size": DEFAULT_VAL_SIZE,
        "test_size": DEFAULT_TEST_SIZE,
        "split_seed": DEFAULT_SPLIT_SEED,
        "n_seeds": DEFAULT_N_SEEDS,
        "budgets": list(TARGET_BUDGETS) + ["all"],
        "logistic_C": 1.0,
        "decision_threshold": 0.5,
        "batch_size": 8,
        "device": pick_device(),
        "encoders": ["original_zenodo", "simsiam_adapted"],
        "feature_layer": "forward_head(pre_logits=True)",
        "transductive_note": TRANSDUCTIVE_NOTE,
        "seed": SEED,
    }
