"""Fixed image-level 8:1:1 train/val/test split (shared by experiments 1–3)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from fracture_representation.four_way_benchmark.data import LABEL_NAMES, LabelledImage, label_matrix


def _binary_partition(
    indices: np.ndarray,
    Y: np.ndarray,
    holdout_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, str]:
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
        keep, holdout = indices[keep_local], indices[hold_local]
        method = "multilabel_stratified_shuffle_split"
    except Exception:
        keys = np.asarray(["".join(map(str, row)) for row in Y_sub])
        uniq, counts = np.unique(keys, return_counts=True)
        if len(uniq[counts < 2]) == 0 and len(uniq) >= 2:
            try:
                keep, holdout = train_test_split(
                    indices, test_size=holdout_size, random_state=seed, stratify=keys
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


def _counts(Y: np.ndarray, idx: np.ndarray) -> dict:
    return {
        name: {
            "positive": int(Y[idx, i].sum()),
            "negative": int((Y[idx, i] == 0).sum()),
        }
        for i, name in enumerate(LABEL_NAMES)
    }


def make_fixed_811_split(
    records: list[LabelledImage],
    train_size: float = 0.8,
    val_size: float = 0.1,
    test_size: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """One fixed multilabel-aware 80/10/10 split. Image-level only."""
    total = train_size + val_size + test_size
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"train+val+test must sum to 1, got {total}")

    Y = np.asarray(label_matrix(records), dtype=np.int64)
    indices = np.arange(len(records))
    rest_idx, test_idx, method_test = _binary_partition(
        indices, Y, holdout_size=test_size, seed=seed
    )
    val_frac = val_size / (train_size + val_size)
    train_idx, val_idx, method_val = _binary_partition(
        rest_idx, Y, holdout_size=val_frac, seed=seed + 1
    )

    sets = [set(map(int, train_idx)), set(map(int, val_idx)), set(map(int, test_idx))]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise RuntimeError("Train/val/test leakage")
    if len(train_idx) + len(val_idx) + len(test_idx) != len(records):
        raise RuntimeError("Split does not cover all images")

    info = {
        "protocol": "fixed_8_1_1",
        "train_size": train_size,
        "val_size": val_size,
        "test_size": test_size,
        "seed": seed,
        "n_total": len(records),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "method_test_step": method_test,
        "method_val_step": method_val,
        "method": "multilabel_8_1_1"
        if {method_test, method_val} == {"multilabel_stratified_shuffle_split"}
        else "mixed_or_fallback_8_1_1",
        "split_unit": "original_image_id",
        "patches_never_split_across_sets": True,
        "train_label_counts": _counts(Y, train_idx),
        "val_label_counts": _counts(Y, val_idx),
        "test_label_counts": _counts(Y, test_idx),
    }
    return train_idx, val_idx, test_idx, info


# Back-compat alias so old notebook imports do not hard-crash if briefly stale
def make_multilabel_folds(records, n_splits: int = 5, seed: int = 42):
    """Deprecated. Returns a single (train, val) pair from 8:1:1 (test held aside in info)."""
    train_idx, val_idx, test_idx, info = make_fixed_811_split(records, seed=seed)
    info["deprecated"] = (
        "make_multilabel_folds is deprecated; use make_fixed_811_split. "
        "Returned one train/val pair; test indices are in info['test_idx']."
    )
    info["test_idx"] = test_idx.tolist()
    return [(train_idx, val_idx)], info


def save_split_manifest(
    records: list[LabelledImage],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    split_info: dict,
    output_dir: Path,
) -> Path:
    folds_dir = Path(output_dir) / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    train_set, val_set, test_set = (
        set(map(int, train_idx)),
        set(map(int, val_idx)),
        set(map(int, test_idx)),
    )
    rows = []
    for i, r in enumerate(records):
        if i in train_set:
            split = "train"
        elif i in val_set:
            split = "val"
        elif i in test_set:
            split = "test"
        else:
            raise RuntimeError(f"Index {i} missing from split")
        rows.append(
            {
                "split": split,
                "image_id": r.image_id,
                "filename": r.filename,
                "index": i,
                "included_in_40": int(r.included_in_40),
                **{name: r.labels[name] for name in LABEL_NAMES},
            }
        )
    path = folds_dir / "split_manifest_811.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (folds_dir / "split_info.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")
    return path


def save_folds(records, folds, fold_info, output_dir):
    """Deprecated shim."""
    if "test_idx" in fold_info:
        test_idx = np.asarray(fold_info["test_idx"], dtype=np.int64)
        train_idx, val_idx = folds[0]
        return save_split_manifest(records, train_idx, val_idx, test_idx, fold_info, output_dir)
    raise RuntimeError("Use save_split_manifest with make_fixed_811_split")
