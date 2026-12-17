"""Multi-label positive/negative prototypical few-shot scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fracture_representation.four_way_benchmark.data import LABEL_NAMES


def l2_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.maximum(norms, eps)).astype(np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def build_label_prototypes(
    X_train: np.ndarray,
    Y_train: np.ndarray,
) -> dict:
    """Per-label positive/negative mean prototypes in L2-normalized space."""
    Xn = l2_normalize(X_train)
    prototypes = {}
    for j, name in enumerate(LABEL_NAMES):
        pos = Xn[Y_train[:, j] == 1]
        neg = Xn[Y_train[:, j] == 0]
        entry = {
            "label": name,
            "n_pos": int(len(pos)),
            "n_neg": int(len(neg)),
            "available": bool(len(pos) > 0 and len(neg) > 0),
            "pos_prototype": None,
            "neg_prototype": None,
            "unavailable_reason": None,
        }
        if len(pos) == 0:
            entry["unavailable_reason"] = "no positive examples in training fold"
        elif len(neg) == 0:
            entry["unavailable_reason"] = "no negative examples in training fold"
        else:
            entry["pos_prototype"] = pos.mean(axis=0)
            entry["neg_prototype"] = neg.mean(axis=0)
            # re-normalize means
            entry["pos_prototype"] = entry["pos_prototype"] / (
                np.linalg.norm(entry["pos_prototype"]) + 1e-12
            )
            entry["neg_prototype"] = entry["neg_prototype"] / (
                np.linalg.norm(entry["neg_prototype"]) + 1e-12
            )
        prototypes[name] = entry
    return prototypes


def score_with_prototypes(
    X: np.ndarray,
    prototypes: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (scores, available_mask) with score = cos(x,pos) - cos(x,neg)."""
    Xn = l2_normalize(X)
    n, k = Xn.shape[0], len(LABEL_NAMES)
    scores = np.full((n, k), np.nan, dtype=np.float64)
    available = np.zeros(k, dtype=bool)
    for j, name in enumerate(LABEL_NAMES):
        entry = prototypes[name]
        if not entry["available"]:
            continue
        available[j] = True
        pos = entry["pos_prototype"]
        neg = entry["neg_prototype"]
        for i in range(n):
            scores[i, j] = _cosine(Xn[i], pos) - _cosine(Xn[i], neg)
    return scores, available


def sample_support_indices(
    Y_train: np.ndarray,
    budget: int | str,
    seed: int,
) -> tuple[np.ndarray | None, dict]:
    """Select a subset of training images without duplicating rows per label.

    Strategy: if budget == 'all', use all training indices.
    Else greedily cover labels aiming for up to `budget` positives each,
    without independently resampling the same image for each label as separate
    copies — images keep all their labels.
    """
    n = Y_train.shape[0]
    info = {"budget": budget, "skipped": False, "skip_reason": None}
    if budget == "all":
        idx = np.arange(n)
        info["n_selected"] = int(n)
        info["per_label"] = {
            LABEL_NAMES[j]: {
                "n_pos": int(Y_train[:, j].sum()),
                "n_neg": int((Y_train[:, j] == 0).sum()),
            }
            for j in range(Y_train.shape[1])
        }
        return idx, info

    budget = int(budget)
    rng = np.random.default_rng(seed)
    selected: set[int] = set()
    per_label_report = {}
    for j, name in enumerate(LABEL_NAMES):
        pos = np.where(Y_train[:, j] == 1)[0]
        if len(pos) == 0:
            per_label_report[name] = {
                "requested_pos": budget,
                "available_pos": 0,
                "feasible": False,
            }
            continue
        take = min(budget, len(pos))
        chosen = rng.choice(pos, size=take, replace=False)
        selected.update(int(i) for i in chosen)
        per_label_report[name] = {
            "requested_pos": budget,
            "available_pos": int(len(pos)),
            "selected_pos_in_support": take,
            "feasible": take >= budget or take == len(pos),
        }

    if not selected:
        info["skipped"] = True
        info["skip_reason"] = "no positives available for any label"
        return None, info

    # Add negatives already present among selected; optionally top-up with random
    # negatives so each label has at least one negative when possible.
    idx = np.array(sorted(selected), dtype=np.int64)
    Y_sub = Y_train[idx]
    for j, name in enumerate(LABEL_NAMES):
        if (Y_sub[:, j] == 0).sum() == 0:
            neg_pool = np.where(Y_train[:, j] == 0)[0]
            neg_pool = np.array([i for i in neg_pool if i not in selected], dtype=int)
            if len(neg_pool):
                extra = int(rng.choice(neg_pool))
                selected.add(extra)
        per_label_report[name]["n_pos_final"] = None
        per_label_report[name]["n_neg_final"] = None

    idx = np.array(sorted(selected), dtype=np.int64)
    Y_sub = Y_train[idx]
    for j, name in enumerate(LABEL_NAMES):
        per_label_report[name]["n_pos_final"] = int(Y_sub[:, j].sum())
        per_label_report[name]["n_neg_final"] = int((Y_sub[:, j] == 0).sum())
    info["n_selected"] = int(len(idx))
    info["per_label"] = per_label_report
    info["selected_indices"] = idx.tolist()
    return idx, info


def save_prototypes(prototypes: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    meta = {}
    for name, entry in prototypes.items():
        meta[name] = {
            k: entry[k]
            for k in ("label", "n_pos", "n_neg", "available", "unavailable_reason")
        }
        if entry["available"]:
            arrays[f"{name}_pos"] = entry["pos_prototype"]
            arrays[f"{name}_neg"] = entry["neg_prototype"]
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path
