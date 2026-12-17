"""CORAL (Correlation Alignment) feature-level domain adaptation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _cov_with_eps(X: np.ndarray, epsilon: float) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    n = max(X.shape[0] - 1, 1)
    cov = (Xc.T @ Xc) / n
    return cov + float(epsilon) * np.eye(cov.shape[0], dtype=np.float64)


def _matrix_power(mat: np.ndarray, power: float) -> np.ndarray:
    # Symmetric eigendecomposition for numerical stability
    mat = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(mat)
    eigvals = np.clip(eigvals, 1e-12, None)
    return (eigvecs * np.power(eigvals, power)) @ eigvecs.T


def fit_coral_transform(
    source_embeddings: np.ndarray,
    target_train_embeddings: np.ndarray,
    epsilon: float = 1e-3,
) -> dict:
    """Fit CORAL map using source stats + target *training-fold* stats only."""
    if source_embeddings.ndim != 2 or target_train_embeddings.ndim != 2:
        raise ValueError("Embeddings must be 2D")
    if source_embeddings.shape[1] != target_train_embeddings.shape[1]:
        raise ValueError(
            f"Dim mismatch source={source_embeddings.shape[1]} "
            f"target={target_train_embeddings.shape[1]}"
        )
    Xs = source_embeddings.astype(np.float64)
    Xt = target_train_embeddings.astype(np.float64)
    mu_s = Xs.mean(axis=0)
    mu_t = Xt.mean(axis=0)
    cov_s = _cov_with_eps(Xs, epsilon)
    cov_t = _cov_with_eps(Xt, epsilon)
    # A such that cov(A @ (x - mu_t)^T ...) aligns toward source:
    # classic CORAL: x_aligned = (x - mu_t) @ cov_t^{-1/2} @ cov_s^{1/2} + mu_s
    cov_t_inv_sqrt = _matrix_power(cov_t, -0.5)
    cov_s_sqrt = _matrix_power(cov_s, 0.5)
    transform = cov_t_inv_sqrt @ cov_s_sqrt
    return {
        "mu_source": mu_s,
        "mu_target_train": mu_t,
        "cov_source": cov_s,
        "cov_target_train": cov_t,
        "transform": transform,
        "epsilon": float(epsilon),
        "convention": "(x - mu_target_train) @ cov_t^{-1/2} @ cov_s^{1/2} + mu_source",
        "n_source": int(Xs.shape[0]),
        "n_target_train": int(Xt.shape[0]),
        "dim": int(Xs.shape[1]),
    }


def apply_coral(embeddings: np.ndarray, coral_fit: dict) -> np.ndarray:
    X = embeddings.astype(np.float64)
    mu_t = coral_fit["mu_target_train"]
    mu_s = coral_fit["mu_source"]
    A = coral_fit["transform"]
    return ((X - mu_t) @ A + mu_s).astype(np.float32)


def save_coral_fit(coral_fit: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        mu_source=coral_fit["mu_source"],
        mu_target_train=coral_fit["mu_target_train"],
        cov_source=coral_fit["cov_source"],
        cov_target_train=coral_fit["cov_target_train"],
        transform=coral_fit["transform"],
    )
    meta = {
        k: coral_fit[k]
        for k in ("epsilon", "convention", "n_source", "n_target_train", "dim")
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def load_coral_fit(path: Path) -> dict:
    path = Path(path)
    data = np.load(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return {
        "mu_source": data["mu_source"],
        "mu_target_train": data["mu_target_train"],
        "cov_source": data["cov_source"],
        "cov_target_train": data["cov_target_train"],
        "transform": data["transform"],
        **meta,
    }


def resolve_coral_source_embeddings(cfg: dict) -> tuple[np.ndarray | None, dict]:
    """Return source embeddings if configured; otherwise explain why CORAL cannot run."""
    npy = cfg.get("coral_source_embeddings_npy")
    report = {
        "available": False,
        "reason": None,
        "path": npy,
    }
    if not npy:
        report["reason"] = (
            "No Zenodo source SEM images or source embedding cache configured. "
            "Set cfg['coral_source_embeddings_npy'] to a (N, D) .npy of features "
            "extracted with the same TinyViT + preprocessing. "
            "Refusing to fabricate source statistics or substitute target stats."
        )
        return None, report
    path = Path(npy)
    if not path.is_file():
        report["reason"] = f"Configured source embedding file not found: {path}"
        return None, report
    X = np.load(path)
    if X.ndim != 2:
        report["reason"] = f"Source embeddings must be 2D, got shape {X.shape}"
        return None, report
    report["available"] = True
    report["reason"] = None
    report["n_source"] = int(X.shape[0])
    report["dim"] = int(X.shape[1])
    return X.astype(np.float32), report
