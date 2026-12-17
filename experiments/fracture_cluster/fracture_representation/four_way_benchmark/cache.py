"""Embedding cache build/load with checkpoint + preprocessing fingerprint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def cache_fingerprint(checkpoint_path: Path, preprocessing_config: dict) -> str:
    payload = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_size": Path(checkpoint_path).stat().st_size if Path(checkpoint_path).is_file() else None,
        "preprocessing": preprocessing_config,
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:12]


def build_embedding_cache(
    output_dir: Path,
    name: str,
    image_embeddings: np.ndarray,
    image_meta: list[dict],
    checkpoint_path: Path,
    preprocessing_config: dict,
    encoder_info: dict,
    patch_embeddings: np.ndarray | None = None,
    patch_meta: list[dict] | None = None,
) -> dict:
    """Save image-level (required) and optional patch-level embeddings."""
    cache_dir = Path(output_dir) / "cache" / name
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = cache_fingerprint(Path(checkpoint_path), preprocessing_config)

    image_npy = cache_dir / f"image_embeddings_{fp}.npy"
    image_meta_path = cache_dir / f"image_meta_{fp}.csv"
    info_path = cache_dir / f"cache_info_{fp}.json"
    np.save(image_npy, image_embeddings)

    import csv

    with image_meta_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(image_meta[0].keys()))
        writer.writeheader()
        writer.writerows(image_meta)

    info = {
        "name": name,
        "fingerprint": fp,
        "checkpoint": str(checkpoint_path),
        "n_images": int(image_embeddings.shape[0]),
        "embedding_dim": int(image_embeddings.shape[1]),
        "preprocessing": preprocessing_config,
        "encoder_info": encoder_info,
        "image_embeddings_npy": str(image_npy),
        "image_meta_csv": str(image_meta_path),
        "aggregation": "mean pool over non-overlapping 224 patches",
    }
    if patch_embeddings is not None and patch_meta is not None:
        patch_npy = cache_dir / f"patch_embeddings_{fp}.npy"
        patch_meta_path = cache_dir / f"patch_meta_{fp}.csv"
        np.save(patch_npy, patch_embeddings)
        with patch_meta_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(patch_meta[0].keys()))
            writer.writeheader()
            writer.writerows(patch_meta)
        info["patch_embeddings_npy"] = str(patch_npy)
        info["patch_meta_csv"] = str(patch_meta_path)
        info["n_patches"] = int(patch_embeddings.shape[0])

    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    # Stable pointer without fingerprint for notebook convenience
    (cache_dir / "latest_cache_info.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    return info


def load_embedding_cache(output_dir: Path, name: str) -> tuple[np.ndarray, list[dict], dict]:
    cache_dir = Path(output_dir) / "cache" / name
    info_path = cache_dir / "latest_cache_info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"No embedding cache for {name} under {cache_dir}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    embeddings = np.load(info["image_embeddings_npy"])
    import csv

    with open(info["image_meta_csv"], newline="", encoding="utf-8") as handle:
        meta = list(csv.DictReader(handle))
    if len(meta) != len(embeddings):
        raise RuntimeError("Cache meta length does not match embeddings")
    return embeddings, meta, info


def aggregate_patch_embeddings(patch_embeddings: np.ndarray) -> np.ndarray:
    """Mean-pool patch embeddings for one image → (D,)."""
    if patch_embeddings.ndim != 2:
        raise ValueError("Expected (n_patches, dim)")
    if len(patch_embeddings) == 0:
        raise ValueError("No patch embeddings to aggregate")
    return patch_embeddings.mean(axis=0).astype(np.float32)
