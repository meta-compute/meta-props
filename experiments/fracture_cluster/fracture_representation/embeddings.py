"""Save experiment 1: raw and L2 embeddings linked to image metadata."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from fracture_representation.config import (
    EXPERIMENT_1,
    IMAGENET_MEAN,
    IMAGENET_STD,
    METADATA_COLUMNS,
    SEED,
)
from fracture_representation.data import ImageRecord
from fracture_representation.tables import write_log


def save_embeddings(
    output_dir: Path,
    records: list[ImageRecord],
    raw: np.ndarray,
    normalized: np.ndarray,
    failed: list[dict],
    duplicates: list[dict],
    missing: list[dict],
    unlisted: list[str],
    model_info: dict,
    feature_check: dict | None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "embeddings.npy", np.stack([raw, normalized], axis=0))
    np.save(output_dir / "embeddings_raw.npy", raw)
    np.save(output_dir / "embeddings_l2.npy", normalized)
    _write_embeddings_csv(output_dir / "embeddings.csv", records, raw, normalized)
    write_log(output_dir / "failed_images.csv", failed)
    write_log(output_dir / "duplicate_filenames.csv", duplicates)
    write_log(output_dir / "missing_images.csv", missing)

    summary = {
        "experiment": 1,
        "description": (
            "One embedding per original image. Features are the TinyViT backbone "
            "representation immediately before head.fc. No logits or class probabilities are stored."
        ),
        "seed": SEED,
        "device": "cpu",
        "model": model_info,
        "preprocessing": {
            "color": "RGB",
            "resize": [224, 224],
            "interpolation": "bilinear",
            "normalize_mean": list(IMAGENET_MEAN),
            "normalize_std": list(IMAGENET_STD),
            "augmentations": "none",
            "note": "Eval transform from the fine-tune notebook. Condition, scale, and magnification are not model inputs.",
        },
        "feature_check": feature_check,
        "n_metadata_rows_used": len(records),
        "n_embeddings": int(raw.shape[0]),
        "embedding_dim": int(raw.shape[1]),
        "one_embedding_per_image": True,
        "crops_used": False,
        "duplicate_filenames_skipped": duplicates,
        "missing_images": missing,
        "unlisted_image_files_skipped": unlisted,
        "failed_images": failed,
        "n_failed": len(failed),
        "n_zero_norm_embeddings": int(np.sum(np.linalg.norm(raw, axis=1) < 1e-8)),
        "embeddings_npy": {
            "path": "embeddings.npy",
            "shape": [2, int(raw.shape[0]), int(raw.shape[1])],
            "axis0": {"0": "raw", "1": "l2_normalized"},
            "also_saved_separately": ["embeddings_raw.npy", "embeddings_l2.npy"],
        },
        "embeddings_csv": "embeddings.csv",
        "row_order": "metadata.csv order, first occurrence of each filename",
        "image_source": "images/<filename>. The path column in metadata.csv was not used to open files.",
        "metadata_linked": True,
        "metadata_not_used_as_model_input": [
            "condition",
            "mag_folder",
            "scale_folder",
            "scale_um",
            "grid_rows",
            "grid_cols",
            "num_crops",
            "status",
        ],
        "checkpoint_training_metrics_reported": False,
        "classification_accuracy_claimed": False,
        "ground_truth_labels": None,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved {raw.shape[0]} embeddings of dim {raw.shape[1]} to {output_dir}", flush=True)
    return summary


def load_saved_embeddings(experiment_1: Path = EXPERIMENT_1):
    raw_path = experiment_1 / "embeddings_raw.npy"
    l2_path = experiment_1 / "embeddings_l2.npy"
    csv_path = experiment_1 / "embeddings.csv"
    if not raw_path.is_file() or not l2_path.is_file() or not csv_path.is_file():
        raise FileNotFoundError("Experiment 1 outputs are missing. Run the embedding cells first.")

    raw = np.load(raw_path)
    normalized = np.load(l2_path)
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(normalized):
        raise RuntimeError("embeddings.csv row count does not match embeddings_l2.npy")
    filenames = [row["filename"] for row in rows]
    if len(set(filenames)) != len(filenames):
        raise RuntimeError("Duplicate filenames in experiment 1 embeddings")
    return raw, normalized, rows, filenames


def _write_embeddings_csv(path: Path, records, raw: np.ndarray, normalized: np.ndarray) -> None:
    dim = raw.shape[1]
    raw_cols = [f"raw_{i}" for i in range(dim)]
    l2_cols = [f"l2_{i}" for i in range(dim)]
    meta_cols = [col for col in METADATA_COLUMNS if col in records[0].metadata]
    extra_meta = [col for col in records[0].metadata if col not in meta_cols]
    fieldnames = ["embedding_row", *meta_cols, *extra_meta, *raw_cols, *l2_cols]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, record in enumerate(records):
            row = {"embedding_row": index, **record.metadata}
            for i in range(dim):
                row[f"raw_{i}"] = f"{raw[index, i]:.8g}"
                row[f"l2_{i}"] = f"{normalized[index, i]:.8g}"
            writer.writerow(row)
