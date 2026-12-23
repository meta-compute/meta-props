"""Leakage-controlled fixed 20-image downstream evaluation for VICReg."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fracture_representation.four_way_benchmark.data import (
    LabelledImage,
    label_matrix,
)
from fracture_representation.four_way_benchmark.extractor import TinyViTFeatureExtractor
from fracture_representation.four_way_benchmark.metrics import (
    evaluate_multilabel,
    write_predictions_csv,
)
from fracture_representation.four_way_benchmark.prototypes import (
    build_label_prototypes,
    score_with_prototypes,
)
from fracture_representation.four_way_benchmark.supervised import (
    predict_multilabel_head,
    train_multilabel_head,
)
from fracture_representation.four_way_benchmark.vicreg_adapt import adapt_vicreg_fold


def _record_rows(records: list[LabelledImage], image_meta: list[dict]) -> np.ndarray:
    name_to_row = {str(m["filename"]): int(m["embedding_row"]) for m in image_meta}
    missing = [r.filename for r in records if r.filename not in name_to_row]
    if missing:
        raise KeyError(f"Missing adapted embeddings for: {missing[:8]}")
    return np.asarray([name_to_row[r.filename] for r in records], dtype=np.int64)


def run_fixed20_vicreg_downstream(
    records: list[LabelledImage],
    all_image_paths: list[Path],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    zenodo_checkpoint: Path,
    output_dir: Path,
    cfg: dict,
) -> dict:
    """Adapt on fixed-split train parents, then evaluate MLP and prototypes on fixed test."""
    train_idx = np.asarray(train_idx, dtype=int)
    val_idx = np.asarray(val_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)
    out = Path(output_dir)

    held_out = set(int(i) for i in list(val_idx) + list(test_idx))
    ssl_train_paths = [r.image_path for i, r in enumerate(records) if i not in held_out]
    ssl_excluded_paths = [r.image_path for i, r in enumerate(records) if i in held_out]

    ckpt_dir = out / "checkpoints" / "vicreg" / "fixed_811"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / "adapted_encoder.pth"
    adapt_vicreg_fold(
        Path(zenodo_checkpoint),
        ssl_train_paths,
        ssl_excluded_paths,
        ckpt,
        cfg,
    )

    extractor = TinyViTFeatureExtractor(ckpt, device=cfg.get("feature_device"))
    extractor.load_checkpoint()
    extractor.freeze_encoder()
    embeddings, image_meta = extractor.extract_image_embeddings(
        all_image_paths,
        patch_size=cfg["patch_size"],
        banner_mode=cfg["banner_mode"],
        banner_bottom_px=cfg["banner_bottom_px"],
        dark_frac_threshold=cfg["banner_dark_frac_threshold"],
        batch_size=cfg["feature_batch_size"],
    )
    X = np.asarray(embeddings)[_record_rows(records, image_meta)]
    Y = np.asarray(label_matrix(records), dtype=np.int64)

    mlp_dir = out / "checkpoints" / "fixed20_downstream" / "vicreg_mlp"
    mlp_dir.mkdir(parents=True, exist_ok=True)
    mlp_ckpt = mlp_dir / "head.pth"
    train_multilabel_head(
        X[train_idx],
        Y[train_idx],
        X[val_idx],
        Y[val_idx],
        mlp_ckpt,
        device=cfg.get("supervised_device"),
    )
    mlp_probs = predict_multilabel_head(
        mlp_ckpt,
        X[test_idx],
        device=cfg.get("supervised_device"),
    )
    mlp_metrics = evaluate_multilabel(
        Y[test_idx],
        mlp_probs,
        threshold=cfg["decision_threshold"],
    )
    write_predictions_csv(
        out / "predictions" / "fixed20_vicreg_mlp_test.csv",
        [records[i].image_id for i in test_idx],
        [records[i].filename for i in test_idx],
        Y[test_idx],
        mlp_probs,
        cfg["decision_threshold"],
        "fixed20_vicreg_mlp",
        "test",
    )

    prototype_results = {}
    train_set = set(map(int, train_idx))
    support_modes = {
        "included_in_40_intersect_train": np.asarray(
            [i for i, r in enumerate(records) if i in train_set and r.included_in_40],
            dtype=np.int64,
        ),
        "all_train": np.asarray(sorted(train_set), dtype=np.int64),
    }
    for support_mode, support_idx in support_modes.items():
        if len(support_idx) < 2:
            continue
        prototypes = build_label_prototypes(X[support_idx], Y[support_idx])
        scores, available = score_with_prototypes(X[test_idx], prototypes)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        probs = 1.0 / (1.0 + np.exp(-5.0 * scores))
        metrics = evaluate_multilabel(
            Y[test_idx],
            probs,
            threshold=cfg["decision_threshold"],
            available_labels=available,
        )
        write_predictions_csv(
            out / "predictions" / f"fixed20_vicreg_prototype_{support_mode}_test.csv",
            [records[i].image_id for i in test_idx],
            [records[i].filename for i in test_idx],
            Y[test_idx],
            probs,
            cfg["decision_threshold"],
            f"fixed20_vicreg_prototype_{support_mode}",
            "test",
        )
        prototype_results[support_mode] = {
            "n_support": int(len(support_idx)),
            "metrics": metrics,
        }

    result = {
        "split": {
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "n_test": int(len(test_idx)),
            "train_excludes_val_test_from_ssl": True,
        },
        "checkpoint": str(ckpt),
        "mlp": mlp_metrics,
        "prototypes": prototype_results,
    }
    metrics_dir = out / "metrics" / "fixed20_vicreg"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "aggregate.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    return result


def run_fixed20_existing_vicreg_checkpoint(
    records: list[LabelledImage],
    all_image_paths: list[Path],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    adapted_checkpoint: Path,
    output_dir: Path,
    cfg: dict,
    ssl_train_idx: np.ndarray | None = None,
) -> dict:
    """Reuse one adapted VICReg encoder; downstream MLP/prototypes run on CPU."""
    train_idx = np.asarray(train_idx, dtype=int)
    val_idx = np.asarray(val_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)
    adapted_checkpoint = Path(adapted_checkpoint)
    if not adapted_checkpoint.is_file():
        raise FileNotFoundError(f"Adapted VICReg checkpoint not found: {adapted_checkpoint}")

    out = Path(output_dir)
    extractor = TinyViTFeatureExtractor(
        adapted_checkpoint,
        device=cfg.get("feature_device", "cpu"),
    )
    extractor.load_checkpoint()
    extractor.freeze_encoder()
    embeddings, image_meta = extractor.extract_image_embeddings(
        all_image_paths,
        patch_size=cfg["patch_size"],
        banner_mode=cfg["banner_mode"],
        banner_bottom_px=cfg["banner_bottom_px"],
        dark_frac_threshold=cfg["banner_dark_frac_threshold"],
        batch_size=cfg["feature_batch_size"],
    )
    X = np.asarray(embeddings)[_record_rows(records, image_meta)]
    Y = np.asarray(label_matrix(records), dtype=np.int64)

    leakage = None
    if ssl_train_idx is not None:
        ssl_train_set = set(map(int, np.asarray(ssl_train_idx, dtype=int)))
        test_set = set(map(int, test_idx))
        overlap = sorted(ssl_train_set & test_set)
        leakage = {
            "n_fixed_test_in_ssl_train": int(len(overlap)),
            "fixed_test_in_ssl_train_indices": overlap,
            "fixed_test_in_ssl_train_filenames": [records[i].filename for i in overlap],
        }

    mlp_dir = out / "checkpoints" / "fixed20_existing_vicreg" / "mlp"
    mlp_dir.mkdir(parents=True, exist_ok=True)
    mlp_ckpt = mlp_dir / "head.pth"
    train_multilabel_head(
        X[train_idx],
        Y[train_idx],
        X[val_idx],
        Y[val_idx],
        mlp_ckpt,
        device="cpu",
    )
    mlp_probs = predict_multilabel_head(mlp_ckpt, X[test_idx], device="cpu")
    mlp_metrics = evaluate_multilabel(
        Y[test_idx],
        mlp_probs,
        threshold=cfg["decision_threshold"],
    )
    write_predictions_csv(
        out / "predictions" / "fixed20_existing_vicreg_mlp_test.csv",
        [records[i].image_id for i in test_idx],
        [records[i].filename for i in test_idx],
        Y[test_idx],
        mlp_probs,
        cfg["decision_threshold"],
        "fixed20_existing_vicreg_mlp",
        "test",
    )

    prototype_results = {}
    train_set = set(map(int, train_idx))
    support_modes = {
        "included_in_40_intersect_train": np.asarray(
            [i for i, r in enumerate(records) if i in train_set and r.included_in_40],
            dtype=np.int64,
        ),
        "all_train": np.asarray(sorted(train_set), dtype=np.int64),
    }
    for support_mode, support_idx in support_modes.items():
        if len(support_idx) < 2:
            continue
        prototypes = build_label_prototypes(X[support_idx], Y[support_idx])
        scores, available = score_with_prototypes(X[test_idx], prototypes)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        probs = 1.0 / (1.0 + np.exp(-5.0 * scores))
        metrics = evaluate_multilabel(
            Y[test_idx],
            probs,
            threshold=cfg["decision_threshold"],
            available_labels=available,
        )
        write_predictions_csv(
            out / "predictions" / f"fixed20_existing_vicreg_prototype_{support_mode}_test.csv",
            [records[i].image_id for i in test_idx],
            [records[i].filename for i in test_idx],
            Y[test_idx],
            probs,
            cfg["decision_threshold"],
            f"fixed20_existing_vicreg_prototype_{support_mode}",
            "test",
        )
        prototype_results[support_mode] = {
            "n_support": int(len(support_idx)),
            "metrics": metrics,
        }

    result = {
        "checkpoint": str(adapted_checkpoint),
        "feature_device": "cpu",
        "mlp_device": "cpu",
        "ssl_test_overlap_audit": leakage,
        "mlp": mlp_metrics,
        "prototypes": prototype_results,
    }
    metrics_dir = out / "metrics" / "fixed20_existing_vicreg"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "aggregate.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    return result
