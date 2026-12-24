"""Fixed-20 downstream suite on one multi-res VICReg encoder.

Heads:
  1) last-stage supervised FT (+ MLP from FT; prototypes on FT embeddings)
  2) MLP head only (frozen encoder)
  3) prototype included_in_40 ∩ train
  4) prototype all_train
"""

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
from fracture_representation.four_way_benchmark.multi_res_vicreg_adapt import (
    adapt_multi_res_vicreg,
)
from fracture_representation.four_way_benchmark.prototypes import (
    build_label_prototypes,
    score_with_prototypes,
)
from fracture_representation.four_way_benchmark.supervised import (
    predict_multilabel_head,
    train_multilabel_head,
)
from fracture_representation.four_way_benchmark.supervised_backbone_adapt import (
    adapt_supervised_final_stage,
)


def _record_rows(records: list[LabelledImage], image_meta: list[dict]) -> np.ndarray:
    name_to_row = {str(m["filename"]): int(m["embedding_row"]) for m in image_meta}
    missing = [r.filename for r in records if r.filename not in name_to_row]
    if missing:
        raise KeyError(f"Missing adapted embeddings for: {missing[:8]}")
    return np.asarray([name_to_row[r.filename] for r in records], dtype=np.int64)


def _embed_all(
    checkpoint: Path,
    all_image_paths: list[Path],
    records: list[LabelledImage],
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray]:
    extractor = TinyViTFeatureExtractor(checkpoint, device=cfg.get("feature_device"))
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
    return X, Y


def _prototype_eval(
    X: np.ndarray,
    Y: np.ndarray,
    records: list[LabelledImage],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    support_mode: str,
    threshold: float,
    out: Path,
    tag: str,
) -> dict:
    train_set = set(map(int, train_idx))
    if support_mode == "included_in_40_intersect_train":
        support_idx = np.asarray(
            [i for i, r in enumerate(records) if i in train_set and r.included_in_40],
            dtype=np.int64,
        )
    elif support_mode == "all_train":
        support_idx = np.asarray(sorted(train_set), dtype=np.int64)
    else:
        raise ValueError(support_mode)
    if len(support_idx) < 2:
        return {"n_support": int(len(support_idx)), "metrics": {}, "skipped": True}

    prototypes = build_label_prototypes(X[support_idx], Y[support_idx])
    scores, available = score_with_prototypes(X[test_idx], prototypes)
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    probs = 1.0 / (1.0 + np.exp(-5.0 * scores))
    metrics = evaluate_multilabel(
        Y[test_idx],
        probs,
        threshold=threshold,
        available_labels=available,
    )
    write_predictions_csv(
        out / "predictions" / f"{tag}_prototype_{support_mode}_test.csv",
        [records[i].image_id for i in test_idx],
        [records[i].filename for i in test_idx],
        Y[test_idx],
        probs,
        threshold,
        f"{tag}_prototype_{support_mode}",
        "test",
    )
    return {"n_support": int(len(support_idx)), "metrics": metrics, "skipped": False}


def _mlp_eval(
    X: np.ndarray,
    Y: np.ndarray,
    records: list[LabelledImage],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    cfg: dict,
    out: Path,
    tag: str,
) -> dict:
    mlp_dir = out / "checkpoints" / tag / "mlp"
    mlp_dir.mkdir(parents=True, exist_ok=True)
    mlp_ckpt = mlp_dir / "head.pth"
    train_multilabel_head(
        X[train_idx],
        Y[train_idx],
        X[val_idx],
        Y[val_idx],
        mlp_ckpt,
        device=cfg.get("supervised_device") or cfg.get("feature_device"),
        hidden=int(cfg.get("mlp_hidden", 128)),
        dropout=float(cfg.get("mlp_dropout", 0.3)),
    )
    probs = predict_multilabel_head(
        mlp_ckpt,
        X[test_idx],
        device=cfg.get("supervised_device") or cfg.get("feature_device"),
    )
    metrics = evaluate_multilabel(
        Y[test_idx],
        probs,
        threshold=cfg["decision_threshold"],
    )
    write_predictions_csv(
        out / "predictions" / f"{tag}_mlp_test.csv",
        [records[i].image_id for i in test_idx],
        [records[i].filename for i in test_idx],
        Y[test_idx],
        probs,
        cfg["decision_threshold"],
        f"{tag}_mlp",
        "test",
    )
    return metrics


def run_multi_res_vicreg_fixed20_suite(
    records: list[LabelledImage],
    all_image_paths: list[Path],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    zenodo_checkpoint: Path,
    output_dir: Path,
    cfg: dict,
    run_ssl: bool = True,
    run_ft: bool = True,
) -> dict:
    """One multi-res VICReg encoder + four downstream heads on Fixed 158/20/20."""
    train_idx = np.asarray(train_idx, dtype=int)
    val_idx = np.asarray(val_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)
    out = Path(output_dir)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "metrics").mkdir(parents=True, exist_ok=True)

    held_out = set(int(i) for i in list(val_idx) + list(test_idx))
    ssl_train_paths = [r.image_path for i, r in enumerate(records) if i not in held_out]
    ssl_excluded_paths = [r.image_path for i, r in enumerate(records) if i in held_out]

    ckpt_dir = out / "checkpoints" / "vicreg" / "multi_res_fixed811"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ssl_ckpt = ckpt_dir / "adapted_encoder.pth"

    ssl_info = None
    if run_ssl or not ssl_ckpt.is_file():
        ssl_info = adapt_multi_res_vicreg(
            Path(zenodo_checkpoint),
            ssl_train_paths,
            ssl_excluded_paths,
            ssl_ckpt,
            cfg,
        )
    else:
        ssl_info = {"checkpoint": str(ssl_ckpt), "reused_existing": True}

    X_ssl, Y = _embed_all(ssl_ckpt, all_image_paths, records, cfg)
    tag = "multi_res_vicreg"

    mlp_metrics = _mlp_eval(
        X_ssl, Y, records, train_idx, val_idx, test_idx, cfg, out, f"{tag}_frozen"
    )
    proto_40 = _prototype_eval(
        X_ssl,
        Y,
        records,
        train_idx,
        test_idx,
        "included_in_40_intersect_train",
        cfg["decision_threshold"],
        out,
        tag,
    )
    proto_all = _prototype_eval(
        X_ssl,
        Y,
        records,
        train_idx,
        test_idx,
        "all_train",
        cfg["decision_threshold"],
        out,
        tag,
    )

    ft_block: dict = {"skipped": True}
    if run_ft:
        ft_ckpt = out / "checkpoints" / "multi_res_vicreg_ft" / "adapted_encoder.pth"
        train_paths = [records[i].image_path for i in train_idx]
        val_paths = [records[i].image_path for i in val_idx]
        adapt_supervised_final_stage(
            ssl_ckpt,  # continue from multi-res SSL encoder
            train_paths,
            Y[train_idx],
            val_paths,
            Y[val_idx],
            ft_ckpt,
            cfg,
        )
        X_ft, _ = _embed_all(ft_ckpt, all_image_paths, records, cfg)
        ft_mlp = _mlp_eval(
            X_ft, Y, records, train_idx, val_idx, test_idx, cfg, out, f"{tag}_ft"
        )
        ft_proto_40 = _prototype_eval(
            X_ft,
            Y,
            records,
            train_idx,
            test_idx,
            "included_in_40_intersect_train",
            cfg["decision_threshold"],
            out,
            f"{tag}_ft",
        )
        ft_proto_all = _prototype_eval(
            X_ft,
            Y,
            records,
            train_idx,
            test_idx,
            "all_train",
            cfg["decision_threshold"],
            out,
            f"{tag}_ft",
        )
        ft_block = {
            "skipped": False,
            "checkpoint": str(ft_ckpt),
            "mlp": ft_mlp,
            "prototype_40": ft_proto_40,
            "prototype_all_train": ft_proto_all,
        }

    result = {
        "split": {
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "n_test": int(len(test_idx)),
            "train_excludes_val_test_from_ssl": True,
        },
        "ssl": ssl_info,
        "ssl_checkpoint": str(ssl_ckpt),
        "mlp_head_only": mlp_metrics,
        "prototype_40": proto_40,
        "prototype_all_train": proto_all,
        "last_stage_ft": ft_block,
        "note": (
            "Additive multi-res VICReg (one Fixed-20 encoder). "
            "LOSO fold-specific VICReg left unchanged for the record."
        ),
    }
    metrics_path = out / "metrics" / "multi_res_vicreg_fixed20_suite.json"
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["metrics_json"] = str(metrics_path)
    return result
