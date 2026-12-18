"""Orchestrate four-way benchmark: 198 @ 8:1:1; prototypes support from 40-subset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fracture_representation.four_way_benchmark.barlow import adapt_barlow_twins_fold
from fracture_representation.four_way_benchmark.cache import build_embedding_cache
from fracture_representation.four_way_benchmark.simsiam_adapt import adapt_simsiam_fold
from fracture_representation.four_way_benchmark.coral import (
    apply_coral,
    fit_coral_transform,
    resolve_coral_source_embeddings,
    save_coral_fit,
)
from fracture_representation.four_way_benchmark.data import LABEL_NAMES, LabelledImage, label_matrix
from fracture_representation.four_way_benchmark.extractor import TinyViTFeatureExtractor
from fracture_representation.four_way_benchmark.metrics import (
    evaluate_multilabel,
    write_comparison_table,
    write_predictions_csv,
    write_simple_metrics,
)
from fracture_representation.four_way_benchmark.prototypes import (
    build_label_prototypes,
    sample_support_indices,
    save_prototypes,
    score_with_prototypes,
)
from fracture_representation.four_way_benchmark.supervised import train_multilabel_head


def _record_index_map(records: list[LabelledImage], image_meta: list[dict]) -> np.ndarray:
    name_to_row = {m["filename"]: int(m["embedding_row"]) for m in image_meta}
    rows, missing = [], []
    for r in records:
        if r.filename not in name_to_row:
            missing.append(r.filename)
        else:
            rows.append(name_to_row[r.filename])
    if missing:
        raise KeyError(f"Labelled images missing from embedding cache: {missing[:8]}")
    return np.asarray(rows, dtype=np.int64)


def build_zenodo_image_cache(
    extractor: TinyViTFeatureExtractor,
    all_image_paths: list[Path],
    output_dir: Path,
    cfg: dict,
) -> dict:
    X, meta = extractor.extract_image_embeddings(
        all_image_paths,
        patch_size=cfg["patch_size"],
        banner_mode=cfg["banner_mode"],
        banner_bottom_px=cfg["banner_bottom_px"],
        dark_frac_threshold=cfg["banner_dark_frac_threshold"],
        batch_size=cfg["feature_batch_size"],
    )
    prep = {
        "patch_size": cfg["patch_size"],
        "banner_mode": cfg["banner_mode"],
        "banner_bottom_px": cfg["banner_bottom_px"],
        "dark_frac_threshold": cfg["banner_dark_frac_threshold"],
        "normalize_mean": cfg["imagenet_mean"],
        "normalize_std": cfg["imagenet_std"],
        "resize_original_to_224": False,
    }
    return build_embedding_cache(
        output_dir,
        name="zenodo_frozen",
        image_embeddings=X,
        image_meta=meta,
        checkpoint_path=Path(cfg["zenodo_checkpoint"]),
        preprocessing_config=prep,
        encoder_info=extractor.info,
    )


def _pack(metrics: dict, status: str = "ok", note: str | None = None) -> dict:
    return {"status": status, "note": note, "metrics": metrics}


def run_experiment_1_zenodo(
    records: list[LabelledImage],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    embeddings: np.ndarray,
    image_meta: list[dict],
    output_dir: Path,
    cfg: dict,
) -> dict:
    Y = np.asarray(label_matrix(records), dtype=np.int64)
    emb_rows = _record_index_map(records, image_meta)
    X = embeddings[emb_rows]
    out = Path(output_dir)
    result = train_multilabel_head(
        X[train_idx],
        Y[train_idx],
        X[val_idx],
        Y[val_idx],
        checkpoint_path=out / "checkpoints" / "experiment_1_zenodo_frozen" / "head.pth",
        device=cfg["supervised_device"],
        hidden=cfg["mlp_hidden"],
        dropout=cfg["mlp_dropout"],
        epochs=cfg["supervised_epochs"],
        lr=cfg["supervised_lr"],
        weight_decay=cfg["supervised_weight_decay"],
        patience=cfg["supervised_patience"],
        seed=cfg["seed"],
    )
    # Reload best head probs on test
    from fracture_representation.four_way_benchmark.supervised import predict_multilabel_head

    test_probs = predict_multilabel_head(
        out / "checkpoints" / "experiment_1_zenodo_frozen" / "head.pth",
        X[test_idx],
        device=cfg["supervised_device"],
    )
    metrics = evaluate_multilabel(Y[test_idx], test_probs, threshold=cfg["decision_threshold"])
    write_predictions_csv(
        out / "predictions" / "experiment_1_zenodo_frozen" / "test_predictions.csv",
        [records[i].image_id for i in test_idx],
        [records[i].filename for i in test_idx],
        Y[test_idx],
        test_probs,
        cfg["decision_threshold"],
        "experiment_1_zenodo_frozen",
        "test",
    )
    write_simple_metrics(
        out / "metrics" / "experiment_1_zenodo_frozen" / "test_metrics.csv",
        "experiment_1_zenodo_frozen",
        metrics,
        extra={"n_train": int(len(train_idx)), "n_val": int(len(val_idx)), "best_val_loss": result["best_val_loss"]},
    )
    return _pack(metrics, note="Train/val/test on all 198 labels (8:1:1). Test metrics only.")


def run_experiment_2_barlow(
    records: list[LabelledImage],
    all_image_paths: list[Path],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    output_dir: Path,
    cfg: dict,
) -> dict:
    """Barlow on all images except val+test; supervised head on train labels; score test."""
    Y = np.asarray(label_matrix(records), dtype=np.int64)
    name_to_path = {p.name: p for p in all_image_paths}
    held_out_names = {records[i].filename for i in list(val_idx) + list(test_idx)}
    ssl_train_paths = [p for p in all_image_paths if p.name not in held_out_names]
    ssl_excl_paths = [name_to_path[n] for n in held_out_names if n in name_to_path]

    out = Path(output_dir)
    ckpt = out / "checkpoints" / "experiment_2_barlow_twins" / "adapted_encoder.pth"
    adapt_barlow_twins_fold(
        Path(cfg["zenodo_checkpoint"]),
        ssl_train_paths,
        ssl_excl_paths,
        ckpt,
        cfg,
    )

    embed_device = cfg.get("ssl_device") or cfg.get("feature_device")
    extractor = TinyViTFeatureExtractor(ckpt, device=embed_device)
    extractor.load_checkpoint()
    extractor.freeze_encoder()
    labelled_paths = [r.image_path for r in records]
    X, meta = extractor.extract_image_embeddings(
        labelled_paths,
        patch_size=cfg["patch_size"],
        banner_mode=cfg["banner_mode"],
        banner_bottom_px=cfg["banner_bottom_px"],
        dark_frac_threshold=cfg["banner_dark_frac_threshold"],
        batch_size=cfg["feature_batch_size"],
    )
    build_embedding_cache(
        out,
        name="barlow_adapted",
        image_embeddings=X,
        image_meta=meta,
        checkpoint_path=ckpt,
        preprocessing_config={
            "patch_size": cfg["patch_size"],
            "banner_mode": cfg["banner_mode"],
            "banner_bottom_px": cfg["banner_bottom_px"],
        },
        encoder_info=extractor.info,
    )
    result = train_multilabel_head(
        X[train_idx],
        Y[train_idx],
        X[val_idx],
        Y[val_idx],
        checkpoint_path=out / "checkpoints" / "experiment_2_barlow_twins" / "head.pth",
        device=cfg["supervised_device"],
        hidden=cfg["mlp_hidden"],
        dropout=cfg["mlp_dropout"],
        epochs=cfg["supervised_epochs"],
        lr=cfg["supervised_lr"],
        weight_decay=cfg["supervised_weight_decay"],
        patience=cfg["supervised_patience"],
        seed=cfg["seed"],
    )
    from fracture_representation.four_way_benchmark.supervised import predict_multilabel_head

    test_probs = predict_multilabel_head(
        out / "checkpoints" / "experiment_2_barlow_twins" / "head.pth",
        X[test_idx],
        device=cfg["supervised_device"],
    )
    metrics = evaluate_multilabel(Y[test_idx], test_probs, threshold=cfg["decision_threshold"])
    write_predictions_csv(
        out / "predictions" / "experiment_2_barlow_twins" / "test_predictions.csv",
        [records[i].image_id for i in test_idx],
        [records[i].filename for i in test_idx],
        Y[test_idx],
        test_probs,
        cfg["decision_threshold"],
        "experiment_2_barlow_twins",
        "test",
    )
    write_simple_metrics(
        out / "metrics" / "experiment_2_barlow_twins" / "test_metrics.csv",
        "experiment_2_barlow_twins",
        metrics,
        extra={
            "n_ssl_train_images": len(ssl_train_paths),
            "n_ssl_excluded": len(ssl_excl_paths),
            "best_val_loss": result["best_val_loss"],
        },
    )
    return _pack(
        metrics,
        note=(
            "Barlow SSL on all 198 except val+test images (GPU when available). "
            "Supervised head on train labels; metrics on test."
        ),
    )


def run_experiment_5_simsiam(
    records: list[LabelledImage],
    all_image_paths: list[Path],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    output_dir: Path,
    cfg: dict,
) -> dict:
    """SimSiam adaptation (same split/leakage rules as Barlow) + MLP; score test."""
    Y = np.asarray(label_matrix(records), dtype=np.int64)
    name_to_path = {p.name: p for p in all_image_paths}
    held_out_names = {records[i].filename for i in list(val_idx) + list(test_idx)}
    ssl_train_paths = [p for p in all_image_paths if p.name not in held_out_names]
    ssl_excl_paths = [name_to_path[n] for n in held_out_names if n in name_to_path]

    out = Path(output_dir)
    ckpt = out / "checkpoints" / "experiment_5_simsiam" / "adapted_encoder.pth"
    adapt_simsiam_fold(
        Path(cfg["zenodo_checkpoint"]),
        ssl_train_paths,
        ssl_excl_paths,
        ckpt,
        cfg,
    )

    embed_device = cfg.get("ssl_device") or cfg.get("feature_device")
    extractor = TinyViTFeatureExtractor(ckpt, device=embed_device)
    extractor.load_checkpoint()
    extractor.freeze_encoder()
    labelled_paths = [r.image_path for r in records]
    X, meta = extractor.extract_image_embeddings(
        labelled_paths,
        patch_size=cfg["patch_size"],
        banner_mode=cfg["banner_mode"],
        banner_bottom_px=cfg["banner_bottom_px"],
        dark_frac_threshold=cfg["banner_dark_frac_threshold"],
        batch_size=cfg["feature_batch_size"],
    )
    build_embedding_cache(
        out,
        name="simsiam_adapted",
        image_embeddings=X,
        image_meta=meta,
        checkpoint_path=ckpt,
        preprocessing_config={
            "patch_size": cfg["patch_size"],
            "banner_mode": cfg["banner_mode"],
            "banner_bottom_px": cfg["banner_bottom_px"],
        },
        encoder_info=extractor.info,
    )
    result = train_multilabel_head(
        X[train_idx],
        Y[train_idx],
        X[val_idx],
        Y[val_idx],
        checkpoint_path=out / "checkpoints" / "experiment_5_simsiam" / "head.pth",
        device=cfg["supervised_device"],
        hidden=cfg["mlp_hidden"],
        dropout=cfg["mlp_dropout"],
        epochs=cfg["supervised_epochs"],
        lr=cfg["supervised_lr"],
        weight_decay=cfg["supervised_weight_decay"],
        patience=cfg["supervised_patience"],
        seed=cfg["seed"],
    )
    from fracture_representation.four_way_benchmark.supervised import predict_multilabel_head

    test_probs = predict_multilabel_head(
        out / "checkpoints" / "experiment_5_simsiam" / "head.pth",
        X[test_idx],
        device=cfg["supervised_device"],
    )
    metrics = evaluate_multilabel(Y[test_idx], test_probs, threshold=cfg["decision_threshold"])
    write_predictions_csv(
        out / "predictions" / "experiment_5_simsiam" / "test_predictions.csv",
        [records[i].image_id for i in test_idx],
        [records[i].filename for i in test_idx],
        Y[test_idx],
        test_probs,
        cfg["decision_threshold"],
        "experiment_5_simsiam",
        "test",
    )
    write_simple_metrics(
        out / "metrics" / "experiment_5_simsiam" / "test_metrics.csv",
        "experiment_5_simsiam",
        metrics,
        extra={
            "n_ssl_train_images": len(ssl_train_paths),
            "n_ssl_excluded": len(ssl_excl_paths),
            "best_val_loss": result["best_val_loss"],
        },
    )
    return _pack(
        metrics,
        note=(
            "SimSiam SSL on all 198 except val+test images (GPU when available). "
            "Proj/pred heads discarded; same MLP + test metrics as Barlow."
        ),
    )


def run_experiment_3_coral(
    records: list[LabelledImage],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    embeddings: np.ndarray,
    image_meta: list[dict],
    output_dir: Path,
    cfg: dict,
) -> dict:
    source_X, source_report = resolve_coral_source_embeddings(cfg)
    out = Path(output_dir)
    (out / "metrics" / "experiment_3_coral").mkdir(parents=True, exist_ok=True)
    (out / "metrics" / "experiment_3_coral" / "source_availability.json").write_text(
        json.dumps(source_report, indent=2), encoding="utf-8"
    )
    if source_X is None:
        empty = {
            "threshold": cfg["decision_threshold"],
            "macro_f1": None,
            "per_label": {},
            "n_images": int(len(test_idx)),
        }
        return _pack(empty, status="blocked_missing_source", note=source_report["reason"])

    Y = np.asarray(label_matrix(records), dtype=np.int64)
    emb_rows = _record_index_map(records, image_meta)
    X = embeddings[emb_rows]
    coral_fit = fit_coral_transform(source_X, X[train_idx], epsilon=cfg["coral_epsilon"])
    save_coral_fit(coral_fit, out / "checkpoints" / "experiment_3_coral" / "coral.npz")
    X_train = apply_coral(X[train_idx], coral_fit)
    X_val = apply_coral(X[val_idx], coral_fit)
    X_test = apply_coral(X[test_idx], coral_fit)
    result = train_multilabel_head(
        X_train,
        Y[train_idx],
        X_val,
        Y[val_idx],
        checkpoint_path=out / "checkpoints" / "experiment_3_coral" / "head.pth",
        device=cfg["supervised_device"],
        hidden=cfg["mlp_hidden"],
        dropout=cfg["mlp_dropout"],
        epochs=cfg["supervised_epochs"],
        lr=cfg["supervised_lr"],
        weight_decay=cfg["supervised_weight_decay"],
        patience=cfg["supervised_patience"],
        seed=cfg["seed"],
    )
    from fracture_representation.four_way_benchmark.supervised import predict_multilabel_head

    test_probs = predict_multilabel_head(
        out / "checkpoints" / "experiment_3_coral" / "head.pth",
        X_test,
        device=cfg["supervised_device"],
    )
    metrics = evaluate_multilabel(Y[test_idx], test_probs, threshold=cfg["decision_threshold"])
    write_predictions_csv(
        out / "predictions" / "experiment_3_coral" / "test_predictions.csv",
        [records[i].image_id for i in test_idx],
        [records[i].filename for i in test_idx],
        Y[test_idx],
        test_probs,
        cfg["decision_threshold"],
        "experiment_3_coral",
        "test",
    )
    write_simple_metrics(
        out / "metrics" / "experiment_3_coral" / "test_metrics.csv",
        "experiment_3_coral",
        metrics,
        extra={"best_val_loss": result["best_val_loss"]},
    )
    return _pack(metrics, note="CORAL fit on train target stats only; metrics on test.")


def run_experiment_4_prototypes(
    records: list[LabelledImage],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    embeddings: np.ndarray,
    image_meta: list[dict],
    output_dir: Path,
    cfg: dict,
) -> dict:
    """Prototype support from included_in_40 ∩ train only; evaluate on same test set."""
    Y = np.asarray(label_matrix(records), dtype=np.int64)
    emb_rows = _record_index_map(records, image_meta)
    X = embeddings[emb_rows]
    out = Path(output_dir)

    train_set = set(map(int, train_idx))
    support_pool = np.asarray(
        [i for i, r in enumerate(records) if r.included_in_40 and i in train_set],
        dtype=np.int64,
    )
    support_info = {
        "n_included_in_40_total": int(sum(r.included_in_40 for r in records)),
        "n_support_pool_train_only": int(len(support_pool)),
        "excluded_from_support": "val/test images never used as prototypes",
    }
    if len(support_pool) < 2:
        empty = {
            "threshold": cfg["decision_threshold"],
            "macro_f1": None,
            "per_label": {},
            "n_images": int(len(test_idx)),
        }
        return _pack(
            empty,
            status="blocked_too_few_support",
            note=f"Need included_in_40 ∩ train; got {len(support_pool)}. {support_info}",
        )

    budget_results = {}
    primary_metrics = None
    for budget in cfg["prototype_budgets"]:
        # sample relative to support_pool labels
        Y_pool = Y[support_pool]
        local_idx, sample_meta = sample_support_indices(
            Y_pool, budget=budget, seed=cfg["seed"]
        )
        if local_idx is None:
            budget_results[str(budget)] = {"skipped": True, **sample_meta}
            continue
        abs_support = support_pool[local_idx]
        prototypes = build_label_prototypes(X[abs_support], Y[abs_support])
        save_prototypes(
            prototypes,
            out
            / "checkpoints"
            / "experiment_4_prototypes"
            / f"budget_{budget}_prototypes.npz",
        )
        scores, available = score_with_prototypes(X[test_idx], prototypes)
        probs = 1.0 / (1.0 + np.exp(-5.0 * scores))
        metrics = evaluate_multilabel(
            Y[test_idx],
            probs,
            threshold=cfg["decision_threshold"],
            available_labels=available,
        )
        write_predictions_csv(
            out
            / "predictions"
            / "experiment_4_prototypes"
            / f"budget_{budget}_test_predictions.csv",
            [records[i].image_id for i in test_idx],
            [records[i].filename for i in test_idx],
            Y[test_idx],
            probs,
            cfg["decision_threshold"],
            f"experiment_4_prototypes_budget_{budget}",
            "test",
        )
        write_simple_metrics(
            out / "metrics" / "experiment_4_prototypes" / f"budget_{budget}_test_metrics.csv",
            f"experiment_4_prototypes_budget_{budget}",
            metrics,
            extra={
                **support_info,
                "budget": budget,
                "n_support_used": int(len(abs_support)),
            },
        )
        budget_results[str(budget)] = {
            "metrics": metrics,
            "sample_meta": sample_meta,
            "n_support_used": int(len(abs_support)),
        }
        if budget == "all" or primary_metrics is None:
            primary_metrics = metrics

    packed = _pack(
        primary_metrics or {"macro_f1": None, "per_label": {}, "n_images": int(len(test_idx))},
        note=(
            "Reference-style prototypes: support from included_in_40 ∩ train only "
            f"(~40 subset). Same test set as other experiments. {support_info}"
        ),
    )
    packed["support_info"] = support_info
    packed["budgets"] = budget_results
    (out / "metrics" / "experiment_4_prototypes").mkdir(parents=True, exist_ok=True)
    (out / "metrics" / "experiment_4_prototypes" / "aggregate.json").write_text(
        json.dumps(packed, indent=2), encoding="utf-8"
    )
    return packed


def write_final_comparison(aggregates: dict[str, dict], output_dir: Path) -> Path:
    return write_comparison_table(aggregates, output_dir)
