"""Experiment 9 closing shots: VICReg SSL + supervised-adapt few-shot prototypes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fracture_representation.four_way_benchmark.cache import build_embedding_cache
from fracture_representation.four_way_benchmark.data import LabelledImage, label_matrix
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
from fracture_representation.four_way_benchmark.supervised import (
    predict_multilabel_head,
    train_multilabel_head,
)
from fracture_representation.four_way_benchmark.supervised_backbone_adapt import (
    adapt_supervised_final_stage,
)
from fracture_representation.four_way_benchmark.vicreg_adapt import adapt_vicreg_fold


def _pack(metrics: dict, status: str = "ok", note: str | None = None) -> dict:
    return {"status": status, "note": note, "metrics": metrics}


def _embed_with_checkpoint(
    checkpoint: Path,
    image_paths: list[Path],
    output_dir: Path,
    cache_name: str,
    cfg: dict,
) -> tuple[np.ndarray, list[dict]]:
    extractor = TinyViTFeatureExtractor(checkpoint, device=cfg.get("feature_device"))
    extractor.load_checkpoint()
    extractor.freeze_encoder()
    X, meta = extractor.extract_image_embeddings(
        image_paths,
        patch_size=cfg["patch_size"],
        banner_mode=cfg["banner_mode"],
        banner_bottom_px=cfg["banner_bottom_px"],
        dark_frac_threshold=cfg["banner_dark_frac_threshold"],
        batch_size=cfg["feature_batch_size"],
    )
    build_embedding_cache(
        output_dir,
        name=cache_name,
        image_embeddings=X,
        image_meta=meta,
        checkpoint_path=checkpoint,
        preprocessing_config={
            "patch_size": cfg["patch_size"],
            "banner_mode": cfg["banner_mode"],
            "banner_bottom_px": cfg["banner_bottom_px"],
        },
        encoder_info=extractor.info,
    )
    return X, meta


def _record_rows(records: list[LabelledImage], image_meta: list[dict]) -> np.ndarray:
    name_to_row = {m["filename"]: int(m["embedding_row"]) for m in image_meta}
    rows = []
    missing = []
    for r in records:
        if r.filename not in name_to_row:
            missing.append(r.filename)
        else:
            rows.append(name_to_row[r.filename])
    if missing:
        raise KeyError(f"Missing embeddings for: {missing[:8]}")
    return np.asarray(rows, dtype=np.int64)


def run_prototypes_on_embeddings(
    records: list[LabelledImage],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    embeddings: np.ndarray,
    image_meta: list[dict],
    output_dir: Path,
    cfg: dict,
    experiment_name: str,
    support_mode: str = "included_in_40_intersect_train",
) -> dict:
    """Prototype scoring; support_mode: included_in_40_intersect_train | all_train."""
    Y = np.asarray(label_matrix(records), dtype=np.int64)
    emb_rows = _record_rows(records, image_meta)
    X = embeddings[emb_rows]
    out = Path(output_dir)
    train_set = set(map(int, train_idx))

    if support_mode == "all_train":
        support_pool = np.asarray(sorted(train_set), dtype=np.int64)
    else:
        support_pool = np.asarray(
            [i for i, r in enumerate(records) if r.included_in_40 and i in train_set],
            dtype=np.int64,
        )

    support_info = {
        "support_mode": support_mode,
        "n_included_in_40_total": int(sum(r.included_in_40 for r in records)),
        "n_support_pool": int(len(support_pool)),
        "excluded_from_support": "val/test images never used as prototypes",
    }
    if len(support_pool) < 2:
        return _pack(
            {"macro_f1": None, "per_label": {}, "n_images": int(len(test_idx))},
            status="blocked_too_few_support",
            note=str(support_info),
        )

    budget_results = {}
    primary = None
    for budget in cfg.get("prototype_budgets", ["all"]):
        Y_pool = Y[support_pool]
        local_idx, sample_meta = sample_support_indices(Y_pool, budget=budget, seed=cfg["seed"])
        if local_idx is None:
            budget_results[str(budget)] = {"skipped": True, **sample_meta}
            continue
        abs_support = support_pool[local_idx]
        prototypes = build_label_prototypes(X[abs_support], Y[abs_support])
        save_prototypes(
            prototypes,
            out / "checkpoints" / experiment_name / f"budget_{budget}_prototypes.npz",
        )
        scores, available = score_with_prototypes(X[test_idx], prototypes)
        probs = 1.0 / (1.0 + np.exp(-5.0 * scores))
        metrics = evaluate_multilabel(
            Y[test_idx], probs, threshold=cfg["decision_threshold"], available_labels=available
        )
        write_predictions_csv(
            out / "predictions" / experiment_name / f"budget_{budget}_test_predictions.csv",
            [records[i].image_id for i in test_idx],
            [records[i].filename for i in test_idx],
            Y[test_idx],
            probs,
            cfg["decision_threshold"],
            f"{experiment_name}_budget_{budget}",
            "test",
        )
        write_simple_metrics(
            out / "metrics" / experiment_name / f"budget_{budget}_test_metrics.csv",
            f"{experiment_name}_budget_{budget}",
            metrics,
            extra={**support_info, "budget": budget, "n_support_used": int(len(abs_support))},
        )
        budget_results[str(budget)] = {
            "metrics": metrics,
            "sample_meta": sample_meta,
            "n_support_used": int(len(abs_support)),
        }
        if budget == "all" or primary is None:
            primary = metrics

    packed = _pack(
        primary or {"macro_f1": None, "per_label": {}, "n_images": int(len(test_idx))},
        note=f"Prototypes ({support_mode}). {support_info}",
    )
    packed["support_info"] = support_info
    packed["budgets"] = budget_results
    (out / "metrics" / experiment_name).mkdir(parents=True, exist_ok=True)
    (out / "metrics" / experiment_name / "aggregate.json").write_text(
        json.dumps(packed, indent=2), encoding="utf-8"
    )
    return packed


def run_shot_a_vicreg(
    records: list[LabelledImage],
    all_image_paths: list[Path],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    output_dir: Path,
    cfg: dict,
) -> dict:
    """Shot A: VICReg SSL → MLP + prototypes (40-subset support)."""
    Y = np.asarray(label_matrix(records), dtype=np.int64)
    name_to_path = {p.name: p for p in all_image_paths}
    held_out = {records[i].filename for i in list(val_idx) + list(test_idx)}
    ssl_train_paths = [p for p in all_image_paths if p.name not in held_out]
    ssl_excl = [name_to_path[n] for n in held_out if n in name_to_path]

    out = Path(output_dir)
    ckpt = out / "checkpoints" / "shot_a_vicreg" / "adapted_encoder.pth"
    adapt_vicreg_fold(Path(cfg["zenodo_checkpoint"]), ssl_train_paths, ssl_excl, ckpt, cfg)

    labelled_paths = [r.image_path for r in records]
    X, meta = _embed_with_checkpoint(ckpt, labelled_paths, out, "vicreg_adapted", cfg)
    emb_rows = _record_rows(records, meta)
    Xr = X[emb_rows]

    head_result = train_multilabel_head(
        Xr[train_idx],
        Y[train_idx],
        Xr[val_idx],
        Y[val_idx],
        checkpoint_path=out / "checkpoints" / "shot_a_vicreg" / "head.pth",
        device=cfg["supervised_device"],
        hidden=cfg["mlp_hidden"],
        dropout=cfg["mlp_dropout"],
        epochs=cfg["supervised_epochs"],
        lr=cfg["supervised_lr"],
        weight_decay=cfg["supervised_weight_decay"],
        patience=cfg["supervised_patience"],
        seed=cfg["seed"],
    )
    test_probs = predict_multilabel_head(
        out / "checkpoints" / "shot_a_vicreg" / "head.pth",
        Xr[test_idx],
        device=cfg["supervised_device"],
    )
    mlp_metrics = evaluate_multilabel(Y[test_idx], test_probs, threshold=cfg["decision_threshold"])
    write_predictions_csv(
        out / "predictions" / "shot_a_vicreg" / "mlp_test_predictions.csv",
        [records[i].image_id for i in test_idx],
        [records[i].filename for i in test_idx],
        Y[test_idx],
        test_probs,
        cfg["decision_threshold"],
        "shot_a_vicreg_mlp",
        "test",
    )
    write_simple_metrics(
        out / "metrics" / "shot_a_vicreg" / "mlp_test_metrics.csv",
        "shot_a_vicreg_mlp",
        mlp_metrics,
        extra={
            "n_ssl_train_images": len(ssl_train_paths),
            "best_val_loss": head_result["best_val_loss"],
        },
    )

    proto = run_prototypes_on_embeddings(
        records,
        train_idx,
        test_idx,
        X,
        meta,
        out,
        cfg,
        experiment_name="shot_a_vicreg_prototype",
        support_mode="included_in_40_intersect_train",
    )
    return {
        "status": "ok",
        "note": "VICReg SSL (SEM-safe augs, grad accum, light Zenodo preserve) + MLP/prototypes",
        "mlp": _pack(mlp_metrics),
        "prototype": proto,
        "metrics": proto.get("metrics") or mlp_metrics,
    }


def run_shot_b_supervised_prototypes(
    records: list[LabelledImage],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    output_dir: Path,
    cfg: dict,
) -> dict:
    """Shot B: supervised last-stage adapt → prototypes (40-subset + optional all-train)."""
    Y = np.asarray(label_matrix(records), dtype=np.int64)
    out = Path(output_dir)
    train_paths = [records[i].image_path for i in train_idx]
    val_paths = [records[i].image_path for i in val_idx]
    ckpt = out / "checkpoints" / "shot_b_supervised_adapt" / "adapted_encoder.pth"

    adapt_supervised_final_stage(
        Path(cfg["zenodo_checkpoint"]),
        train_paths,
        Y[train_idx],
        val_paths,
        Y[val_idx],
        ckpt,
        cfg,
    )

    labelled_paths = [r.image_path for r in records]
    X, meta = _embed_with_checkpoint(ckpt, labelled_paths, out, "supervised_adapted", cfg)

    proto_40 = run_prototypes_on_embeddings(
        records,
        train_idx,
        test_idx,
        X,
        meta,
        out,
        cfg,
        experiment_name="shot_b_supervised_prototype_40",
        support_mode="included_in_40_intersect_train",
    )
    proto_all = run_prototypes_on_embeddings(
        records,
        train_idx,
        test_idx,
        X,
        meta,
        out,
        cfg,
        experiment_name="shot_b_supervised_prototype_all_train",
        support_mode="all_train",
    )
    return {
        "status": "ok",
        "note": "Supervised last-stage adapt + prototypes (primary=40-subset support)",
        "prototype_40": proto_40,
        "prototype_all_train": proto_all,
        "metrics": proto_40.get("metrics") or {},
    }


def run_zenodo_prototype_baseline(
    records: list[LabelledImage],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    embeddings: np.ndarray,
    image_meta: list[dict],
    output_dir: Path,
    cfg: dict,
) -> dict:
    """Same protocol as Exp4 on frozen Zenodo embeddings (fair baseline)."""
    return run_prototypes_on_embeddings(
        records,
        train_idx,
        test_idx,
        embeddings,
        image_meta,
        output_dir,
        cfg,
        experiment_name="baseline_zenodo_prototype",
        support_mode="included_in_40_intersect_train",
    )


def write_closing_comparison(aggregates: dict[str, dict], output_dir: Path) -> Path:
    flat = {}
    for name, agg in aggregates.items():
        if "metrics" in agg and isinstance(agg["metrics"], dict) and "macro_f1" in agg.get("metrics", {}):
            flat[name] = agg
        elif "mlp" in agg:
            flat[f"{name}_mlp"] = agg["mlp"]
            if "prototype" in agg:
                flat[f"{name}_prototype"] = agg["prototype"]
        elif "prototype_40" in agg:
            flat[f"{name}_prototype_40"] = agg["prototype_40"]
            if "prototype_all_train" in agg:
                flat[f"{name}_prototype_all_train"] = agg["prototype_all_train"]
        else:
            flat[name] = agg
    path = write_comparison_table(flat, output_dir)
    # Also write a dedicated name
    dest = Path(output_dir) / "metrics" / "closing_shots_comparison.csv"
    src = Path(output_dir) / "metrics" / "four_way_comparison.csv"
    if src.is_file():
        dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return dest if dest.is_file() else path
