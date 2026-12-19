"""Kaggle-safe path resolution and default experiment configuration."""

from __future__ import annotations

from pathlib import Path

from fracture_representation.config import (
    CHECKPOINT,
    EXPERIMENT_7_FOUR_WAY_BENCHMARK,
    EXPERIMENT_9_CLOSING_SHOTS,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGES_DIR,
    METADATA_CSV,
    MORPHOLOGY_LABELS_CSV,
    PRELIMINARY_DOMINANT_ANNOTATIONS_CSV,
    SEED,
)
from fracture_representation.mil_morphology import pick_device


def _is_fracture_cluster(path: Path) -> bool:
    return (path / "fracture_representation").is_dir() and (path / "images").is_dir()


def resolve_experiment_dir(explicit: str | Path | None = None) -> Path:
    """Locate experiments/fracture_cluster. Prefer /kaggle/working/meta-props."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))

    # Kaggle first
    candidates.append(Path("/kaggle/working/meta-props/experiments/fracture_cluster"))

    # Walk cwd upward (covers cwd=/kaggle/working/meta-props)
    cwd = Path.cwd().resolve()
    for base in [cwd, *cwd.parents]:
        candidates.append(base / "experiments" / "fracture_cluster")
        candidates.append(base)  # already inside fracture_cluster

    candidates.append(Path(__file__).resolve().parents[2])

    seen: set[Path] = set()
    for path in candidates:
        try:
            path = path.resolve()
        except OSError:
            continue
        if path in seen:
            continue
        seen.add(path)
        if _is_fracture_cluster(path):
            return path

    raise FileNotFoundError(
        "Could not locate experiments/fracture_cluster "
        "(need fracture_representation/ and images/). "
        "Run from meta-props repo root or experiments/fracture_cluster."
    )


def resolve_output_dir(experiment_dir: Path) -> Path:
    return Path(experiment_dir) / "outputs" / "experiment_7_four_way_benchmark"


def ensure_output_tree(output_dir: Path) -> dict[str, Path]:
    output_dir = Path(output_dir)
    subdirs = {
        "root": output_dir,
        "metadata": output_dir / "metadata",
        "folds": output_dir / "folds",
        "cache": output_dir / "cache",
        "checkpoints": output_dir / "checkpoints",
        "predictions": output_dir / "predictions",
        "metrics": output_dir / "metrics",
        "plots": output_dir / "plots",
    }
    for path in subdirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return subdirs


def default_config(experiment_dir: Path | None = None) -> dict:
    experiment_dir = resolve_experiment_dir(experiment_dir)
    output_dir = resolve_output_dir(experiment_dir)
    zenodo = experiment_dir / "models" / "tinyvit_21m_finetune_best.pth"
    if not zenodo.is_file():
        zenodo = CHECKPOINT
    return {
        "experiment_dir": str(experiment_dir),
        "output_dir": str(output_dir),
        "images_dir": str(experiment_dir / "images"),
        "metadata_csv": str(experiment_dir / "metadata.csv"),
        "label_csv": str(
            experiment_dir / "JOM_all_198_preliminary_morphology_annotations.csv"
        ),
        "zenodo_checkpoint": str(zenodo),
        # Optional CORAL source embeddings (Zenodo-domain). Absent → CORAL skipped.
        "coral_source_embeddings_npy": None,
        "coral_source_meta_csv": None,
        "seed": SEED,
        "train_size": 0.8,
        "val_size": 0.1,
        "test_size": 0.1,
        "n_folds": 1,  # fixed 8:1:1; not 5-fold CV
        "patch_size": IMAGE_SIZE,
        "banner_mode": "fixed_bottom_px",  # or "detect_dark_band" or "none"
        "banner_bottom_px": 96,
        "banner_dark_frac_threshold": 0.35,
        "imagenet_mean": list(IMAGENET_MEAN),
        "imagenet_std": list(IMAGENET_STD),
        "feature_batch_size": 8,
        "feature_device": pick_device(),  # GPU when available (embeddings)
        "ssl_device": pick_device(),  # GPU when available (Barlow / SimSiam)
        "supervised_device": pick_device(),
        "ssl_batch_size_gpu": 16,
        "mlp_hidden": 128,
        "mlp_dropout": 0.3,
        "supervised_epochs": 40,
        "supervised_lr": 1e-3,
        "supervised_weight_decay": 1e-4,
        "supervised_patience": 8,
        "decision_threshold": 0.5,
        "barlow_epochs": 15,
        "barlow_batch_size": 8,
        "barlow_lr": 1e-4,
        "barlow_weight_decay": 1e-4,
        "barlow_lambda": 5e-3,
        "barlow_proj_dim": 256,
        "barlow_patience": 5,
        "simsiam_epochs": 15,
        "simsiam_batch_size": 8,
        "simsiam_lr": 1e-4,
        "simsiam_weight_decay": 1e-4,
        "simsiam_proj_dim": 512,
        "simsiam_patience": 5,
        "coral_epsilon": 1e-3,
        "prototype_budgets": [5, 10, "all"],
        "label_names": ["dimple", "faceted", "intergranular", "tear"],
        "csv_label_columns": [
            "dimple_visible",
            "facets_visible",
            "intergranular_evidence",
            "tearing_ridges_visible",
        ],
        "prototype_support": "included_in_40_intersect_train",
        "fallback_label_csv": str(PRELIMINARY_DOMINANT_ANNOTATIONS_CSV),
        "legacy_43_label_csv": str(MORPHOLOGY_LABELS_CSV),
        "fallback_images_dir": str(IMAGES_DIR),
        "fallback_metadata_csv": str(METADATA_CSV),
        "fallback_output_dir": str(EXPERIMENT_7_FOUR_WAY_BENCHMARK),
    }


def closing_shots_config(experiment_dir: Path | None = None) -> dict:
    """Config for experiment_9 closing shots (does not change Exp7 defaults)."""
    cfg = default_config(experiment_dir)
    experiment_dir = Path(cfg["experiment_dir"])
    cfg["output_dir"] = str(experiment_dir / "outputs" / "experiment_9_closing_shots")
    cfg["fallback_output_dir"] = str(EXPERIMENT_9_CLOSING_SHOTS)
    # Shot A — VICReg
    cfg["vicreg_epochs"] = 20
    cfg["vicreg_micro_batch"] = 16
    cfg["vicreg_target_batch"] = 128
    cfg["vicreg_backbone_lr"] = 1e-5
    cfg["vicreg_head_lr"] = 1e-4
    cfg["vicreg_weight_decay"] = 1e-4
    cfg["vicreg_proj_dim"] = 512
    cfg["vicreg_patience"] = 5
    cfg["vicreg_sim_coeff"] = 25.0
    cfg["vicreg_std_coeff"] = 25.0
    cfg["vicreg_cov_coeff"] = 1.0
    cfg["vicreg_preserve_lambda"] = 0.05
    # Shot B — supervised last-stage adapt
    cfg["supervised_adapt_epochs"] = 15
    cfg["supervised_adapt_patience"] = 5
    cfg["supervised_adapt_batch_size"] = 4
    cfg["supervised_adapt_max_patches"] = 8
    cfg["supervised_adapt_backbone_lr"] = 1e-5
    cfg["supervised_adapt_head_lr"] = 1e-3
    return cfg
