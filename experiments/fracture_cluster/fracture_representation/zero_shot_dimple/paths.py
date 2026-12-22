"""Paths and defaults for zero-shot dimple density experiment."""

from __future__ import annotations

from pathlib import Path

from fracture_representation.config import OUTPUTS, ROOT, SEED
from fracture_representation.mil_morphology import pick_device

EXPERIMENT_10_ZERO_SHOT_DIMPLE = OUTPUTS / "experiment_10_zero_shot_dimple_density"


def resolve_experiment_dir(explicit: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    candidates.append(Path("/kaggle/working/meta-props/experiments/fracture_cluster"))
    cwd = Path.cwd().resolve()
    for base in [cwd, *cwd.parents]:
        candidates.append(base / "experiments" / "fracture_cluster")
        candidates.append(base)
    candidates.append(ROOT)
    seen: set[Path] = set()
    for path in candidates:
        try:
            path = path.resolve()
        except OSError:
            continue
        if path in seen:
            continue
        seen.add(path)
        if (path / "fracture_representation").is_dir() and (path / "images").is_dir():
            return path
    raise FileNotFoundError("Could not locate experiments/fracture_cluster")


def ensure_output_tree(output_dir: Path) -> dict[str, Path]:
    output_dir = Path(output_dir)
    sub = {
        "root": output_dir,
        "overlays": output_dir / "overlays",
        "masks": output_dir / "masks",
        "individuals": output_dir / "individuals",
        "contact_sheets": output_dir / "contact_sheets",
        "reports": output_dir / "reports",
        "checkpoints": output_dir / "checkpoints",  # downloaded SAM weights only (read-only use)
        "logs": output_dir / "logs",
    }
    for p in sub.values():
        p.mkdir(parents=True, exist_ok=True)
    return sub


def apply_device_speed_profile(cfg: dict) -> dict:
    """Tune AMG for CPU (fewer points, no crop layers, capped inference side).

    GPU keeps denser defaults. Call after setting cfg['device'].
    """
    device = str(cfg.get("device") or pick_device())
    cfg["device"] = device
    if device.startswith("cuda"):
        cfg["sam_backend"] = str(cfg.get("sam_backend_gpu", "segment_anything"))
        cfg["sam_model_type"] = str(cfg.get("sam_model_type_gpu", "vit_b"))
        cfg["sam_points_per_side"] = int(cfg.get("sam_points_per_side_gpu", 32))
        cfg["sam_crop_n_layers"] = int(cfg.get("sam_crop_n_layers_gpu", 1))
        cfg["sam_points_per_batch"] = int(cfg.get("sam_points_per_batch_gpu", 64))
        cfg["sam_long_side_cap"] = cfg.get("sam_long_side_cap_gpu")  # None = full-res
        cfg["tile_max_side"] = int(cfg.get("tile_max_side_gpu", 2048))
        cfg["speed_profile"] = "gpu_default"
        return cfg

    # CPU-fast profile — MobileSAM (~40 MB) by default; vit_b is ~375 MB fallback
    cfg["sam_backend"] = str(cfg.get("sam_backend_cpu", "mobile_sam"))
    cfg["sam_model_type"] = str(cfg.get("sam_model_type_cpu", "vit_t"))
    cfg["sam_points_per_side"] = int(cfg.get("sam_points_per_side_cpu", 16))
    cfg["sam_crop_n_layers"] = int(cfg.get("sam_crop_n_layers_cpu", 0))
    cfg["sam_points_per_batch"] = int(cfg.get("sam_points_per_batch_cpu", 32))
    # Run AMG at capped long side, then map masks back to full crop resolution
    cfg["sam_long_side_cap"] = int(cfg.get("sam_long_side_cap_cpu", 1024))
    cfg["tile_max_side"] = int(cfg.get("tile_max_side_cpu", 4096))  # avoid multi-tile on CPU
    cfg["torch_num_threads"] = int(cfg.get("torch_num_threads") or 0)  # 0 → auto
    cfg["speed_profile"] = "cpu_fast"
    return cfg


def default_config(experiment_dir: Path | None = None) -> dict:
    experiment_dir = resolve_experiment_dir(experiment_dir)
    out = experiment_dir / "outputs" / "experiment_10_zero_shot_dimple_density"
    cfg = {
        "experiment_dir": str(experiment_dir),
        "output_dir": str(out),
        "images_dir": str(experiment_dir / "images"),
        "metadata_csv": str(experiment_dir / "metadata.csv"),
        "label_csv": str(
            experiment_dir / "JOM_all_198_preliminary_morphology_annotations.csv"
        ),
        "seed": SEED,
        "n_representative": 12,
        "banner_mode": "fixed_bottom_px",
        "banner_bottom_px": 96,
        "device": pick_device(),
        # SAM / MobileSAM
        "sam_backend": "segment_anything",  # or mobile_sam (CPU default)
        "sam_model_type": "vit_b",
        "sam_checkpoint_url": (
            "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
        ),
        "sam_checkpoint_name": "sam_vit_b_01ec64.pth",
        "sam_points_per_side": 32,
        "sam_points_per_batch": 64,
        "sam_pred_iou_thresh": 0.86,
        "sam_stability_score_thresh": 0.92,
        "sam_min_mask_region_area": 25,
        "sam_crop_n_layers": 1,
        "sam_long_side_cap": None,
        # CPU overrides (used by apply_device_speed_profile)
        "sam_backend_cpu": "mobile_sam",
        "sam_model_type_cpu": "vit_t",
        "sam_points_per_side_cpu": 16,
        "sam_crop_n_layers_cpu": 0,
        "sam_points_per_batch_cpu": 32,
        "sam_long_side_cap_cpu": 1024,
        "tile_max_side_cpu": 4096,
        "torch_num_threads": 0,
        # tiling (only if longer side exceeds this)
        "tile_max_side": 2048,
        "tile_size": 1024,
        "tile_overlap": 128,
        # conservative post-filter (geometric only — not semantic dimple labels)
        "filter_min_area_px": 30,
        "filter_max_area_frac": 0.25,
        "filter_border_touch_px": 2,
        "filter_border_max_frac": 0.35,
        # optional backends
        "try_microsam": False,
        "try_matsam": False,
    }
    return apply_device_speed_profile(cfg)
