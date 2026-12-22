"""Zero-shot dimple candidate segmentation (SAM / optional micro-SAM). No training."""

from fracture_representation.zero_shot_dimple.paths import (
    apply_device_speed_profile,
    default_config,
    ensure_output_tree,
    resolve_experiment_dir,
)

__all__ = [
    "apply_device_speed_profile",
    "default_config",
    "ensure_output_tree",
    "resolve_experiment_dir",
]
