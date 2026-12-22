"""Paths and constants for the fracture-representation experiments."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = ROOT / "images"
METADATA_CSV = ROOT / "metadata.csv"
CHECKPOINT = ROOT / "models" / "tinyvit_21m_finetune_best.pth"
OUTPUTS = ROOT / "outputs"
EXPERIMENT_1 = OUTPUTS / "experiment_1"
EXPERIMENT_2 = OUTPUTS / "experiment_2"
EXPERIMENT_3_1 = OUTPUTS / "experiment_3_1"
EXPERIMENT_3_2_SIMSIAM = OUTPUTS / "experiment_3_2_simsiam"
EXPERIMENT_4_MORPHOLOGY = OUTPUTS / "experiment_4_morphology"
EXPERIMENT_5_MIL_MORPHOLOGY = OUTPUTS / "experiment_5_mil_morphology"
EXPERIMENT_6_FEWSHOT_LINEAR_PROBE = OUTPUTS / "experiment_6_fewshot_linear_probe"
EXPERIMENT_7_FOUR_WAY_BENCHMARK = OUTPUTS / "experiment_7_four_way_benchmark"
EXPERIMENT_9_CLOSING_SHOTS = OUTPUTS / "experiment_9_closing_shots"
EXPERIMENT_10_ZERO_SHOT_DIMPLE = OUTPUTS / "experiment_10_zero_shot_dimple_density"
NANOWIRE_STYLE_JOM_MORPHOLOGY = ROOT / "nanowire_style_jom_morphology"
MORPHOLOGY_LABELS_CSV = EXPERIMENT_4_MORPHOLOGY / "morphology_labels.csv"
PRELIMINARY_DOMINANT_ANNOTATIONS_CSV = (
    ROOT / "JOM_all_198_preliminary_morphology_annotations.csv"
)
SIMSIAM_ADAPTED_ENCODER = (
    EXPERIMENT_3_2_SIMSIAM / "checkpoints" / "adapted_tinyvit_encoder.pth"
)

SEED = 42
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BATCH_SIZE = 8
NEAREST_K = 5
HIERARCHICAL_KS = (3, 4, 5)
HDBSCAN_MIN_CLUSTER_SIZE = 5

METADATA_COLUMNS = (
    "filename",
    "path",
    "condition",
    "mag_folder",
    "scale_folder",
    "scale_um",
    "grid_rows",
    "grid_cols",
    "num_crops",
    "status",
)

DISCLAIMER = (
    "Cluster ids are unsupervised groupings of TinyViT embeddings. "
    "They are not fracture-class labels, and this run does not estimate classification accuracy."
)


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
