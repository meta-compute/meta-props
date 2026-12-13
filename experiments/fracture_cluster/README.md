# Fracture representation experiments

Run all commands from this directory.

## Experiment 3.1: medoid image selection

This experiment reuses the existing Experiment 1 embeddings and Experiment 2
hierarchical K=4 assignments. It does not rerun clustering or use condition or
magnification for selection.

```powershell
python -m fracture_representation.morphology
```

Outputs are written to `outputs/experiment_3_1/`:

- `selected_images.csv`
- `cluster_00/` through `cluster_03/`
- Medoid, closest, diverse, and all-selected contact sheets
- Copied selected originals in each cluster's `selected/` folder
- `summary.json`

Cluster IDs are similarity groups, not morphology or fracture labels.

## Experiment 3.2: CPU SimSiam adaptation

This experiment uses all unique original JOM images listed in `metadata.csv`,
the exact existing TinyViT checkpoint, and the existing RGB/224/ImageNet
preprocessing. It does not use labels or cluster IDs.

```powershell
python -m fracture_representation.simsiam
```

Outputs are written to `outputs/experiment_3_2_simsiam/`:

- `checkpoints/adapted_tinyvit_encoder.pth`
- `checkpoints/simsiam_full.pth`
- `training_history.csv`
- `loss_curve.png`
- `config.json`
- `summary.json`
