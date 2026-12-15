# Experiment 5 — MIL multi-label morphology

Attention-based Multiple Instance Learning for four parent-level morphology labels:

- dimple
- faceted
- inter_granular (CSV column `inter-granular`)
- tear

## Rules

- Labels belong to the original parent image only.
- Patches are bag members, not independent labelled samples.
- Outputs use independent sigmoid probabilities (not softmax over labels).
- Softmax is used only across patches inside one bag for attention.
- Train/validation splits are by parent image.
- This experiment does not predict brittle / ductile / mixed.
- Ground-truth `morphology_labels.csv` is never overwritten.
- Attention maps are not morphology ground truth.

## Outputs

See checkpoints/, cross_validation/, attention_maps/, predictions/, and config.json.
