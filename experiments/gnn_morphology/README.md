# GNN Morphology Experiment (TinyViT-21M + GraphSAGE)

Scientific, auditable pipeline for SEM fracture morphology learning across:

- `as_rolled`
- `600C_annealed`
- `1200C_annealed`

## Mandatory input

Only `images/` is required at the repository root.

Optional:

- `stress_strain/` directory
- fractography notes PDF (already present in this repo)

## TinyViT checkpoint

Frozen backbone weights are loaded **read-only** from:

`C:/Vishnu/phD/repos/sem-fracture-deep-learning/results/tinyvit_21m/checkpoints/tinyvit_21m_best.pth`

(Existing checkpoints are never overwritten.)

## What this experiment learns

1. **Morphology** from SEM images using a **frozen headless TinyViT-21M** (classification head bypassed; spatial patch features kept).
2. **Spatial relationships** via 4×4 region graphs + **GraphSAGE**.
3. **Baseline comparison**: TinyViT global embedding + MLP vs TinyViT patches + GraphSAGE.
4. **Property linking (next layer)**: graph embeddings are saved for structure–property analysis. Condition-level notes from the PDF are catalogued; we do **not** invent per-image stress–strain labels.

Runs on **CPU or CUDA** (`device: auto` in config).

## Stage 1 — Audit (steps 1–6)

```bash
cd experiments/gnn_morphology
python run_audit.py
```

## Stage 2 — Morphology learning (steps 7–11)

Script:

```bash
cd experiments/gnn_morphology
python run_train.py
```

Or the modular notebook (same modules, step-by-step):

```bash
cd experiments/gnn_morphology
jupyter notebook gnn_morphology_pipeline.ipynb
```

Property heads (condition + fracture type + masked strain; **no UTS**):

```bash
cd experiments/gnn_morphology
python run_property_train.py
```

Outputs:

- `data/embeddings/` — cached TinyViT node + global features
- `data/graphs/` — one graph per image
- `data/splits/` — train/val/test
- `outputs/training/mlp/` — MLP baseline
- `outputs/training/graphsage/` — GraphSAGE + graph embeddings for property linking
- `outputs/experiment_comparison.txt`

## Assumptions

All assumptions are recorded in `configs/experiment_config.yaml`.
