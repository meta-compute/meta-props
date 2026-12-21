# JOM multi-label morphology transfer — experiment results

Summary of TinyViT (Zenodo) → JOM SEM morphology classification work in `experiments/fracture_cluster/`.

**Task:** multi-label visibility of dimple / faceted / intergranular / tear  
**Labels:** 198 preliminary annotations; prototypes use `included_in_40 ∩ train` (~34 support)  
**Split:** fixed image-level **8:1:1** (test **n = 20**)  
**Primary metric:** macro-F1 on test (intergranular often unavailable under 40-support prototypes)

**Notebooks**

- `jom_four_way_transfer_benchmark.ipynb` — Exp 7–9 (+ improved SimSiam block)
- `jom_closing_shots_benchmark.ipynb` — Exp 9 only (optional standalone)

**Metric sources**

- `outputs/experiment_7_four_way_benchmark/metrics/four_way_comparison.csv`
- `outputs/experiment_8_simsiam_improved/metrics/improved_four_way_comparison.csv`
- `outputs/experiment_9_closing_shots/metrics/closing_shots_comparison.csv`

---

## Best result

| Rank | Method | Macro-F1 | Notes |
|------|--------|----------|--------|
| **1** | **VICReg-adapted Zenodo + prototypes (40-support)** | **0.639** | Exp 9 Shot A; +0.019 vs frozen Zenodo+proto |
| 2 | Frozen Zenodo + prototypes (40-support) | 0.620 | Exp 7 Exp4 / Exp 8 / Exp 9 baseline — strong, simple default |
| 3 | Supervised last-stage adapt + prototypes (40) | 0.618 | Exp 9 Shot B — no clear gain |

**Recommended working system:** **frozen Zenodo TinyViT + pos/neg prototypes** (macro-F1 **0.62**), unless you accept a thin SSL bump from **VICReg + prototypes (0.64)** that still needs multi-seed confirmation (n_test = 20).

Do **not** prefer SimSiam/Barlow MLP heads or “all-train” prototype support from these runs.

---

## Experiment 7 — Four-way benchmark

Protocol: Zenodo TinyViT-21M features; same 8:1:1; test macro-F1 + confusion.

| Experiment | Method | Macro-F1 | Status |
|------------|--------|----------|--------|
| 1 | Zenodo frozen + MLP | 0.542 | ok |
| 2 | Barlow Twins SSL + MLP | 0.536 | ok — no gain |
| 3 | CORAL + MLP | — | **blocked** (no Zenodo source embeddings) |
| 4 | Zenodo + prototypes (`included_in_40 ∩ train`) | **0.620** | ok — best in Exp 7 |
| 5 | SimSiam SSL + MLP | 0.555 | ok — slight MLP bump, still &lt; prototypes |

**Takeaways**

- Prototypes beat MLP on frozen Zenodo features.
- Vanilla Barlow / SimSiam adaptation did not beat frozen Zenodo for this target.
- Intergranular remains the weak / often unavailable label under few-shot support.

---

## Experiment 8 — Improved SimSiam (± preservation)

Same test protocol; MLP and prototype heads on Zenodo vs adapted embeddings.

| Method | Macro-F1 |
|--------|----------|
| Zenodo + Prototype | **0.620** |
| Zenodo + MLP | 0.542 |
| Standard SimSiam + Prototype | 0.557 |
| Regularised (preservation) SimSiam + Prototype | 0.557 |
| Standard / Regularised SimSiam + MLP | 0.458 |

**Takeaways**

- Continued SimSiam (even with feature-preservation) **hurt** Zenodo features for morphology.
- Matches literature: SimSiam often fails under domain shift / small batches when continuing from a strong in-domain init.

---

## Experiment 9 — Closing shots

Shared prep through the same 8:1:1 split; outputs under `outputs/experiment_9_closing_shots/`.

| Shot | Method | Macro-F1 (primary) | Detail |
|------|--------|--------------------|--------|
| Baseline | Zenodo + prototypes (40) | 0.620 | Fair reference |
| **A** | **VICReg SSL → prototypes (40)** | **0.639** | SEM-safe augs, grad accum ~128, light Zenodo preserve |
| A (secondary) | VICReg → MLP | 0.486 | MLP still weak |
| B | Supervised last-stage adapt → proto (40) | 0.618 | Dimple↑, faceted↓ |
| B (secondary) | Supervised adapt → proto (all-train) | 0.430 | Noisy support — avoid |

**Per-label (prototype, budget=all)**

| Label | Zenodo proto | VICReg proto | Supervised proto |
|-------|--------------|--------------|------------------|
| Dimple | 0.76 | **0.82** | **0.82** |
| Faceted | 0.46 | 0.46 | 0.40 |
| Tear | 0.64 | 0.64 | 0.64 |
| Intergranular | n/a (40-support) | n/a | n/a (40) / 0.0 (all-train) |

**VICReg vs supervised adapt (same prototype head)**

| | VICReg + proto | Supervised adapt + proto |
|--|----------------|---------------------------|
| Backbone signal | Unlabeled patch views (SSL) | 198 multi-label BCE |
| Optimizes | Representation geometry | Class prediction |
| Outcome here | Small win (+0.02) | Flat vs frozen Zenodo+proto |

---

## Cross-experiment leaderboard (test macro-F1)

| Method | Exp | Macro-F1 |
|--------|-----|----------|
| VICReg + prototypes (40) | 9A | **0.639** |
| Zenodo + prototypes (40) | 7/8/9 | **0.620** |
| Supervised adapt + prototypes (40) | 9B | 0.618 |
| Improved SimSiam + prototypes | 8 | 0.557 |
| SimSiam + MLP | 7.5 | 0.555 |
| Zenodo + MLP | 7.1 | 0.542 |
| Barlow + MLP | 7.2 | 0.536 |
| SimSiam + MLP (improved) | 8 | 0.458 |
| CORAL | 7.3 | blocked |

---

## Conclusions

1. **Best practical baseline:** frozen Zenodo TinyViT + few-shot prototypes on the curated 40-subset support.
2. **Best measured score:** VICReg adaptation + same prototypes (**0.639**) — first SSL recipe that did not destroy Zenodo features; gain is small and fragile on n=20.
3. **SimSiam / Barlow continuation** was a dead end for this JOM transfer setting.
4. **Supervised last-stage fine-tune** did not beat frozen Zenodo+prototypes under the fair protocol.
5. **Intergranular** and **faceted** remain the hard labels; evaluation noise is high with 20 test images.

---

## Next steps (ideas)

Prioritize in order; do **not** reopen vanilla SimSiam/Barlow continuation.

1. **Stabilize the winner**  
   Multi-seed or repeated stratified splits for Zenodo+proto vs VICReg+proto; report mean±std macro-F1 and per-label F1. Only then claim VICReg as an upgrade.

2. **Fix rare labels (especially intergranular)**  
   Targeted annotation / rebalancing; class-aware prototype thresholds; or exclude intergranular from macro until positives exist in support *and* test.

3. **Semi-supervised (not pure SSL)**  
   FixMatch-style consistency using the 198 labels + unlabeled JOM patches — closer to what worked in fracture-surface literature than more SimSiam.

4. **Scale / magnification-aware patches (deferred earlier)**  
   Multi-scale or mag-conditioned tiling once classification is locked; treat as a new experiment line, not a tweak to Exp 9.

5. **CORAL / source alignment**  
   Only if Zenodo-domain source embeddings (same TinyViT + preprocessing) become available; otherwise leave blocked.

6. **Close classification track for engineering use**  
   Ship **Zenodo + prototypes (0.62)** as the default; optionally A/B VICReg+proto after (1). Move effort to interpretation, active labeling, or multi-scale rather than more SSL heads.

---

## Quick file map

| Path | Role |
|------|------|
| `experiments/fracture_cluster/jom_four_way_transfer_benchmark.ipynb` | Main notebook (Exp 7–9) |
| `experiments/fracture_cluster/fracture_representation/four_way_benchmark/` | Shared code |
| `outputs/experiment_7_four_way_benchmark/` | Exp 7 metrics |
| `outputs/experiment_8_simsiam_improved/` | Improved SimSiam |
| `outputs/experiment_9_closing_shots/` | VICReg + supervised closing shots |

*Last updated from pulled results on main (Exp 7–9 comparison CSVs).*
