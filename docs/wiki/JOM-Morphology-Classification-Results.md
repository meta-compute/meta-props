# JOM multi-label morphology transfer — experiment results

Summary of TinyViT (Zenodo) → JOM SEM morphology classification in `experiments/fracture_cluster/`.

**Task:** multi-label visibility of dimple / faceted / intergranular / tear  
**Labels:** 198 preliminary annotations; primary prototypes use `included_in_40 ∩ train` (~34 support)  
**Main split:** fixed image-level **8:1:1** (test **n = 20**)  
**Also:** scale-aware LOSO / random splits; multi-resolution VICReg suite  
**Primary metric:** macro-F1 on held-out test (intergranular often unavailable under 40-support prototypes)

**Notebook**

- `jom_four_way_transfer_benchmark.ipynb` — Exp 7–9, scale benchmark (LOSO + fold VICReg), Fixed-20 VICReg, additive multi-res VICReg suite

**Metric sources**

- `outputs/experiment_7_four_way_benchmark/metrics/four_way_comparison.csv`
- `outputs/experiment_8_simsiam_improved/metrics/improved_four_way_comparison.csv`
- `outputs/experiment_9_closing_shots/metrics/closing_shots_comparison.csv`
- `outputs/experiment_10_scale_benchmark/metrics/scale_benchmark_frozen_summary.csv`
- `outputs/experiment_10_scale_benchmark/metrics/scale_benchmark_vicreg_summary.csv`
- `outputs/experiment_10_scale_benchmark/metrics/multi_res_vicreg_fixed20_suite.json`

---

## Bottom line (scarce data)

With ~198 multi-label parents and a 20-image test set, **few-shot prototypes on SSL-adapted (or strong frozen) features beat learned MLP / supervised fine-tune heads**.

| Verdict | Detail |
|---------|--------|
| **Best approach when labels are scarce** | **Prototype head (`included_in_40 ∩ train`) + SSL-compatible backbone** — Zenodo TinyViT, optionally **VICReg**-adapted |
| **Best measured Fixed-20 score** | **VICReg + prototypes (40)** → macro-F1 **0.639** |
| **Strong simple default** | Frozen Zenodo + prototypes (40) → **0.620** (almost as good; no SSL cost) |
| **Avoid** | MLP-only SSL heads, SimSiam/Barlow continuation, prototype **all-train** support, deeper FT for gains |

**Conclusion:** Under data scarcity, invest in a **good pretrained/SSL representation** and a **curated prototype classifier**, not in training a large supervised head or aggressive fine-tuning. SSL (VICReg) is the adaptation that preserves Zenodo features and can give a thin prototype boost; the decisive ingredient is still the **prototype + curated support**, not MLP/FT.

---

## Best Fixed-20 results

| Rank | Method | Macro-F1 | Notes |
|------|--------|----------|--------|
| **1** | **VICReg-adapted Zenodo + prototypes (40)** | **0.639** | Exp 9 Shot A / Fixed-20 VICReg; thin win vs frozen |
| 2 | Multi-res VICReg + prototypes (40) | 0.628 | Additive suite; no clear gain over plain VICReg/Zenodo proto |
| 3 | Frozen Zenodo + prototypes (40) | 0.620 | Exp 7/8/9 baseline — recommended practical default |
| 4 | Supervised last-stage FT + prototypes (40) | 0.618 | Exp 9 Shot B / multi-res FT — flat or slightly worse |
| — | Any **all-train** prototypes | 0.430 | Noisy support — ablation only |
| — | MLP heads (Zenodo / VICReg / multi-res / FT) | ~0.49–0.55 | Consistently below proto-40 |

---

## Experiment 7 — Four-way benchmark

Protocol: Zenodo TinyViT-21M features; same 8:1:1; test macro-F1.

| Experiment | Method | Macro-F1 | Status |
|------------|--------|----------|--------|
| 1 | Zenodo frozen + MLP | 0.542 | ok |
| 2 | Barlow Twins SSL + MLP | 0.536 | ok — no gain |
| 3 | CORAL + MLP | — | **blocked** (no Zenodo source embeddings) |
| 4 | Zenodo + prototypes (`included_in_40 ∩ train`) | **0.620** | ok — best in Exp 7 |
| 5 | SimSiam SSL + MLP | 0.555 | ok — slight MLP bump, still &lt; prototypes |

**Takeaways:** Prototypes beat MLP on frozen features. Vanilla Barlow/SimSiam + MLP did not beat Zenodo+proto.

---

## Experiment 8 — Improved SimSiam (± preservation)

| Method | Macro-F1 |
|--------|----------|
| Zenodo + Prototype | **0.620** |
| Zenodo + MLP | 0.542 |
| Standard / Regularised SimSiam + Prototype | 0.557 |
| Standard / Regularised SimSiam + MLP | 0.458 |

**Takeaways:** Continued SimSiam **hurt** Zenodo features for morphology. Dead end under this domain shift / small-batch setting.

---

## Experiment 9 — Closing shots

| Shot | Method | Macro-F1 (primary) | Detail |
|------|--------|--------------------|--------|
| Baseline | Zenodo + prototypes (40) | 0.620 | Fair reference |
| **A** | **VICReg SSL → prototypes (40)** | **0.639** | SEM-safe augs, grad accum ~128, light Zenodo preserve |
| A (secondary) | VICReg → MLP | 0.486 | MLP still weak |
| B | Supervised last-stage adapt → proto (40) | 0.618 | No clear gain |
| B (secondary) | Supervised adapt → proto (all-train) | 0.430 | Avoid |

**Per-label (prototype, where available)**

| Label | Zenodo proto | VICReg proto | Supervised proto |
|-------|--------------|--------------|------------------|
| Dimple | 0.76 | **0.82** | **0.82** |
| Faceted | 0.46 | 0.46 | 0.40 |
| Tear | 0.64 | 0.64 | 0.64 |
| Intergranular | n/a (40-support) | n/a | n/a (40) / 0.0 (all-train) |

---

## Experiment 10 — Scale / magnification robustness

Physical `scale_um` (scale-bar label length, not µm/px). Same prototype downstream unless noted.

### Frozen Zenodo (random vs LOSO)

| Protocol | Macro-F1 (summary) |
|----------|--------------------|
| Random parent splits (seeds 42–46), mean±std | **0.614 ± 0.059** |
| LOSO mean (eligible scales) | lower; hard drop at coarse bars |

| Held-out scale | Macro-F1 (frozen) | mAP (frozen) |
|----------------|-------------------|--------------|
| 10 µm | 0.701 | 0.779 |
| 20 µm | 0.702 | 0.798 |
| 40 µm | 0.691 | 0.743 |
| 50 µm | 0.612 | 0.681 |
| 100 µm | 0.372 | 0.381 |
| 200 µm | 0.425 | 0.551 |
| 400 µm | 0.0 | 0.143 |

### Fold-specific VICReg (LOSO / random) — prototypes on fold train

| Fold | Macro-F1 | mAP |
|------|----------|-----|
| Random seed 42 | 0.646 | 0.691 |
| LOSO 10 µm | 0.712 | 0.725 |
| LOSO 20 µm | 0.729 | 0.733 |
| LOSO 40 µm | 0.691 | 0.728 |
| LOSO 50 µm | 0.607 | 0.701 |
| LOSO 100 µm | 0.395 | 0.345 |
| LOSO 200 µm | 0.475 | 0.527 |
| LOSO 400 µm | 0.0 | 0.125 |

**Takeaways:** Cross-scale generalisation is the hard problem. Fold VICReg does not remove the collapse at 100/200/400 µm. Keep per-fold LOSO encoders for the record; do **not** pick one LOSO weight as a global “best” model.

### Fixed-20 VICReg (leakage-controlled) vs multi-res suite

| Head | Plain Fixed-20 VICReg | Multi-res VICReg suite |
|------|----------------------|-------------------------|
| MLP only | ~0.496 | **0.551** |
| Prototype-40 | **~0.639** | 0.628 |
| Prototype all-train | 0.430 | 0.430 |
| FT MLP | — | 0.511 |
| FT Prototype-40 | — | 0.618 |
| FT Prototype all-train | — | 0.430 |

**Takeaways:** Multi-resolution (digital pyramid) VICReg did **not** beat plain VICReg/Zenodo **proto-40**. FT still does not help. Confirms: under scarcity, **stop chasing SSL/FT tricks** once proto-40 ≈ 0.62–0.64.

---

## Cross-experiment Fixed-20 leaderboard (test macro-F1)

| Method | Source | Macro-F1 |
|--------|--------|----------|
| VICReg + prototypes (40) | 9A / Fixed-20 | **0.639** |
| Multi-res VICReg + prototypes (40) | Exp 10 suite | 0.628 |
| Zenodo + prototypes (40) | 7/8/9 | **0.620** |
| Supervised / FT + prototypes (40) | 9B / multi-res FT | 0.618 |
| Multi-res VICReg + MLP | Exp 10 suite | 0.551 |
| Improved SimSiam + prototypes | 8 | 0.557 |
| SimSiam + MLP | 7 | 0.555 |
| Zenodo + MLP | 7 | 0.542 |
| Barlow + MLP | 7 | 0.536 |
| Prototype all-train (any backbone) | 9B / Fixed-20 | 0.430 |

---

## Conclusions

1. **When data is scarce, the best approach is prototype few-shot classification on an SSL-compatible pretrained backbone** (Zenodo TinyViT ± **VICReg**). Curated support (`included_in_40 ∩ train`) matters as much as the encoder.
2. **Best measured score:** VICReg + proto-40 (**0.639**). **Best practical default:** frozen Zenodo + proto-40 (**0.620**) if you want zero SSL cost.
3. **SSL that works here:** VICReg (SEM-safe augs, last-stage only, light preserve). **SSL that fails:** SimSiam / Barlow continuation for this transfer.
4. **Supervised last-stage FT and deeper heads** do not beat prototypes under the fair Fixed-20 protocol.
5. **Prototype all-train** dilutes the means — keep as ablation only (**~0.43**).
6. **Physical scale LOSO** remains unsolved by fold VICReg or digital multi-res pyramids; coarse magnifications stay weak. Treat scale robustness as a separate, harder problem than Fixed-20 morphology transfer.
7. **Classification track (Fixed-20):** closed for engineering use at **proto-40 ≈ 0.62–0.64**. Further SSL/FT sweeps are low value without more labels or true multi-mag pairs.

---

## Next steps (outside this closed track)

1. **Morphology ops default:** ship Zenodo (or VICReg) + proto-40; optional multi-seed confirmation only if claiming VICReg as a hard upgrade.
2. **Dimple feasibility:** visual QA / human-checked overlays from the zero-shot SAM path — not more morphology SSL.
3. **Scale (only if needed):** true cross-scale objectives or more labels; not another Fixed-20 encoder bake-off.
4. **Rare labels:** targeted annotation for intergranular / faceted before new heads.

---

## Quick file map

| Path | Role |
|------|------|
| `experiments/fracture_cluster/jom_four_way_transfer_benchmark.ipynb` | Main notebook (Exp 7–10 + multi-res cells) |
| `experiments/fracture_cluster/fracture_representation/four_way_benchmark/` | Shared code (`vicreg_adapt`, `multi_res_vicreg_*`, prototypes, …) |
| `outputs/experiment_7_four_way_benchmark/` | Exp 7 metrics |
| `outputs/experiment_8_simsiam_improved/` | Improved SimSiam |
| `outputs/experiment_9_closing_shots/` | VICReg + supervised closing shots |
| `outputs/experiment_10_scale_benchmark/` | LOSO / Fixed-20 / multi-res suite |

*Last updated: Exp 7–9 + scale LOSO + Fixed-20 / multi-res VICReg suite (Kaggle + local). Classification Fixed-20 track concluded.*
