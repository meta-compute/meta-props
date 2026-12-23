# JOM Four-Way Transfer-Benchmark Analysis

## Scope

This document summarizes the analysis encoded in `experiments/fracture_cluster/jom_four_way_transfer_benchmark.ipynb` and cross-checks the notebook's saved outputs. It covers the chronology visible in the repository history, the 198-image morphology benchmark, SSL and adaptation experiments, closing-shot comparisons, and the scale appendix.

The notebook is primarily a preliminary transfer-learning and few-shot morphology study. It should not be read as a definitive generalization study: the main held-out test set contains only 20 parent images.

## Chronology and evolution

The repository history indicates that this notebook developed through several stages:

1. **Initial four-way benchmark (2026-12-17).** The notebook established the core JOM morphology transfer-benchmark structure.
2. **Improvement pass (2026-12-18).** The experiment content was refined and expanded.
3. **Kaggle revisions and path fixes (2026-12-19).** Notebook versions and paths were adjusted for Kaggle execution.
4. **Improved SimSiam (2026-12-19).** The notebook acquired a more controlled morphology-adaptation variant.
5. **VICReg and supervised closing shots (2026-12-19).** VICReg SSL and supervised-adaptation/prototype experiments were added to address the weak or inconsistent self-supervised results.
6. **Scale appendix additions (2026-12-22).** Scale-aware/scale robustness material was appended, along with related benchmark-planning code. The separate zero-shot dimple-density pipeline is maintained in `jom_zero_shot_dimple_density.ipynb`; it should not be conflated with the morphology four-way benchmark.

The notebook has also changed on the working tree since the committed history. Reported values below come from both notebook outputs embedded in the current notebook and the corresponding output directories.

## Dataset and protocol

- **198 labelled parent images**, with approximately 24 patches per parent image at 224 px.
- Four morphology labels: `dimple`, `faceted`, `intergranular`, and `tear`.
- The notebook reports 4,752 patch rows for 198 parents.
- Fixed image-level split: 158 train / 20 validation / 20 test (approximately 80/10/10).
- The fixed split is by original parent image ID; patch rows do not cross sets.
- In SSL experiments, validation and test parents are excluded from adaptation. Barlow and SimSiam training in the original run used 3,413 patches.
- The 40-reference support pool had 40 images in total; 34 remained in the training support pool after restricting to training parents.
- The test set is reported with 10 dimple positives, 5 faceted positives, 1 intergranular positive, and 10 tear positives.
- Conditions, temperature/annealing information, scale, and cluster assignments are not model inputs.
- Banner cropping and 224 px patching are applied to all parent images.
- TinyViT `tiny_vit_21m_224.in1k`, frozen Zenodo features of dimension 576, is used as the reference representation.

## Core 198-image four-way benchmark

| Experiment | Macro-F1 | Main observation |
|---|---:|---|
| 1. Zenodo frozen + MLP | 0.5417 | Strong reference baseline, but intergranular F1 is 0.0. |
| 2. Barlow Twins + MLP | 0.5355 | Slightly below frozen Zenodo MLP. |
| 3. CORAL + MLP | Blocked | No valid Zenodo source SEM embedding cache/source SEM images were configured. |
| 4. Reference-style prototypes | 0.6199 | Highest macro-F1 in this benchmark and the frozen/target prototype comparison. |
| 5. SimSiam + MLP | 0.5548 | Above frozen MLP and Barlow in this run, but below prototypes. |

Saved per-label results for the main benchmark are:

| Experiment | Dimple | Faceted | Intergranular | Tear |
|---|---:|---:|---:|---:|
| Zenodo MLP | 0.7000 | 0.6667 | 0.0000 | 0.8000 |
| Barlow + MLP | 0.7000 | 0.6000 | 0.0000 | 0.8421 |
| CORAL | Not run | Not run | Not run | Not run |
| Prototypes | 0.7619 | 0.4615 | 0.0000 / unavailable | 0.6364 |
| SimSiam + MLP | 0.7619 | 0.6154 | 0.0000 | 0.8421 |

The prototype and intergranular entries require care. The test set contains only one intergranular positive, and some saved prototype reports leave F1 unavailable rather than assigning a numeric 0.0. This is a small-count and/or metric-availability issue, not evidence that intergranular morphology is genuinely separable or not separable.

### Observations

- **Reference-style prototypes were competitive.** With support restricted to `included_in_40 ∩ train`, the prototype method reached 0.6199 macro-F1, the best result in Experiment 7.
- **Basic SSL did not clearly beat the frozen representation.** Barlow was slightly worse than frozen Zenodo MLP (0.5355 versus 0.5417), and baseline SimSiam was modestly better (0.5548).
- **Intergranular recognition is the major weak point.** Every reported numeric method except potentially unavailable prototype output recorded 0.0 for this label in the 20-image test set.
- **Tear recognition was comparatively strong**, and dimple recognition was generally stable.
- **CORAL was appropriately blocked rather than fabricated.** The notebook refuses to substitute target statistics or source statistics from incompatible embeddings.
- **A 20-image test set can easily dominate conclusions.** Label prevalence and a few examples may explain apparent differences; repeated folds or bootstrap/resampling are needed before strong claims.

## Improved SimSiam

The next stage introduced balanced image-level patch sampling, mild SEM augmentations, final-stage-only adaptation, and separate standard and feature-preservation losses. A frozen copy of the original Zenodo encoder supplied the preservation target.

Saved improved-benchmark macro-F1:

| Approach | Macro-F1 |
|---|---:|
| Zenodo MLP | 0.5417 |
| Zenodo prototypes | 0.6199 |
| Standard improved SimSiam MLP | 0.4579 |
| Standard improved SimSiam prototypes | 0.5566 |
| Preservation/regularized SimSiam MLP | 0.4579 |
| Preservation/regularized SimSiam prototypes | 0.5566 |

### Observations

- Neither standard nor preservation/regularized improved SimSiam surpassed the frozen Zenodo prototype baseline.
- Both improved SimSiam variants were substantially below Zenodo MLP with the MLP downstream head in this saved run.
- Preservation did not improve the saved downstream macro-F1 relative to standard improved SimSiam; both MLP variants were 0.4579 and both prototype variants were 0.5566.
- This does not imply that SimSiam or preservation is universally ineffective. The evidence is based on one fixed 20-image test set and one notebook run/configuration.
- SSL training loss and representation diagnostics should be treated as process evidence, not proof of downstream superiority.

## Closing shots

The closing-shot stage was designed to test whether VICReg SSL or supervised last-stage adaptation could improve the few-shot prototype comparison.

| Closing experiment | Macro-F1 | Saved detail |
|---|---:|---|
| Zenodo prototype baseline | 0.6199 | 34-image `included_in_40 ∩ train` support pool |
| VICReg + prototypes | 0.6182 | Prototype downstream result |
| VICReg + MLP | 0.4855 | Notebook embedded output |
| Supervised adapt + 40-subset prototypes | 0.6182 | Primary closing-shot prototype result |
| Supervised adapt + all-train prototypes | 0.4303 | Notebook embedded output |

The notebook's VICReg run used SEM-safe augmentations, gradient accumulation, an effective batch around 128, and light Zenodo feature preservation. Supervised adaptation used weighted multi-label last-stage fine-tuning and prototype construction.

### Observations

- The VICReg and supervised-adapted prototype results were close to the Zenodo prototype baseline: 0.6182 versus 0.6199.
- No closing-shot method materially improved the Zenodo prototype baseline on this test set.
- VICReg MLP was much weaker than VICReg prototypes, consistent with the notebook's overall finding that prototypes are sensitive/stronger for this few-shot setting.
- Expanding supervised-adaptation prototype support to all training images was substantially weaker in the saved run (0.4303) than the 40-subset support result (0.6182). This may indicate support selection and/or adaptation instability rather than a general rule that larger support pools are harmful.
- The supervised-adaptation comparison should be interpreted cautiously: the all-train support mode and the primary 40-subset mode are not necessarily matched in construction or in the post-adaptation representation used.

## Scale-robust appendix

The appended scale section extends the notebook in a separate direction:

- Frozen-benchmark planning across scale groups.
- Parent-level, rather than patch-level, splitting.
- Hold-out scale or leave-one-scale-out-oriented evaluation.
- Optional fold-specific VICReg adaptation.
- Explicit warnings that digital resizing/augmentation is not physical observation-scale variation.
- Scale and condition are confounded in the dataset and are not used as model inputs.

The notebook reports 198 parent images distributed across:

| Scale (µm) | Parents |
|---:|---:|
| 10 | 32 |
| 20 | 34 |
| 30 | 6 |
| 40 | 28 |
| 50 | 36 |
| 100 | 28 |
| 200 | 17 |
| 400 | 12 |
| 500 | 5 |

The 30 µm and 500 µm groups are especially sparse. Condition and scale are visibly confounded, so condition cannot be safely used to diagnose scale effects.

### Scale appendix status

- The notebook contains a report template and setup/distribution code, but no saved scale-benchmark summary was found under `outputs/experiment_10_scale_benchmark/`.
- The appendix should therefore be considered **planned or partially implemented**, not a completed scale benchmark with verified results.
- The markdown around one optional VICReg cell says adaptation is gated off; the saved code cell sets `RUN_VICREG_ADAPTATION = True` and then executes adaptation under that condition. This is inconsistent and should be reconciled before relying on or rerunning that section.
- Optional adaptation should be explicitly enabled only after the frozen scale benchmark establishes that adaptation is warranted. It should use training-fold parents only and positive pairs must remain within one collected patch, as stated in the notebook.

## Limitations and reliability concerns

- **Very small test set:** 20 parent images are not sufficient for a robust claim.
- **One fixed split:** no repeated random splits or folds are reported for the main morphology benchmark.
- **Severe class imbalance:** particularly for intergranular (1 positive in the 20-image test set).
- **Metric availability:** blank/unavailable F1 values can make macro-F1 comparisons partly dependent on implementation handling.
- **Potential uncertainty in confidence intervals:** no repeated-fold or bootstrap uncertainty is reported.
- **Patch aggregation:** image-level mean patch aggregation is used, but patch weighting and patch-level uncertainty are not a central uncertainty analysis.
- **Leakage controls:** fixed parent-image splitting and SSL exclusions are correctly emphasized, but repeated split robustness remains absent.
- **CORAL:** blocked correctly rather than run with fabricated or mismatched source embeddings.
- **Scale:** appendix is incomplete and no verified scale benchmark metrics were found.
- **Notebook/output drift:** Kaggle absolute paths, configuration, and saved output paths should be normalized for local reproduction.

## Recommended conclusions

1. **The prototype method is the strongest observed morphology approach in this notebook**, with 0.6199 macro-F1, narrowly ahead of the closing-shot adapted representations and clearly above the weak SSL MLP runs.
2. **The 0.6199 result is preliminary.** It is based on one 20-image test set and should be reported with uncertainty and repeated splits.
3. **No current SSL/adaptation result convincingly improves the frozen Zenodo prototype baseline.** VICReg and supervised adaptation approximately match it (0.6182), while improved and baseline SimSiam MLP variants are weaker.
4. **Intergranular morphology is not reliably estimated** because of low positive prevalence and very low F1/availability.
5. **CORAL should remain blocked** until source SEM images or compatible source embeddings are available.
6. **Scale robustness should be treated as future work** until a saved, reproducible scale benchmark and uncertainty analysis exist.

## Next analysis priorities

1. Rebuild the 198-image benchmark with repeated parent-level splits (for example, 5 seeds or folds) and report mean, standard deviation, and 95% confidence intervals.
2. Stratify/construct splits across morphology and scale where possible, while avoiding unsupported extrapolation from sparse groups.
3. Add exact handling and reporting for labels with no positives or no predicted positives.
4. Add paired statistical comparisons, especially Zenodo prototypes versus VICReg/supervised/SSL variants.
5. Complete the scale benchmark and reconcile whether sparse 30 and 500 µm groups are excluded, pooled, or analyzed separately.
6. Fix the scale appendix enablement gate and verify whether optional VICReg adaptation actually ran.
7. Preserve a machine-readable experiment configuration and environment manifest with each rerun.

## Primary source locations

- Notebook: `experiments/fracture_cluster/jom_four_way_transfer_benchmark.ipynb`
- Experiment 7 outputs: `experiments/fracture_cluster/outputs/experiment_7_four_way_benchmark/`
- Improved SimSiam outputs: `experiments/fracture_cluster/outputs/experiment_8_simsiam_improved/`
- Closing-shot outputs: `experiments/fracture_cluster/outputs/experiment_9_closing_shots/`
