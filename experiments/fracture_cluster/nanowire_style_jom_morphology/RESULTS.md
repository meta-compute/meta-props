# Nanowire-style JOM morphology learning

## Question

Does SimSiam adaptation on JOM images make TinyViT better at recognising fracture morphology when only a small number of labelled images are available?

## Important: transductive adaptation

The SimSiam encoder was adapted on all 198 unlabelled JOM images. Held-out classifier test images were already seen during self-supervised adaptation. This is TRANSDUCTIVE domain adaptation, not a fully inductive test. A strict inductive redo would re-run SimSiam without test images.

## Data

- Annotation CSV: `/kaggle/working/meta-props/experiments/fracture_cluster/JOM_all_198_preliminary_morphology_annotations.csv`
- Images matched: **198** / 198
- Labels: multi-label 0/1 for dimple, faceted, intergranular, tear
- Label counts: `{"dimple": {"positive": 79, "negative": 119}, "faceted": {"positive": 72, "negative": 126}, "intergranular": {"positive": 34, "negative": 164}, "tear": {"positive": 93, "negative": 105}}`

## Split

- Method: `random_shuffle_70_10_20_fallback`
- Train: 138 | Val: 20 | Test: 40 (70:10:20)
- Train counts: `{"dimple": {"positive": 51, "negative": 87}, "faceted": {"positive": 52, "negative": 86}, "intergranular": {"positive": 27, "negative": 111}, "tear": {"positive": 64, "negative": 74}}`
- Val counts: `{"dimple": {"positive": 7, "negative": 13}, "faceted": {"positive": 7, "negative": 13}, "intergranular": {"positive": 4, "negative": 16}, "tear": {"positive": 9, "negative": 11}}`
- Test counts: `{"dimple": {"positive": 21, "negative": 19}, "faceted": {"positive": 13, "negative": 27}, "intergranular": {"positive": 3, "negative": 37}, "tear": {"positive": 20, "negative": 20}}`

## Encoders / features

- **original_zenodo**: dim=576, n=198, file=`/kaggle/working/meta-props/experiments/fracture_cluster/nanowire_style_jom_morphology/features/original_zenodo/features.npy`
- **simsiam_adapted**: dim=576, n=198, file=`/kaggle/working/meta-props/experiments/fracture_cluster/nanowire_style_jom_morphology/features/simsiam_adapted/features.npy`

## Label-efficiency run

- Per-seed metrics: `/kaggle/working/meta-props/experiments/fracture_cluster/nanowire_style_jom_morphology/per_seed_metrics.csv`
- Aggregated: `/kaggle/working/meta-props/experiments/fracture_cluster/nanowire_style_jom_morphology/aggregated_metrics.csv`
- Sampling manifest: `/kaggle/working/meta-props/experiments/fracture_cluster/nanowire_style_jom_morphology/label_budget_sampling_manifest.csv`
- Skipped rows: 20

## Final exploratory classifier (all 198, SimSiam)

- Model: `/kaggle/working/meta-props/experiments/fracture_cluster/nanowire_style_jom_morphology/final_classifier/final_multilabel_logistic.joblib`
- Config: `/kaggle/working/meta-props/experiments/fracture_cluster/nanowire_style_jom_morphology/final_classifier/final_classifier_config.json`

**Do not report final-model training performance as test performance.**

## How to read results

Compare `original_zenodo` vs `simsiam_adapted` rows in `aggregated_metrics.csv` and the learning-curve plots. All outcomes are valid; adaptation is not assumed to win.
