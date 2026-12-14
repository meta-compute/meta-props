# Experiment 4: morphology labelling and classification

No morphology ground truth is generated here. Do not run training yet.

## Manual labelling

Open `morphology_labels.csv` and edit only the morphology columns:

- `dimple_like`
- `faceted`
- `layered`
- `granular`
- `smooth`
- `rough`
- `uniform`
- `heterogeneous`

Use `1` for clearly present, `0` for clearly absent, and `-1` for unclear.
Leave a field empty when not yet decided. Fill `comments` if needed.

Use `contact_sheets/` to match filenames to images. One row equals one original JOM image.
The CSV and `label_images/` contain selected images excluding cluster ID 2.
Cluster 2 is not used for morphology labelling or further classification.
These are copies only; never move or modify files in `images/`.
Do not copy K=4 cluster IDs or condition/magnification metadata into labels.

## Commands

Prepare or refresh labels without deleting existing manual entries:

```powershell
python prepare_labels.py
```

Validate manual labels:

```powershell
python validate_labels.py
```

After enough positive and negative examples exist:

```powershell
python train_classifier.py
python evaluate_classifier.py
python predict_all.py
```

Training refuses to run while labels are missing or a label lacks positive and negative examples.
