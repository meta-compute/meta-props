import csv
import tempfile
import unittest
from pathlib import Path

import torch

from fracture_representation.morphology_classifier import (
    MORPHOLOGY_LABELS,
    MorphologyClassifier,
    masked_multilabel_bce,
    read_morphology_labels,
    split_by_parent,
)


class DummyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(576))

    def forward_features(self, images):
        return images

    def forward_head(self, features, pre_logits=False):
        batch = features.shape[0]
        return torch.ones((batch, 576), dtype=features.dtype)


class MorphologyClassifierTests(unittest.TestCase):
    def test_masked_bce_ignores_empty_and_minus_one(self):
        logits = torch.tensor([[2.0, -1.0, 1.0], [0.5, 0.5, -0.5]])
        targets = torch.tensor([[1.0, -1.0, 0.0], [0.0, -1.0, -1.0]])
        mask = torch.tensor([[1.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        loss = masked_multilabel_bce(logits, targets, mask)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss), 0.0)

    def test_split_by_parent_never_splits_one_parent(self):
        rows = [
            {"parent_image": "a.jpg"},
            {"parent_image": "a.jpg"},
            {"parent_image": "b.jpg"},
            {"parent_image": "c.jpg"},
        ]
        train, val = split_by_parent(rows, val_fraction=0.34, seed=42)
        train_parents = {row["parent_image"] for row in train}
        val_parents = {row["parent_image"] for row in val}
        self.assertTrue(train_parents.isdisjoint(val_parents))
        self.assertEqual(len(train) + len(val), 4)

    def test_classifier_dummy_forward_has_one_logit_per_label(self):
        model = MorphologyClassifier(DummyEncoder(), feature_dim=576)
        logits = model(torch.zeros((2, 3, 224, 224)))
        self.assertEqual(tuple(logits.shape), (2, len(MORPHOLOGY_LABELS)))

    def test_read_labels_counts_valid_labels_and_reports_empty_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "morphology_labels.csv"
            fields = [
                "image_id",
                "filename",
                "parent_image",
                *MORPHOLOGY_LABELS,
                "comments",
            ]
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "image_id": "1",
                    "filename": "a.jpg",
                    "parent_image": "a.jpg",
                    "dimple_like": "1",
                    "faceted": "0",
                    "layered": "-1",
                    "granular": "",
                })
            report = read_morphology_labels(path)
            self.assertEqual(report["labelled_image_count"], 1)
            self.assertEqual(report["label_counts"]["dimple_like"]["positive"], 1)
            self.assertEqual(report["label_counts"]["faceted"]["negative"], 1)
            self.assertEqual(report["label_counts"]["layered"]["ignored"], 1)
            self.assertEqual(report["label_counts"]["granular"]["ignored"], 1)


if __name__ == "__main__":
    unittest.main()
