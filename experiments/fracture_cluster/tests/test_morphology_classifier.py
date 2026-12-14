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
from prepare_labels import copy_label_images, filter_excluded_clusters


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
    def test_filter_excluded_clusters_removes_cluster_two(self):
        rows = [
            {"filename": "a.jpg", "cluster_id": "0"},
            {"filename": "b.jpg", "cluster_id": "2"},
            {"filename": "c.jpg", "cluster_id": "1"},
        ]
        kept = filter_excluded_clusters(rows, excluded={2})
        self.assertEqual([row["filename"] for row in kept], ["a.jpg", "c.jpg"])

    def test_copy_label_images_copies_only_csv_filenames(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images_dir = root / "images"
            destination = root / "label_images"
            images_dir.mkdir()
            (images_dir / "a.jpg").write_bytes(b"a")
            (images_dir / "b.jpg").write_bytes(b"b")
            (images_dir / "unused.jpg").write_bytes(b"x")
            destination.mkdir()
            (destination / "unused.jpg").write_bytes(b"old")
            copied = copy_label_images(
                images_dir=images_dir,
                destination=destination,
                filenames=["a.jpg", "b.jpg"],
            )
            self.assertEqual(copied, 2)
            self.assertTrue((destination / "a.jpg").is_file())
            self.assertTrue((destination / "b.jpg").is_file())
            self.assertFalse((destination / "unused.jpg").exists())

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
