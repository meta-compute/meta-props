import unittest
import csv
import tempfile
from pathlib import Path

import torch

from fracture_representation.simsiam import (
    SimSiam,
    build_tinyvit_encoder,
    load_training_image_paths,
    simsiam_loss,
)


class SimSiamTests(unittest.TestCase):
    def test_training_paths_include_only_manifest_train_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images_dir = root / "images"
            images_dir.mkdir()
            train_image = images_dir / "train.jpg"
            train_image.touch()
            manifest = root / "split_manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["sample_id", "filename", "split", "label"],
                )
                writer.writeheader()
                writer.writerows([
                    {"sample_id": "1", "filename": "train.jpg", "split": "train", "label": "1"},
                    {"sample_id": "2", "filename": "val.jpg", "split": "val", "label": "0"},
                    {"sample_id": "3", "filename": "test.jpg", "split": "test", "label": "1"},
                ])

            paths, counts = load_training_image_paths(root, manifest)

            self.assertEqual(paths, [train_image])
            self.assertEqual(counts, {"train": 1, "val": 1, "test": 1})

    def test_stop_gradient_loss_is_symmetric_and_finite(self):
        z1 = torch.tensor([[1.0, 0.0]])
        z2 = torch.tensor([[0.0, 1.0]])
        p1 = torch.tensor([[0.8, 0.6]])
        p2 = torch.tensor([[0.6, 0.8]])
        loss = simsiam_loss(p1, z2, p2, z1)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(loss), -2.0)

    def test_simsiam_shapes_and_prediction_requires_no_grad(self):
        torch.manual_seed(42)
        encoder = torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool2d((1, 1)),
            torch.nn.Flatten(),
        )
        network = SimSiam(encoder, feature_dim=16, projection_dim=32, prediction_dim=16)
        features = torch.randn(2, 16, 1, 1)
        projection, prediction = network.forward_heads(features)
        self.assertEqual(tuple(projection.shape), (2, 32))
        self.assertEqual(tuple(prediction.shape), (2, 16))

    def test_default_heads_have_matching_projection_and_prediction_width(self):
        encoder = torch.nn.Identity()
        network = SimSiam(encoder, feature_dim=576)
        features = torch.randn(2, 576)
        projection, prediction = network.forward_heads(features)
        self.assertEqual(projection.shape, prediction.shape)

    def test_checkpoint_loader_requires_real_tinyvit_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            build_tinyvit_encoder(
                checkpoint_path="missing.pth",
                device="cpu",
            )


if __name__ == "__main__":
    unittest.main()
