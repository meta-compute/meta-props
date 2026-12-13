import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from fracture_representation import grouping


class ClusterInterpretationTests(unittest.TestCase):
    def helper(self, name):
        function = getattr(grouping, name, None)
        self.assertIsNotNone(function, f"grouping.{name} is not implemented")
        return function

    def test_condition_rows_include_zero_counts_and_noise(self):
        metadata = [
            {"condition": "A"},
            {"condition": "A"},
            {"condition": "B"},
            {"condition": ""},
        ]

        rows = self.helper("condition_cluster_rows")(
            metadata,
            np.array([0, 0, 1, -1]),
            "hdbscan",
            "min_cluster_size=2",
        )
        indexed = {
            (row["cluster_id"], row["condition"]): row
            for row in rows
        }

        self.assertEqual(len(rows), 9)
        self.assertEqual(indexed[(0, "A")]["image_count"], 2)
        self.assertEqual(indexed[(0, "A")]["cluster_percent"], 100.0)
        self.assertEqual(indexed[(0, "B")]["image_count"], 0)
        self.assertEqual(indexed[(0, "B")]["cluster_percent"], 0.0)
        self.assertTrue(indexed[(-1, "(missing)")]["is_noise"])
        self.assertEqual(indexed[(-1, "(missing)")]["image_count"], 1)

    def test_condition_rows_reject_mismatched_metadata(self):
        with self.assertRaisesRegex(ValueError, "same number"):
            self.helper("condition_cluster_rows")([{"condition": "A"}], np.array([0, 1]), "x", "y")

    def test_condition_scatter_writes_plot_and_handles_missing_values(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "condition.png"
            self.helper("scatter_categories")(
                path,
                np.array([[0.0, 1.0], [1.0, 0.0]]),
                ["A", ""],
                "PCA by condition",
            )
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)

    def test_cluster_images_refresh_into_cluster_and_noise_folders(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            source.mkdir()
            filenames = ["a.jpg", "b.jpg"]
            paths = {}
            for filename in filenames:
                path = source / filename
                Image.new("RGB", (4, 4), "red").save(path)
                paths[filename] = str(path)

            copy_images = self.helper("copy_cluster_images")
            first = copy_images(
                root, "hdbscan", filenames, paths, np.array([0, -1])
            )
            grouped = root / "grouped_images" / "hdbscan"
            self.assertEqual(first, ["grouped_images/hdbscan/cluster_00", "grouped_images/hdbscan/noise"])
            self.assertTrue((grouped / "cluster_00" / "a.jpg").is_file())
            self.assertTrue((grouped / "noise" / "b.jpg").is_file())

            copy_images(root, "hdbscan", filenames, paths, np.array([-1, 0]))
            self.assertFalse((grouped / "cluster_00" / "a.jpg").exists())
            self.assertTrue((grouped / "cluster_00" / "b.jpg").is_file())
            self.assertTrue((grouped / "noise" / "a.jpg").is_file())
            self.assertFalse((grouped / "noise" / "b.jpg").exists())

            copy_images(root, "hdbscan", ["b.jpg"], paths, np.array([0]))
            self.assertFalse((grouped / "noise" / "a.jpg").exists())

    def test_cluster_images_raise_when_a_source_is_missing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(FileNotFoundError):
                self.helper("copy_cluster_images")(
                    Path(temp_dir),
                    "hierarchical_k3",
                    ["missing.jpg"],
                    {"missing.jpg": str(Path(temp_dir) / "missing.jpg")},
                    np.array([0]),
                )


if __name__ == "__main__":
    unittest.main()
