"""Static/unit checks for experiment 5 helpers. Does not train models."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from fracture_representation.mil_morphology import (
    EXPECTED_LABELLED_COUNT,
    LABEL_NAMES,
    _axis_bounds,
    create_patch_bags,
    make_parent_folds,
    validate_morphology_labels,
)


ROOT = Path(__file__).resolve().parents[1]
LABEL_CSV = ROOT / "outputs" / "experiment_4_morphology" / "morphology_labels.csv"
IMAGES = ROOT / "images"


class MilMorphologyTests(unittest.TestCase):
    def test_label_csv_validates(self):
        report = validate_morphology_labels(LABEL_CSV, IMAGES)
        self.assertEqual(report["n_labelled"], EXPECTED_LABELLED_COUNT)
        self.assertEqual(set(report["label_counts"]), set(LABEL_NAMES))
        for counts in report["label_counts"].values():
            self.assertEqual(
                counts["positive"] + counts["negative"],
                report["n_labelled"],
            )

    def test_axis_bounds_cover_remainder(self):
        bounds = _axis_bounds(1000, 3)
        self.assertEqual(bounds[0], (0, 333))
        self.assertEqual(bounds[-1][1], 1000)
        self.assertEqual(sum(b[1] - b[0] for b in bounds), 1000)

    def test_patches_keep_parent_mapping(self):
        report = validate_morphology_labels(LABEL_CSV, IMAGES)
        record = report["records"][0]
        with tempfile.TemporaryDirectory() as temp_dir:
            out = create_patch_bags([record], Path(temp_dir), grid_rows=3, grid_cols=3)
            self.assertEqual(out["n_patches"], 9)
            self.assertFalse(out["labels_copied_to_patches"])
            for row in out["manifest"]:
                self.assertEqual(row["parent_image"], record.parent_image)
                self.assertTrue(Path(row["patch_path"]).is_file())
                with Image.open(row["patch_path"]) as patch:
                    self.assertGreater(patch.size[0], 0)
                    self.assertGreater(patch.size[1], 0)

    def test_parent_folds(self):
        report = validate_morphology_labels(LABEL_CSV, IMAGES)
        folds, info = make_parent_folds(report["records"], n_splits=5, seed=42)
        self.assertGreaterEqual(len(folds), 3)
        self.assertIn("method", info)
        seen = set()
        for train_idx, val_idx in folds:
            self.assertTrue(len(train_idx) > 0)
            self.assertTrue(len(val_idx) > 0)
            seen.update(map(int, val_idx))
        self.assertEqual(len(seen), len(report["records"]))


if __name__ == "__main__":
    unittest.main()
