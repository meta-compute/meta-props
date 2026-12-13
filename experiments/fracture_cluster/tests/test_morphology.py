import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from fracture_representation import morphology


class MorphologyInspectionTests(unittest.TestCase):
    def test_diverse_selection_excludes_closest_and_avoids_duplicates(self):
        similarity = np.array(
            [
                [1.0, 0.9, 0.8, 0.1, 0.2, 0.3, 0.4],
                [0.9, 1.0, 0.7, 0.2, 0.3, 0.4, 0.5],
                [0.8, 0.7, 1.0, 0.3, 0.4, 0.5, 0.6],
                [0.1, 0.2, 0.3, 1.0, 0.9, 0.8, 0.7],
                [0.2, 0.3, 0.4, 0.9, 1.0, 0.7, 0.6],
                [0.3, 0.4, 0.5, 0.8, 0.7, 1.0, 0.9],
                [0.4, 0.5, 0.6, 0.7, 0.6, 0.9, 1.0],
            ],
            dtype=np.float32,
        )
        medoid = 0
        closest = [1, 2]
        diverse = morphology.select_diverse_indices(
            member_indices=list(range(7)),
            medoid_index=medoid,
            closest_indices=closest,
            similarity=similarity,
            count=3,
        )
        self.assertEqual(len(diverse), 3)
        self.assertEqual(len(set(diverse)), 3)
        self.assertFalse(set(diverse) & {medoid, *closest})

    def test_representative_selection_uses_similarity_order_and_caps_small_clusters(self):
        similarity = np.zeros((20, 20), dtype=np.float32)
        similarity[:, 0] = np.linspace(1.0, 0.0, 20)
        similarity[0, :] = similarity[:, 0]
        similarity[0, 0] = 1.0

        selection = morphology.select_representatives(
            member_indices=[0, *range(1, 20)],
            medoid_index=0,
            similarity=similarity,
        )

        self.assertEqual(selection["medoid"], [0])
        self.assertEqual(selection["near_medoid"], list(range(1, 11)))
        self.assertEqual(selection["less_similar"], list(range(11, 16)))
        self.assertEqual(selection["other"], list(range(16, 20)))

        small = morphology.select_representatives(
            member_indices=[0, 1, 2, 3, 4, 5, 6],
            medoid_index=0,
            similarity=similarity[:7, :7],
        )
        self.assertEqual(small["near_medoid"], [1, 2, 3, 4, 5, 6])
        self.assertEqual(small["less_similar"], [])

    def test_generate_exports_k4_sheets_csv_template_and_summary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images_dir = root / "images"
            images_dir.mkdir()
            output_dir = root / "outputs" / "experiment_3_1"
            experiment_1 = root / "outputs" / "experiment_1"
            experiment_2 = root / "outputs" / "experiment_2"
            experiment_1.mkdir(parents=True)
            experiment_2.mkdir(parents=True)

            filenames = [f"image_{index}.jpg" for index in range(8)]
            for filename in filenames:
                Image.new("RGB", (20, 20), "gray").save(images_dir / filename)

            with (root / "metadata.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["filename", "condition"])
                writer.writeheader()
                for filename in filenames:
                    writer.writerow({"filename": filename, "condition": "unused"})

            with (experiment_1 / "embeddings.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["embedding_row", "filename"],
                )
                writer.writeheader()
                for index, filename in enumerate(filenames):
                    writer.writerow({"embedding_row": index, "filename": filename})

            np.save(experiment_1 / "embeddings_l2.npy", np.eye(8, dtype=np.float32))
            similarity = np.eye(8, dtype=np.float32)
            np.save(experiment_2 / "cosine_similarity.npy", similarity)

            with (experiment_2 / "cluster_assignments.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "filename",
                        "algorithm",
                        "parameter",
                        "cluster_id",
                        "is_noise",
                        "is_medoid",
                        "medoid_filename",
                        "cosine_to_medoid",
                    ],
                )
                writer.writeheader()
                for index, filename in enumerate(filenames):
                    cluster_id = index % 4
                    writer.writerow(
                        {
                            "filename": filename,
                            "algorithm": "hierarchical_average_cosine",
                            "parameter": "n_clusters=4",
                            "cluster_id": cluster_id,
                            "is_noise": False,
                            "is_medoid": index < 4,
                            "medoid_filename": filenames[cluster_id],
                            "cosine_to_medoid": 1.0 if index < 4 else 0.0,
                        }
                    )

            with (experiment_2 / "medoids.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "algorithm",
                        "parameter",
                        "cluster_id",
                        "medoid_filename",
                        "cluster_size",
                    ],
                )
                writer.writeheader()
                for cluster_id in range(4):
                    writer.writerow(
                        {
                            "algorithm": "hierarchical_average_cosine",
                            "parameter": "n_clusters=4",
                            "cluster_id": cluster_id,
                            "medoid_filename": filenames[cluster_id],
                            "cluster_size": 2,
                        }
                    )

            summary = morphology.generate_morphology_inspection(root, output_dir)

            self.assertEqual(summary["cluster_count"], 4)
            self.assertEqual(summary["image_count"], 8)
            self.assertEqual(summary["image_id_source"], "embedding_row")
            for cluster_id in range(4):
                cluster_dir = output_dir / f"cluster_{cluster_id:02d}"
                self.assertTrue((cluster_dir / "all_images.png").is_file())
                self.assertTrue((cluster_dir / "representative_images.png").is_file())

            with (output_dir / "morphology_inspection.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 8)
            self.assertEqual(
                list(rows[0]),
                [
                    "image_id",
                    "filename",
                    "cluster_id",
                    "is_medoid",
                    "representative_type",
                    "visual_observation",
                    "surface_texture",
                    "visible_features",
                    "morphology_variation",
                    "comments",
                ],
            )
            self.assertTrue(all(row["visual_observation"] == "" for row in rows))
            self.assertTrue((output_dir / "cluster_morphology_template.md").is_file())
            self.assertEqual(
                json.loads((output_dir / "summary.json").read_text(encoding="utf-8")),
                summary,
            )


if __name__ == "__main__":
    unittest.main()
