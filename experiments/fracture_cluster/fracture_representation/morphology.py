"""Prepare K=4 morphology inspection sheets from existing experiment artifacts."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

INSPECTION_COLUMNS = [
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
]


def select_representatives(
    member_indices: list[int],
    medoid_index: int,
    similarity: np.ndarray,
) -> dict[str, list[int]]:
    """Choose medoid, nearest, and next-less-similar members without rerunning clustering."""
    if medoid_index not in member_indices:
        raise ValueError("medoid_index must be a member of the cluster")
    remaining = [index for index in member_indices if index != medoid_index]
    ordered = sorted(
        remaining,
        key=lambda index: (-float(similarity[medoid_index, index]), index),
    )
    near = ordered[:10]
    less = ordered[10:15]
    selected = {medoid_index, *near, *less}
    return {
        "medoid": [medoid_index],
        "near_medoid": near,
        "less_similar": less,
        "other": [index for index in member_indices if index not in selected],
    }


def select_diverse_indices(
    member_indices: list[int],
    medoid_index: int,
    closest_indices: list[int],
    similarity: np.ndarray,
    count: int = 5,
) -> list[int]:
    """Greedy farthest-point selection using existing cosine similarity."""
    excluded = {medoid_index, *closest_indices}
    candidates = [index for index in member_indices if index not in excluded]
    if count <= 0 or not candidates:
        return []

    distance = np.clip(1.0 - similarity, 0.0, 2.0)
    anchors = [medoid_index, *closest_indices]
    chosen: list[int] = []
    while candidates and len(chosen) < count:
        index = max(
            candidates,
            key=lambda candidate: (
                min(float(distance[candidate, anchor]) for anchor in anchors),
                -candidate,
            ),
        )
        chosen.append(index)
        candidates.remove(index)
        anchors.append(index)
    return chosen


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No header in {path}")
        return reader.fieldnames, list(reader)


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def _contact_sheet(
    items: list[dict],
    destination: Path,
    title: str,
    cols: int,
    thumb: tuple[int, int],
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    label_font = _font(14)
    title_font = _font(18)
    pad = 8
    label_h = 46
    title_h = 48
    cell_w = thumb[0] + pad * 2
    cell_h = thumb[1] + label_h + pad * 2
    rows = (len(items) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell_w, title_h + rows * cell_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 12), title, fill="black", font=title_font)

    for position, item in enumerate(items):
        row = position // cols
        col = position % cols
        x = col * cell_w + pad
        y = title_h + row * cell_h + pad
        with Image.open(item["path"]) as source:
            image = source.convert("RGB")
            image.thumbnail(thumb)
        tile = Image.new("RGB", thumb, (245, 245, 245))
        tile.paste(
            image,
            ((thumb[0] - image.width) // 2, (thumb[1] - image.height) // 2),
        )
        if item["is_medoid"]:
            ImageDraw.Draw(tile).rectangle(
                (0, 0, thumb[0] - 1, thumb[1] - 1),
                outline=(180, 60, 20),
                width=4,
            )
        canvas.paste(tile, (x, y))
        draw.text(
            (x, y + thumb[1] + 2),
            f"ID {item['image_id']} | {item['filename']}",
            fill="black",
            font=label_font,
        )
    canvas.save(destination, quality=92)


def _write_template(
    path: Path,
    clusters: list[dict],
) -> None:
    lines = [
        "# K=4 Cluster Morphology Inspection Template",
        "",
        "This template records visual observations only. Cluster ids are unsupervised "
        "groupings and do not imply fracture mechanisms.",
        "",
    ]
    for cluster in clusters:
        cluster_id = cluster["cluster_id"]
        lines.extend(
            [
                f"## Cluster {cluster_id:02d}",
                "",
                f"- Total image count: {cluster['image_count']}",
                f"- Medoid filename: `{cluster['medoid_filename']}`",
                "- Representative image filenames:",
            ]
        )
        for representative_type, filenames in cluster["representative_filenames"].items():
            label = representative_type.replace("_", " ").title()
            lines.append(f"  - {label} ({len(filenames)}):")
            if filenames:
                lines.extend(f"    - `{filename}`" for filename in filenames)
            else:
                lines.append("    - None available")
        lines.extend(
            [
                "",
                "### Common visual characteristics",
                "",
                "_Record observations here._",
                "",
                "### Differences within the cluster",
                "",
                "_Record observations here._",
                "",
                "### Unusual images",
                "",
                "_Record observations here._",
                "",
                "### Possible morphological interpretations",
                "",
                "_Record neutral interpretations here. Do not assign fracture mechanisms "
                "without evidence._",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def generate_morphology_inspection(
    root: Path,
    output_dir: Path,
) -> dict:
    """Generate morphology sheets from Experiment 1/2 artifacts without recomputing them."""
    metadata_path = root / "metadata.csv"
    images_dir = root / "images"
    experiment_1 = root / "outputs" / "experiment_1"
    experiment_2 = root / "outputs" / "experiment_2"

    metadata_fields, metadata_rows = _read_csv(metadata_path)
    if "filename" not in metadata_fields:
        raise ValueError("metadata.csv has no filename column")
    metadata_by_filename = {
        row["filename"]: row
        for row in metadata_rows
        if row.get("filename")
    }

    embedding_fields, embedding_rows = _read_csv(experiment_1 / "embeddings.csv")
    required_embedding_fields = {"embedding_row", "filename"}
    if not required_embedding_fields.issubset(embedding_fields):
        raise ValueError("Experiment 1 embeddings.csv lacks embedding_row or filename")
    filenames = [row["filename"] for row in embedding_rows]
    if len(filenames) != len(set(filenames)):
        raise ValueError("Experiment 1 embeddings.csv contains duplicate filenames")
    image_ids = [row["embedding_row"] for row in embedding_rows]
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("Experiment 1 embeddings.csv contains duplicate embedding_row values")

    normalized = np.load(experiment_1 / "embeddings_l2.npy")
    similarity = np.load(experiment_2 / "cosine_similarity.npy")
    if normalized.shape[0] != len(filenames):
        raise ValueError("Experiment 1 embedding row count does not match embeddings.csv")
    if similarity.shape != (len(filenames), len(filenames)):
        raise ValueError("Experiment 2 similarity matrix dimensions do not match embeddings")

    assignment_fields, assignment_rows = _read_csv(
        experiment_2 / "cluster_assignments.csv"
    )
    required_assignment_fields = {
        "filename",
        "algorithm",
        "parameter",
        "cluster_id",
        "is_noise",
    }
    if not required_assignment_fields.issubset(assignment_fields):
        raise ValueError("Experiment 2 cluster_assignments.csv lacks required columns")
    k4_rows = [
        row
        for row in assignment_rows
        if row["algorithm"] == "hierarchical_average_cosine"
        and row["parameter"] == "n_clusters=4"
    ]
    if len(k4_rows) != len(filenames):
        raise ValueError("K=4 assignments do not cover every Experiment 1 embedding")
    if {row["filename"] for row in k4_rows} != set(filenames):
        raise ValueError("K=4 assignment filenames do not match Experiment 1 embeddings")
    if any(row["is_noise"].strip().lower() in {"true", "1"} for row in k4_rows):
        raise ValueError("K=4 hierarchical assignments unexpectedly contain noise")

    assignment_by_filename = {row["filename"]: row for row in k4_rows}
    cluster_ids = sorted({int(row["cluster_id"]) for row in k4_rows})
    if cluster_ids != [0, 1, 2, 3]:
        raise ValueError(f"Expected K=4 clusters 0-3, found {cluster_ids}")

    medoid_fields, medoid_rows = _read_csv(experiment_2 / "medoids.csv")
    required_medoid_fields = {
        "algorithm",
        "parameter",
        "cluster_id",
        "medoid_filename",
        "cluster_size",
    }
    if not required_medoid_fields.issubset(medoid_fields):
        raise ValueError("Experiment 2 medoids.csv lacks required columns")
    medoids = {
        int(row["cluster_id"]): row["medoid_filename"]
        for row in medoid_rows
        if row["algorithm"] == "hierarchical_average_cosine"
        and row["parameter"] == "n_clusters=4"
    }
    if set(medoids) != set(cluster_ids):
        raise ValueError("K=4 medoids do not cover clusters 0-3")

    filename_to_index = {filename: index for index, filename in enumerate(filenames)}
    missing_images = [
        filename
        for filename in filenames
        if not (images_dir / filename).is_file()
    ]
    if missing_images:
        raise FileNotFoundError(
            "Original images missing from images/: " + ", ".join(missing_images)
        )
    missing_metadata = sorted(set(filenames) - set(metadata_by_filename))
    if missing_metadata:
        raise ValueError(
            "metadata.csv does not identify embeddings: " + ", ".join(missing_metadata)
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    inspection_rows = []
    cluster_summaries = []
    for cluster_id in cluster_ids:
        member_indices = [
            index
            for index, filename in enumerate(filenames)
            if int(assignment_by_filename[filename]["cluster_id"]) == cluster_id
        ]
        medoid_filename = medoids[cluster_id]
        medoid_index = filename_to_index[medoid_filename]
        if medoid_index not in member_indices:
            raise ValueError(f"Medoid {medoid_filename} is not in cluster {cluster_id}")
        selection = select_representatives(member_indices, medoid_index, similarity)
        representative_types = {
            index: representative_type
            for representative_type, indices in selection.items()
            for index in indices
        }

        for index in member_indices:
            representative_type = representative_types[index]
            inspection_rows.append(
                {
                    "image_id": image_ids[index],
                    "filename": filenames[index],
                    "cluster_id": cluster_id,
                    "is_medoid": index == medoid_index,
                    "representative_type": representative_type,
                    "visual_observation": "",
                    "surface_texture": "",
                    "visible_features": "",
                    "morphology_variation": "",
                    "comments": "",
                }
            )

        all_items = [
            {
                "path": images_dir / filenames[index],
                "image_id": image_ids[index],
                "filename": filenames[index],
                "is_medoid": index == medoid_index,
            }
            for index in member_indices
        ]
        representative_items = [
            item
            for index in [
                *selection["medoid"],
                *selection["near_medoid"],
                *selection["less_similar"],
            ]
            for item in all_items
            if item["filename"] == filenames[index]
        ]
        cluster_dir = output_dir / f"cluster_{cluster_id:02d}"
        _contact_sheet(
            all_items,
            cluster_dir / "all_images.png",
            f"K=4 cluster {cluster_id} - all {len(all_items)} images",
            cols=5,
            thumb=(220, 165),
        )
        _contact_sheet(
            representative_items,
            cluster_dir / "representative_images.png",
            f"K=4 cluster {cluster_id} - representative images",
            cols=4,
            thumb=(240, 180),
        )

        cluster_summaries.append(
            {
                "cluster_id": cluster_id,
                "image_count": len(member_indices),
                "medoid_filename": medoid_filename,
                "representative_filenames": {
                    representative_type: [
                        filenames[index] for index in selection[representative_type]
                    ]
                    for representative_type in (
                        "medoid",
                        "near_medoid",
                        "less_similar",
                        "other",
                    )
                },
                "requested_near_medoid_count": 10,
                "available_near_medoid_count": len(selection["near_medoid"]),
                "requested_less_similar_count": 5,
                "available_less_similar_count": len(selection["less_similar"]),
            }
        )

    inspection_path = output_dir / "morphology_inspection.csv"
    with inspection_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=INSPECTION_COLUMNS)
        writer.writeheader()
        writer.writerows(inspection_rows)

    _write_template(output_dir / "cluster_morphology_template.md", cluster_summaries)

    summary = {
        "experiment": "3_1",
        "k": 4,
        "cluster_count": len(cluster_ids),
        "image_count": len(filenames),
        "image_id_source": "embedding_row",
        "cluster_assignment_source": "outputs/experiment_2/cluster_assignments.csv",
        "embedding_source": "outputs/experiment_1/embeddings_l2.npy",
        "similarity_source": "outputs/experiment_2/cosine_similarity.npy",
        "medoid_source": "outputs/experiment_2/medoids.csv",
        "metadata_source": "metadata.csv",
        "image_source": "images/",
        "clustering_rerun": False,
        "model_training_performed": False,
        "condition_scale_magnification_used_for_selection": False,
        "representative_selection": {
            "near_medoid": "10 most similar non-medoid members",
            "less_similar": "5 next-most-similar non-medoid members",
            "short_clusters": "Use every available member; do not invent replacements",
        },
        "clusters": cluster_summaries,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def generate_medoid_selections(root: Path, output_dir: Path) -> dict:
    """Select 1 medoid, 10 closest, and 5 diverse images per existing K=4 cluster."""
    experiment_1 = root / "outputs" / "experiment_1"
    experiment_2 = root / "outputs" / "experiment_2"
    images_dir = root / "images"

    embedding_fields, embedding_rows = _read_csv(experiment_1 / "embeddings.csv")
    if not {"embedding_row", "filename"}.issubset(embedding_fields):
        raise ValueError("Experiment 1 embeddings.csv lacks embedding_row or filename")
    filenames = [row["filename"] for row in embedding_rows]
    image_ids = [row["embedding_row"] for row in embedding_rows]

    normalized = np.load(experiment_1 / "embeddings_l2.npy")
    if normalized.shape[0] != len(filenames):
        raise ValueError("Experiment 1 embedding row count does not match embeddings.csv")
    similarity = normalized @ normalized.T
    similarity = np.clip(similarity, -1.0, 1.0).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)

    assignment_fields, assignment_rows = _read_csv(
        experiment_2 / "cluster_assignments.csv"
    )
    if not {"filename", "algorithm", "parameter", "cluster_id", "is_noise"}.issubset(
        assignment_fields
    ):
        raise ValueError("Experiment 2 cluster_assignments.csv lacks required columns")
    k4_rows = [
        row
        for row in assignment_rows
        if row["algorithm"] == "hierarchical_average_cosine"
        and row["parameter"] == "n_clusters=4"
    ]
    if len(k4_rows) != len(filenames):
        raise ValueError("K=4 assignments do not cover every Experiment 1 embedding")
    if {row["filename"] for row in k4_rows} != set(filenames):
        raise ValueError("K=4 assignment filenames do not match Experiment 1 embeddings")

    assignment_by_filename = {row["filename"]: row for row in k4_rows}
    cluster_ids = sorted({int(row["cluster_id"]) for row in k4_rows})
    if cluster_ids != [0, 1, 2, 3]:
        raise ValueError(f"Expected K=4 clusters 0-3, found {cluster_ids}")

    medoid_fields, medoid_rows = _read_csv(experiment_2 / "medoids.csv")
    if not {"algorithm", "parameter", "cluster_id", "medoid_filename"}.issubset(
        medoid_fields
    ):
        raise ValueError("Experiment 2 medoids.csv lacks required columns")
    medoids = {
        int(row["cluster_id"]): row["medoid_filename"]
        for row in medoid_rows
        if row["algorithm"] == "hierarchical_average_cosine"
        and row["parameter"] == "n_clusters=4"
    }
    if set(medoids) != set(cluster_ids):
        raise ValueError("K=4 medoids do not cover clusters 0-3")

    filename_to_index = {filename: index for index, filename in enumerate(filenames)}
    for filename in filenames:
        if not (images_dir / filename).is_file():
            raise FileNotFoundError(f"Original image missing: {images_dir / filename}")

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_rows = []
    cluster_summaries = []
    for cluster_id in cluster_ids:
        member_indices = [
            index
            for index, filename in enumerate(filenames)
            if int(assignment_by_filename[filename]["cluster_id"]) == cluster_id
        ]
        medoid_filename = medoids[cluster_id]
        medoid_index = filename_to_index[medoid_filename]
        if medoid_index not in member_indices:
            raise ValueError(f"Medoid {medoid_filename} is not in cluster {cluster_id}")

        ordered_remaining = sorted(
            (index for index in member_indices if index != medoid_index),
            key=lambda index: (
                -float(similarity[medoid_index, index]),
                filenames[index],
            ),
        )
        closest_indices = ordered_remaining[:10]
        diverse_indices = select_diverse_indices(
            member_indices=member_indices,
            medoid_index=medoid_index,
            closest_indices=closest_indices,
            similarity=similarity,
            count=5,
        )

        selection_groups = (
            ("medoid", [medoid_index]),
            ("closest", closest_indices),
            ("diverse", diverse_indices),
        )
        selected_indices: list[int] = []
        for selection_type, indices in selection_groups:
            for index in indices:
                if index in selected_indices:
                    continue
                selected_indices.append(index)
                cosine_to_medoid = float(similarity[medoid_index, index])
                csv_rows.append(
                    {
                        "filename": filenames[index],
                        "cluster_id": cluster_id,
                        "image_id": image_ids[index],
                        "selection_type": selection_type,
                        "cosine_similarity_to_medoid": f"{cosine_to_medoid:.6f}",
                        "cosine_distance_to_medoid": f"{max(0.0, 1.0 - cosine_to_medoid):.6f}",
                        "is_medoid": index == medoid_index,
                    }
                )

        cluster_dir = output_dir / f"cluster_{cluster_id:02d}"
        selected_dir = cluster_dir / "selected"
        selected_dir.mkdir(parents=True, exist_ok=True)

        def items(indices: list[int]) -> list[dict]:
            return [
                {
                    "path": images_dir / filenames[index],
                    "image_id": image_ids[index],
                    "filename": filenames[index],
                    "is_medoid": index == medoid_index,
                }
                for index in indices
            ]

        medoid_items = items([medoid_index])
        closest_items = items(closest_indices)
        diverse_items = items(diverse_indices)
        all_items = items(selected_indices)

        _contact_sheet(
            medoid_items,
            cluster_dir / "medoid.png",
            f"K=4 cluster {cluster_id} - medoid",
            cols=4,
            thumb=(240, 180),
        )
        _contact_sheet(
            closest_items,
            cluster_dir / "closest_10.png",
            f"K=4 cluster {cluster_id} - 10 closest to medoid",
            cols=5,
            thumb=(220, 165),
        )
        _contact_sheet(
            diverse_items,
            cluster_dir / "diverse_5.png",
            f"K=4 cluster {cluster_id} - 5 diverse images",
            cols=5,
            thumb=(220, 165),
        )
        _contact_sheet(
            all_items,
            cluster_dir / "all_selected.png",
            f"K=4 cluster {cluster_id} - all selected images",
            cols=5,
            thumb=(220, 165),
        )
        for index in selected_indices:
            shutil.copy2(
                images_dir / filenames[index],
                selected_dir / filenames[index],
            )

        cluster_summaries.append(
            {
                "cluster_id": cluster_id,
                "cluster_size": len(member_indices),
                "medoid_filename": medoid_filename,
                "closest_count": len(closest_indices),
                "diverse_count": len(diverse_indices),
                "selected_count": len(selected_indices),
                "selected_filenames": [filenames[index] for index in selected_indices],
            }
        )

    selected_path = output_dir / "selected_images.csv"
    fields = [
        "filename",
        "cluster_id",
        "image_id",
        "selection_type",
        "cosine_similarity_to_medoid",
        "cosine_distance_to_medoid",
        "is_medoid",
    ]
    with selected_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)

    summary = {
        "experiment": "3_1",
        "k": 4,
        "clustering_rerun": False,
        "cluster_assignment_source": "outputs/experiment_2/cluster_assignments.csv",
        "embedding_source": "outputs/experiment_1/embeddings_l2.npy",
        "medoid_source": "outputs/experiment_2/medoids.csv",
        "condition_scale_magnification_used_for_selection": False,
        "cluster_ids_are_morphology_labels": False,
        "selected_count": len(csv_rows),
        "expected_per_cluster": {
            "medoid": 1,
            "closest": 10,
            "diverse": 5,
        },
        "clusters": cluster_summaries,
        "disclaimer": "Cluster ids are unsupervised similarity groups and are not morphology classes.",
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(f"saved medoid selections for {len(csv_rows)} images to {output_dir}")
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "outputs" / "experiment_3_1"
    summary = generate_morphology_inspection(root, output_dir)
    generate_medoid_selections(root, output_dir)
    print(
        f"saved K=4 morphology inspection for {summary['image_count']} images "
        f"to {output_dir}"
    )


if __name__ == "__main__":
    main()
