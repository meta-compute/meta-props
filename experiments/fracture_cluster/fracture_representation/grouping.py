"""Similarity, projections, and unsupervised groups. Cluster ids are not classes."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA

from fracture_representation.config import (
    DISCLAIMER,
    EXPERIMENT_2,
    HDBSCAN_MIN_CLUSTER_SIZE,
    IMAGES_DIR,
    SEED,
)
from fracture_representation.tables import write_rows


def cosine_similarity(normalized: np.ndarray) -> np.ndarray:
    similarity = np.clip(normalized @ normalized.T, -1.0, 1.0).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)
    return similarity


def save_similarity(path_stem: Path, similarity: np.ndarray, filenames: list[str]) -> None:
    np.save(path_stem.with_suffix(".npy"), similarity)
    with path_stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", *filenames])
        for name, row in zip(filenames, similarity):
            writer.writerow([name, *[f"{value:.6f}" for value in row]])


def nearest_neighbours(similarity: np.ndarray, filenames: list[str], k: int) -> list[dict]:
    rows = []
    for index, name in enumerate(filenames):
        order = np.argsort(-similarity[index], kind="mergesort")
        kept = [int(j) for j in order if int(j) != index][:k]
        for rank, neighbour in enumerate(kept, start=1):
            rows.append(
                {
                    "filename": name,
                    "rank": rank,
                    "neighbour_filename": filenames[neighbour],
                    "cosine_similarity": f"{float(similarity[index, neighbour]):.6f}",
                }
            )
    return rows


def image_paths_for(filenames: list[str]) -> dict[str, str]:
    return {name: str(IMAGES_DIR / name) for name in filenames}


def fit_pca(normalized: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pca = PCA(n_components=2, random_state=SEED)
    return pca.fit_transform(normalized), pca.explained_variance_ratio_


def fit_umap(normalized: np.ndarray) -> tuple[np.ndarray, int]:
    import umap

    n_neighbors = min(15, len(normalized) - 1)
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        metric="cosine",
        random_state=SEED,
        n_jobs=1,
        compatibility_layout=True,
    )
    return reducer.fit_transform(normalized), n_neighbors


def coordinate_rows(filenames: list[str], xy: np.ndarray, prefix: str) -> list[dict]:
    return [
        {
            "filename": name,
            f"{prefix}_1": f"{float(xy[i, 0]):.6f}",
            f"{prefix}_2": f"{float(xy[i, 1]):.6f}",
        }
        for i, name in enumerate(filenames)
    ]


def average_linkage(normalized: np.ndarray) -> np.ndarray:
    return linkage(pdist(normalized, metric="cosine"), method="average")


def cut_tree(linkage_matrix: np.ndarray, n_clusters: int) -> np.ndarray:
    return fcluster(linkage_matrix, t=n_clusters, criterion="maxclust").astype(int) - 1


def save_dendrogram(linkage_matrix: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    dendrogram(
        linkage_matrix,
        ax=ax,
        no_labels=True,
        color_threshold=0,
        above_threshold_color="#3d5a80",
    )
    ax.set_title("Average-linkage dendrogram (cosine distance). Labels omitted.")
    ax.set_ylabel("cosine distance")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def scatter(path: Path, xy: np.ndarray, title: str, labels: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    if labels is None:
        ax.scatter(xy[:, 0], xy[:, 1], s=18, c="#3d5a80", alpha=0.85)
    else:
        noise = labels < 0
        cluster_ids = sorted(set(int(v) for v in labels if int(v) >= 0))
        cmap = plt.colormaps["tab10"]
        for position, cluster_id in enumerate(cluster_ids):
            mask = labels == cluster_id
            ax.scatter(
                xy[mask, 0],
                xy[mask, 1],
                s=18,
                color=cmap(position % 10),
                alpha=0.9,
                label=f"cluster {cluster_id}",
            )
        if noise.any():
            ax.scatter(xy[noise, 0], xy[noise, 1], s=22, c="#888888", marker="x", label="noise")
        ax.legend(loc="best", fontsize=8, frameon=False)
    ax.set_title(title + "\nIds are not fracture classes.")
    ax.set_xlabel("component 1")
    ax.set_ylabel("component 2")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def scatter_categories(path: Path, xy: np.ndarray, categories: list[str], title: str) -> None:
    if len(xy) != len(categories):
        raise ValueError("coordinates and categories must have the same number of rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    categories = [category.strip() or "(missing)" for category in categories]
    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.colormaps["tab10"]
    for position, category in enumerate(sorted(set(categories))):
        mask = np.array([value == category for value in categories])
        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=18,
            color=cmap(position % 10),
            alpha=0.9,
            label=category,
        )
    ax.legend(loc="best", fontsize=8, frameon=False, title="condition")
    ax.set_title(title + "\n2D projection only; condition is metadata, not a model input.")
    ax.set_xlabel("component 1")
    ax.set_ylabel("component 2")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def condition_cluster_rows(
    meta_rows: list[dict],
    labels: np.ndarray,
    algorithm: str,
    parameter: str,
) -> list[dict]:
    if len(meta_rows) != len(labels):
        raise ValueError("metadata and labels must have the same number of rows")
    conditions = [
        (row.get("condition") or "").strip() or "(missing)"
        for row in meta_rows
    ]
    all_conditions = sorted(set(conditions))
    rows = []
    for cluster_id in sorted(set(int(value) for value in labels)):
        members = [condition for condition, label in zip(conditions, labels) if label == cluster_id]
        cluster_size = len(members)
        for condition in all_conditions:
            count = members.count(condition)
            rows.append(
                {
                    "algorithm": algorithm,
                    "parameter": parameter,
                    "cluster_id": cluster_id,
                    "is_noise": cluster_id < 0,
                    "condition": condition,
                    "image_count": count,
                    "cluster_percent": round(100.0 * count / cluster_size, 2),
                }
            )
    return rows


def copy_cluster_images(
    output_dir: Path,
    sheet_name: str,
    filenames: list[str],
    paths: dict[str, str],
    labels: np.ndarray,
) -> list[str]:
    if len(filenames) != len(labels):
        raise ValueError("filenames and labels must have the same number of rows")
    if Path(sheet_name).name != sheet_name or sheet_name in ("", ".", ".."):
        raise ValueError(f"Invalid cluster run name: {sheet_name!r}")

    sources = []
    for filename in filenames:
        if Path(filename).name != filename or filename in ("", ".", ".."):
            raise ValueError(f"Invalid image filename: {filename!r}")
        source = Path(paths[filename])
        if not source.is_file():
            raise FileNotFoundError(f"Image for cluster grouping does not exist: {source}")
        sources.append(source)

    run_dir = output_dir / "grouped_images" / sheet_name
    if run_dir.is_dir():
        for folder in run_dir.iterdir():
            is_cluster_folder = folder.name.startswith("cluster_") and folder.name[8:].isdigit()
            if folder.is_dir() and (folder.name == "noise" or is_cluster_folder):
                for old_copy in folder.iterdir():
                    if old_copy.is_file():
                        old_copy.unlink()
                if not any(folder.iterdir()):
                    folder.rmdir()

    folders = []
    for filename, source, raw_label in zip(filenames, sources, labels):
        cluster_id = int(raw_label)
        folder_name = "noise" if cluster_id < 0 else f"cluster_{cluster_id:02d}"
        destination_dir = run_dir / folder_name
        destination_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination_dir / filename)
        relative_folder = destination_dir.relative_to(output_dir).as_posix()
        if relative_folder not in folders:
            folders.append(relative_folder)
    return folders


def medoid_indices(normalized: np.ndarray, labels: np.ndarray) -> dict[int, int]:
    medoids = {}
    for cluster_id in sorted(set(int(v) for v in labels if int(v) >= 0)):
        members = np.flatnonzero(labels == cluster_id)
        if len(members) == 1:
            medoids[cluster_id] = int(members[0])
            continue
        block = normalized[members]
        similarity = block @ block.T
        mean_similarity = (similarity.sum(axis=1) - 1.0) / (len(members) - 1)
        medoids[cluster_id] = int(members[int(np.argmax(mean_similarity))])
    return medoids


def assignment_rows(
    filenames: list[str],
    normalized: np.ndarray,
    labels: np.ndarray,
    algorithm: str,
    parameter: str,
    medoids: dict[int, int],
) -> tuple[list[dict], list[dict]]:
    assignments = []
    medoid_table = []
    for cluster_id, index in medoids.items():
        medoid_table.append(
            {
                "algorithm": algorithm,
                "parameter": parameter,
                "cluster_id": cluster_id,
                "medoid_filename": filenames[index],
                "cluster_size": int(np.sum(labels == cluster_id)),
            }
        )
    for index, name in enumerate(filenames):
        cluster_id = int(labels[index])
        is_noise = cluster_id < 0
        if is_noise:
            medoid_name = ""
            cosine_to_medoid = ""
            is_medoid = False
        else:
            medoid_index = medoids[cluster_id]
            medoid_name = filenames[medoid_index]
            cosine_to_medoid = f"{float(normalized[index] @ normalized[medoid_index]):.6f}"
            is_medoid = index == medoid_index
        assignments.append(
            {
                "filename": name,
                "algorithm": algorithm,
                "parameter": parameter,
                "cluster_id": cluster_id,
                "is_noise": is_noise,
                "is_medoid": is_medoid,
                "medoid_filename": medoid_name,
                "cosine_to_medoid": cosine_to_medoid,
            }
        )
    return assignments, medoid_table


def fit_hdbscan(normalized: np.ndarray) -> dict:
    try:
        import hdbscan
    except ImportError as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

    min_cluster_size = min(HDBSCAN_MIN_CLUSTER_SIZE, max(2, len(normalized) // 5))
    # BallTree has no cosine metric. Pass the cosine distance matrix instead.
    distance = np.clip(1.0 - (normalized @ normalized.T), 0.0, 2.0).astype(np.float64)
    np.fill_diagonal(distance, 0.0)
    labels = np.asarray(
        hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric="precomputed").fit_predict(distance),
        dtype=int,
    )
    return {
        "available": True,
        "metric": "cosine_precomputed",
        "min_cluster_size": min_cluster_size,
        "labels": labels,
        "n_clusters": int(len(set(labels) - {-1})),
        "n_noise": int(np.sum(labels < 0)),
    }


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def contact_sheet(
    items: list[dict],
    dest: Path,
    title: str,
    cols: int = 6,
    thumb: tuple[int, int] = (220, 160),
) -> None:
    if not items:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    label_font = _font(14)
    title_font = _font(18)
    pad = 8
    label_h = 36
    title_h = 48
    cell_w = thumb[0] + pad * 2
    cell_h = thumb[1] + label_h + pad * 2
    n_rows = (len(items) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell_w, title_h + n_rows * cell_h), "white")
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
        tile.paste(image, ((thumb[0] - image.width) // 2, (thumb[1] - image.height) // 2))
        if item.get("is_medoid"):
            ImageDraw.Draw(tile).rectangle((0, 0, thumb[0] - 1, thumb[1] - 1), outline=(180, 60, 20), width=4)
        canvas.paste(tile, (x, y))
        caption = ("medoid: " if item.get("is_medoid") else "") + item["filename"]
        draw.text((x, y + thumb[1] + 4), caption, fill="black", font=label_font)
    canvas.save(dest, quality=90)


def save_contact_sheets(
    folder: Path,
    title_prefix: str,
    filenames: list[str],
    paths: dict[str, str],
    labels: np.ndarray,
    medoids: dict[int, int],
    output_dir: Path,
) -> list[str]:
    written = []
    cluster_ids = sorted(set(int(v) for v in labels if int(v) >= 0))
    groups = cluster_ids + ([-1] if np.any(labels < 0) else [])
    for cluster_id in groups:
        members = [int(i) for i in np.flatnonzero(labels == cluster_id)]
        if cluster_id < 0:
            ordered = members
            name = "noise"
            title = f"{title_prefix} noise ({len(ordered)} images, unassigned)"
        else:
            medoid = medoids[cluster_id]
            ordered = [medoid] + [i for i in members if i != medoid]
            name = f"cluster_{cluster_id:02d}"
            title = (
                f"{title_prefix} cluster {cluster_id} "
                f"({len(ordered)} images). Medoid outlined. Not a fracture class."
            )
        items = [
            {
                "path": paths[filenames[index]],
                "filename": filenames[index],
                "is_medoid": cluster_id >= 0 and index == medoids[cluster_id],
            }
            for index in ordered
        ]
        dest = folder / f"{name}.jpg"
        contact_sheet(items, dest, title)
        written.append(str(dest.relative_to(output_dir)))
    return written


def cluster_sizes(labels: np.ndarray, drop_noise: bool = False) -> dict[str, int]:
    ids = sorted(set(int(v) for v in labels))
    if drop_noise:
        ids = [cluster_id for cluster_id in ids if cluster_id >= 0]
    return {str(cluster_id): int(np.sum(labels == cluster_id)) for cluster_id in ids}


def save_cluster_views(
    output_dir: Path,
    sheet_name: str,
    title_prefix: str,
    filenames: list[str],
    paths: dict[str, str],
    normalized: np.ndarray,
    labels: np.ndarray,
    pca_xy: np.ndarray,
    umap_xy: np.ndarray,
    plot_stem: str,
    algorithm: str,
    parameter: str,
) -> dict:
    """Plots, contact sheets, and table rows for one clustering."""
    medoids = medoid_indices(normalized, labels)
    plots = output_dir / "plots"
    scatter(plots / f"pca_{plot_stem}.png", pca_xy, f"PCA coloured by {title_prefix}", labels)
    scatter(plots / f"umap_{plot_stem}.png", umap_xy, f"UMAP coloured by {title_prefix}", labels)
    sheets = save_contact_sheets(
        output_dir / "contact_sheets" / sheet_name,
        title_prefix,
        filenames,
        paths,
        labels,
        medoids,
        output_dir,
    )
    image_folders = copy_cluster_images(output_dir, sheet_name, filenames, paths, labels)
    assignments, medoid_table = assignment_rows(
        filenames, normalized, labels, algorithm, parameter, medoids
    )
    return {
        "assignments": assignments,
        "medoids": medoid_table,
        "sheets": sheets,
        "image_folders": image_folders,
        "labels": labels,
    }


def write_summary(output_dir: Path, summary: dict) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        **summary,
        "disclaimer": DISCLAIMER,
        "plots": sorted(path.name for path in (output_dir / "plots").glob("*.png")),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved experiment 2 outputs to {output_dir}", flush=True)
    return summary


def prepare_output(output_dir: Path = EXPERIMENT_2) -> tuple[Path, Path]:
    plots = output_dir / "plots"
    sheets = output_dir / "contact_sheets"
    plots.mkdir(parents=True, exist_ok=True)
    sheets.mkdir(parents=True, exist_ok=True)
    return plots, sheets
