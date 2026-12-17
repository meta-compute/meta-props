"""Dataset discovery and multi-label annotation loading (all-198 preliminary)."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

# Preliminary all-198 CSV (primary for this benchmark)
PRELIM_VISIBILITY_COLUMNS = (
    "dimple_visible",
    "facets_visible",
    "intergranular_evidence",
    "tearing_ridges_visible",
)
LABEL_NAMES = ("dimple", "faceted", "intergranular", "tear")
PRELIM_CSV_TO_INTERNAL = dict(zip(PRELIM_VISIBILITY_COLUMNS, LABEL_NAMES))

# Legacy 43-label CSV (kept only for optional fallback)
LEGACY_CSV_LABEL_COLUMNS = ("dimple", "faceted", "inter-granular", "tear")
LEGACY_CSV_TO_INTERNAL = dict(zip(LEGACY_CSV_LABEL_COLUMNS, LABEL_NAMES))


@dataclass(frozen=True)
class LabelledImage:
    image_id: str
    filename: str
    parent_image: str
    image_path: Path
    labels: dict[str, int]
    included_in_40: bool = False
    included_in_120: bool = False


def _require_binary(value: object, sample_id: str, column: str) -> int:
    raw = str(value).strip()
    if raw == "":
        raise ValueError(
            f"{sample_id}: missing value in column {column!r}. "
            "Refusing to convert missing labels to 0."
        )
    if raw in {"1", "1.0"}:
        return 1
    if raw in {"0", "0.0"}:
        return 0
    raise ValueError(f"{sample_id}: {column}={value!r} is not a binary 0/1 label")


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in {"1", "1.0", "true", "yes", "y"}


def _filename_from_archive(path_value: str) -> str:
    return Path(str(path_value).replace("\\", "/")).name


def list_jom_images(images_dir: Path, metadata_csv: Path | None = None) -> list[Path]:
    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(images_dir)
    if metadata_csv is not None and Path(metadata_csv).is_file():
        with Path(metadata_csv).open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        names = [(row.get("filename") or "").strip() for row in rows]
        names = [n for n in names if n]
        paths, missing = [], []
        for name in names:
            path = images_dir / name
            if path.is_file():
                paths.append(path)
            else:
                missing.append(name)
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} metadata images missing under {images_dir}: "
                + ", ".join(missing[:8])
            )
        return paths
    return sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))


def load_all198_preliminary_labels(
    annotation_csv: Path,
    images_dir: Path,
    expected_count: int = 198,
) -> dict:
    """Load all-198 multi-label visibility annotations. Does not modify the CSV."""
    annotation_csv = Path(annotation_csv)
    images_dir = Path(images_dir)
    if not annotation_csv.is_file():
        raise FileNotFoundError(annotation_csv)

    with annotation_csv.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No header in {annotation_csv}")
        required = {
            "sample_id",
            "original_archive_path",
            "included_in_40",
            *PRELIM_VISIBILITY_COLUMNS,
        }
        missing_cols = sorted(required - set(reader.fieldnames))
        if missing_cols:
            raise ValueError(f"Annotation CSV missing columns: {missing_cols}")
        raw_rows = list(reader)

    if len(raw_rows) != expected_count:
        raise ValueError(f"Expected {expected_count} rows, found {len(raw_rows)}")

    records: list[LabelledImage] = []
    seen_ids: set[str] = set()
    seen_files: set[str] = set()

    for row in raw_rows:
        sample_id = row["sample_id"].strip()
        filename = _filename_from_archive(row["original_archive_path"])
        if not sample_id:
            raise ValueError("Blank sample_id")
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id: {sample_id}")
        if filename in seen_files:
            raise ValueError(f"Duplicate filename: {filename}")
        image_path = images_dir / filename
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found for {sample_id}: {image_path}")
        labels = {
            PRELIM_CSV_TO_INTERNAL[col]: _require_binary(row[col], sample_id, col)
            for col in PRELIM_VISIBILITY_COLUMNS
        }
        seen_ids.add(sample_id)
        seen_files.add(filename)
        records.append(
            LabelledImage(
                image_id=sample_id,
                filename=filename,
                parent_image=filename,
                image_path=image_path,
                labels=labels,
                included_in_40=_truthy(row.get("included_in_40", 0)),
                included_in_120=_truthy(row.get("included_in_120", 0)),
            )
        )

    n40 = sum(1 for r in records if r.included_in_40)
    label_counts = {
        name: {
            "positive": int(sum(r.labels[name] == 1 for r in records)),
            "negative": int(sum(r.labels[name] == 0 for r in records)),
        }
        for name in LABEL_NAMES
    }
    return {
        "records": records,
        "n_labelled": len(records),
        "n_included_in_40": n40,
        "label_names": list(LABEL_NAMES),
        "csv_label_columns": list(PRELIM_VISIBILITY_COLUMNS),
        "label_counts": label_counts,
        "mutually_exclusive": False,
        "annotation_csv": str(annotation_csv),
        "annotation_source": "JOM_all_198_preliminary_morphology_annotations.csv",
        "missing_values_converted_to_zero": False,
        "note": (
            "All 198 images used for embeddings, Barlow, CORAL, and supervised 8:1:1. "
            "Prototype experiment uses included_in_40 subset only (for support)."
        ),
    }


def load_morphology_labels(label_csv: Path, images_dir: Path) -> dict:
    """Backward-compatible loader: auto-detect preliminary-198 vs legacy-43 schema."""
    label_csv = Path(label_csv)
    with label_csv.open(newline="", encoding="utf-8-sig") as handle:
        fieldnames = csv.DictReader(handle).fieldnames or []
    if "dimple_visible" in fieldnames and "sample_id" in fieldnames:
        return load_all198_preliminary_labels(label_csv, images_dir)
    # Legacy 43-column schema
    return _load_legacy_43(label_csv, images_dir)


def _load_legacy_43(label_csv: Path, images_dir: Path) -> dict:
    images_dir = Path(images_dir)
    with Path(label_csv).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        raw_rows = list(reader)
    records: list[LabelledImage] = []
    for row in raw_rows:
        image_id = str(row["image_id"]).strip()
        filename = str(row["filename"]).strip()
        labels = {
            LEGACY_CSV_TO_INTERNAL[col]: _require_binary(row[col], image_id, col)
            for col in LEGACY_CSV_LABEL_COLUMNS
        }
        records.append(
            LabelledImage(
                image_id=image_id,
                filename=filename,
                parent_image=str(row.get("parent_image") or filename).strip(),
                image_path=images_dir / filename,
                labels=labels,
                included_in_40=False,
            )
        )
    label_counts = {
        name: {
            "positive": int(sum(r.labels[name] == 1 for r in records)),
            "negative": int(sum(r.labels[name] == 0 for r in records)),
        }
        for name in LABEL_NAMES
    }
    return {
        "records": records,
        "n_labelled": len(records),
        "n_included_in_40": 0,
        "label_names": list(LABEL_NAMES),
        "csv_label_columns": list(LEGACY_CSV_LABEL_COLUMNS),
        "label_counts": label_counts,
        "mutually_exclusive": False,
        "annotation_csv": str(label_csv),
        "annotation_source": "legacy_morphology_labels_43",
        "missing_values_converted_to_zero": False,
    }


def build_dataset_inventory(
    images_dir: Path,
    metadata_csv: Path,
    labelled_records: list[LabelledImage],
    output_dir: Path,
) -> dict:
    all_paths = list_jom_images(images_dir, metadata_csv)
    labelled_names = {r.filename for r in labelled_records}
    in40 = {r.filename for r in labelled_records if r.included_in_40}
    rows = []
    for path in all_paths:
        rows.append(
            {
                "filename": path.name,
                "path": str(path),
                "labelled": int(path.name in labelled_names),
                "included_in_40": int(path.name in in40),
            }
        )
    inv_path = Path(output_dir) / "metadata" / "dataset_inventory.csv"
    inv_path.parent.mkdir(parents=True, exist_ok=True)
    with inv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["filename", "path", "labelled", "included_in_40"]
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "n_original_images": len(all_paths),
        "n_labelled": len(labelled_records),
        "n_included_in_40": len(in40),
        "inventory_csv": str(inv_path),
        "label_names": list(LABEL_NAMES),
        "protocol": (
            "Embeddings + Barlow + supervised MLP/CORAL: all labelled images (198). "
            "Prototype support: included_in_40 only. Fixed 8:1:1 train/val/test."
        ),
    }
    (Path(output_dir) / "metadata" / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def label_matrix(records: list[LabelledImage]) -> list[list[int]]:
    return [[r.labels[name] for name in LABEL_NAMES] for r in records]


def write_annotation_summary(report: dict, output_dir: Path) -> Path:
    path = Path(output_dir) / "metadata" / "annotation_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in report.items() if k != "records"}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
