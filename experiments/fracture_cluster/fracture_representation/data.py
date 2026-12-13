"""Match metadata.csv filenames to original images. One row, one file."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from fracture_representation.config import IMAGES_DIR, METADATA_CSV


@dataclass(frozen=True)
class ImageRecord:
    filename: str
    image_path: Path
    metadata_row: int
    metadata: dict[str, str]


def load_inventory(
    metadata_csv: Path = METADATA_CSV,
    images_dir: Path = IMAGES_DIR,
) -> tuple[list[ImageRecord], list[dict], list[dict], list[str]]:
    """Match metadata filenames to images/. Do not follow the metadata path column."""
    records: list[ImageRecord] = []
    duplicates: list[dict] = []
    missing: list[dict] = []
    seen: dict[str, int] = {}

    with metadata_csv.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No header in {metadata_csv}")
        if "filename" not in reader.fieldnames:
            raise ValueError("metadata.csv has no filename column")

        for row_index, row in enumerate(reader):
            filename = (row.get("filename") or "").strip()
            metadata = {col: (row.get(col) or "") for col in reader.fieldnames}
            if not filename:
                missing.append(
                    {"metadata_row": row_index, "filename": "", "reason": "blank_filename"}
                )
                continue
            if filename in seen:
                duplicates.append(
                    {
                        "metadata_row": row_index,
                        "filename": filename,
                        "first_metadata_row": seen[filename],
                        "reason": "duplicate_filename_skipped",
                    }
                )
                continue
            image_path = images_dir / filename
            if not image_path.is_file():
                missing.append(
                    {
                        "metadata_row": row_index,
                        "filename": filename,
                        "reason": "file_not_in_images",
                    }
                )
                continue
            seen[filename] = row_index
            records.append(
                ImageRecord(
                    filename=filename,
                    image_path=image_path,
                    metadata_row=row_index,
                    metadata=metadata,
                )
            )

    listed = set(seen)
    unlisted = sorted(
        path.name
        for path in images_dir.iterdir()
        if path.is_file() and path.name not in listed and not path.name.startswith(".")
    )
    return records, duplicates, missing, unlisted
