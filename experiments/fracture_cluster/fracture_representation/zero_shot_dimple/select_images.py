"""Select 10–15 representative parent SEM images (not crops-as-independent)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def _filename_from_archive(archive_path: str) -> str:
    return Path(str(archive_path).replace("\\", "/")).name


def load_joined_manifest(
    label_csv: Path,
    metadata_csv: Path,
    images_dir: Path,
) -> list[dict]:
    """Join preliminary labels with metadata; resolve local image paths."""
    images_dir = Path(images_dir)
    meta_by_name: dict[str, dict] = {}
    with Path(metadata_csv).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            meta_by_name[row["filename"].strip()] = row

    rows: list[dict] = []
    with Path(label_csv).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            filename = _filename_from_archive(row["original_archive_path"])
            local = images_dir / filename
            if not local.is_file():
                continue
            meta = meta_by_name.get(filename, {})
            scale_um = meta.get("scale_um")
            try:
                scale_um_f = float(scale_um) if scale_um not in (None, "") else None
            except ValueError:
                scale_um_f = None
            dimple = float(row.get("dimple_visible", 0) or 0)
            facets = float(row.get("facets_visible", 0) or 0)
            tear = float(row.get("tearing_ridges_visible", 0) or 0)
            rows.append(
                {
                    "sample_id": row["sample_id"].strip(),
                    "filename": filename,
                    "image_path": str(local),
                    "condition": meta.get("condition"),
                    "mag_folder": meta.get("mag_folder"),
                    "scale_folder": meta.get("scale_folder"),
                    "scale_um": scale_um_f,
                    "status": meta.get("status"),
                    "dimple_visible": dimple,
                    "facets_visible": facets,
                    "tearing_ridges_visible": tear,
                    "confidence": row.get("confidence", ""),
                    "dominant_morphology": row.get("dominant_morphology", ""),
                    "included_in_40": row.get("included_in_40", "0"),
                }
            )
    return rows


def _scale_bucket(scale_um: float | None) -> str:
    if scale_um is None:
        return "unknown"
    if scale_um <= 15:
        return "fine_10um"
    if scale_um <= 35:
        return "mid_20-30um"
    if scale_um <= 60:
        return "mid_40-50um"
    if scale_um <= 150:
        return "coarse_100um"
    return "very_coarse_200um+"


def _morph_bucket(row: dict) -> str:
    d, f, t = row["dimple_visible"], row["facets_visible"], row["tearing_ridges_visible"]
    if d >= 1.0 and f < 1.0 and row.get("confidence") == "high":
        return "dimple_rich"
    if d >= 1.0 and (f >= 1.0 or t >= 1.0):
        return "mixed"
    if d < 1.0:
        return "low_dimple"
    return "dimple_other"


def select_representative_parents(
    joined: list[dict],
    n: int = 12,
    seed: int = 42,
) -> list[dict]:
    """Diverse parents across morphology and physical scale; one row per parent image."""
    rng = np.random.default_rng(seed)
    # Prefer included status when available
    pool = [r for r in joined if r.get("status") in (None, "", "included") or r.get("status") == "included"]
    if len(pool) < n:
        pool = list(joined)

    for r in pool:
        r["scale_bucket"] = _scale_bucket(r.get("scale_um"))
        r["morph_bucket"] = _morph_bucket(r)

    selected: list[dict] = []
    used_names: set[str] = set()

    def _take(candidates: list[dict], k: int) -> None:
        nonlocal selected
        cands = [c for c in candidates if c["filename"] not in used_names]
        if not cands:
            return
        rng.shuffle(cands)
        for c in cands[:k]:
            selected.append(c)
            used_names.add(c["filename"])

    # Quotas: morph diversity then scale fill
    _take([r for r in pool if r["morph_bucket"] == "dimple_rich"], 4)
    _take([r for r in pool if r["morph_bucket"] == "mixed"], 4)
    _take([r for r in pool if r["morph_bucket"] == "low_dimple"], 3)

    # Ensure scale coverage
    for bucket in ("fine_10um", "mid_20-30um", "mid_40-50um", "coarse_100um", "very_coarse_200um+"):
        if any(s["scale_bucket"] == bucket for s in selected):
            continue
        _take([r for r in pool if r["scale_bucket"] == bucket], 1)

    # Fill to n
    remaining = [r for r in pool if r["filename"] not in used_names]
    rng.shuffle(remaining)
    for r in remaining:
        if len(selected) >= n:
            break
        selected.append(r)
        used_names.add(r["filename"])

    selected = selected[:n]
    selected.sort(key=lambda r: (r["morph_bucket"], r.get("scale_um") or 0, r["filename"]))
    return selected


def write_selection_csv(rows: list[dict], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "sample_id",
        "filename",
        "image_path",
        "condition",
        "mag_folder",
        "scale_folder",
        "scale_um",
        "scale_bucket",
        "morph_bucket",
        "dimple_visible",
        "facets_visible",
        "tearing_ridges_visible",
        "confidence",
        "dominant_morphology",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path
