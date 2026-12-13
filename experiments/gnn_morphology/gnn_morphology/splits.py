"""Train/val/test splits with near-duplicate grouping."""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .conditions import CONDITION_ORDER
from .utils import ensure_dir, write_csv, write_json


def _load_near_dup_groups(duplicate_csv: Path | None) -> dict[str, str]:
    """Map filename -> group_id for near/exact duplicates."""
    mapping: dict[str, str] = {}
    if duplicate_csv is None or not Path(duplicate_csv).exists():
        return mapping
    with Path(duplicate_csv).open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mapping[row["filename"]] = row["group_id"]
    return mapping


def make_splits(
    graphs_index_csv: Path,
    out_dir: Path,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    duplicate_csv: Path | None = None,
) -> dict[str, Any]:
    out_dir = ensure_dir(Path(out_dir))
    rows = list(csv.DictReader(Path(graphs_index_csv).open(encoding="utf-8")))
    dup_map = _load_near_dup_groups(duplicate_csv)

    # Group by near-dup group if present, else by image_id (each image its own group)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        gid = dup_map.get(Path(row["source_path"]).name) or f"solo_{row['image_id']}"
        groups[gid].append(row)

    # Assign each group a condition for stratification (majority label in group)
    group_items = []
    for gid, members in groups.items():
        counts = defaultdict(int)
        for m in members:
            counts[m["condition"]] += 1
        cond = max(counts.items(), key=lambda kv: kv[1])[0]
        group_items.append({"group_id": gid, "condition": cond, "members": members})

    rng = random.Random(seed)
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in group_items:
        by_cond[item["condition"]].append(item)

    split_assign: dict[str, str] = {}
    for cond in CONDITION_ORDER:
        items = by_cond.get(cond, [])
        rng.shuffle(items)
        n = len(items)
        n_train = max(1, int(round(n * ratios[0]))) if n else 0
        n_val = max(0, int(round(n * ratios[1]))) if n > 2 else (1 if n > 1 else 0)
        # ensure at least one test if possible
        if n - n_train - n_val <= 0 and n > n_train:
            n_val = max(0, n - n_train - 1)
        n_test = n - n_train - n_val
        ordered = (
            [("train", x) for x in items[:n_train]]
            + [("val", x) for x in items[n_train : n_train + n_val]]
            + [("test", x) for x in items[n_train + n_val :]]
        )
        for split_name, item in ordered:
            for m in item["members"]:
                split_assign[m["image_id"]] = split_name

    out_rows = []
    for row in rows:
        out_rows.append(
            {
                **row,
                "split": split_assign[row["image_id"]],
                "split_group": dup_map.get(Path(row["source_path"]).name) or f"solo_{row['image_id']}",
            }
        )

    write_csv(out_dir / "splits.csv", out_rows)
    summary = {
        "ratios": list(ratios),
        "seed": seed,
        "counts": {
            split: {
                c: sum(1 for r in out_rows if r["split"] == split and r["condition"] == c)
                for c in CONDITION_ORDER
            }
            for split in ("train", "val", "test")
        },
        "notes": [
            "Near-duplicate images share a split group and never cross splits.",
            "Specimen IDs unavailable; splits are exploratory and condition-stratified only.",
        ],
    }
    write_json(out_dir / "splits_meta.json", summary)
    return summary
