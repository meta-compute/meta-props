"""Prepare the selected experimental dataset without modifying originals."""

from __future__ import annotations

import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from .conditions import CONDITION_ORDER
from .utils import ensure_dir, write_csv, write_json


def _hamming_hex(a: str, b: str) -> int:
    return int(a, 16) ^ int(b, 16)


def _popcount(x: int) -> int:
    return bin(x).count("1")


def find_duplicate_groups(
    rows: list[dict[str, Any]], near_max_distance: int = 5
) -> list[dict[str, Any]]:
    by_sha: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("sha1"):
            by_sha[row["sha1"]].append(row)

    groups = []
    gid = 0
    for sha, members in by_sha.items():
        if len(members) > 1:
            gid += 1
            groups.append(
                {
                    "group_id": f"exact_{gid}",
                    "type": "exact_sha1",
                    "key": sha,
                    "members": [m["filename"] for m in members],
                    "n": len(members),
                }
            )

    # Near-duplicates via aHash among remaining unique sha1 representatives
    reps = []
    seen_sha = set()
    for row in rows:
        sha = row.get("sha1")
        if not sha or sha in seen_sha:
            continue
        seen_sha.add(sha)
        if row.get("ahash"):
            reps.append(row)

    used = set()
    for i, a in enumerate(reps):
        if a["filename"] in used:
            continue
        cluster = [a]
        for b in reps[i + 1 :]:
            if b["filename"] in used:
                continue
            dist = _popcount(_hamming_hex(a["ahash"], b["ahash"]))
            if dist <= near_max_distance and a.get("sha1") != b.get("sha1"):
                cluster.append(b)
        if len(cluster) > 1:
            gid += 1
            for m in cluster:
                used.add(m["filename"])
            groups.append(
                {
                    "group_id": f"near_{gid}",
                    "type": "near_ahash",
                    "key": ",".join(sorted(m["ahash"] for m in cluster)),
                    "members": [m["filename"] for m in cluster],
                    "n": len(cluster),
                }
            )
    return groups


def materialize_selected_dataset(
    selected_rows: list[dict[str, Any]],
    processed_dir: Path,
    copy_mode: str = "symlink_or_copy",
) -> list[dict[str, Any]]:
    processed_dir = ensure_dir(Path(processed_dir))
    for cond in CONDITION_ORDER:
        ensure_dir(processed_dir / cond)

    out_rows = []
    for row in selected_rows:
        cond = row["condition"]
        src = Path(row["source_path"])
        dst = processed_dir / cond / src.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        linked = False
        if copy_mode in {"symlink_or_copy", "symlink"}:
            try:
                dst.symlink_to(src.resolve())
                linked = True
                link_type = "symlink"
            except OSError:
                linked = False
        if not linked:
            shutil.copy2(src, dst)
            link_type = "copy"
        out = dict(row)
        out["processed_path"] = str(dst.resolve())
        out["processed_link_type"] = link_type
        out_rows.append(out)
    return out_rows


def write_duplicate_reports(groups: list[dict[str, Any]], audit_dir: Path) -> Path:
    rows = []
    for g in groups:
        for member in g["members"]:
            rows.append(
                {
                    "group_id": g["group_id"],
                    "type": g["type"],
                    "filename": member,
                    "group_size": g["n"],
                    "key": g["key"],
                }
            )
    path = Path(audit_dir) / "duplicate_groups.csv"
    write_csv(path, rows)
    write_json(Path(audit_dir) / "duplicate_groups.json", groups)
    return path
