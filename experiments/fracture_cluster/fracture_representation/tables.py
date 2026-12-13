"""CSV writers shared by both experiments."""

from __future__ import annotations

import csv
from pathlib import Path


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_log(path: Path, rows: list[dict]) -> None:
    """Same as write_rows, but an empty log still has a header."""
    if rows:
        write_rows(path, rows)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("filename,reason\n", encoding="utf-8")
