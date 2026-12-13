"""Visual contact sheets grouped by condition and scale."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .utils import ensure_dir


def _thumb(path: Path, size: int = 160) -> Image.Image:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
        canvas = Image.new("RGB", (size, size), (30, 30, 30))
        ox = (size - im.width) // 2
        oy = (size - im.height) // 2
        canvas.paste(im, (ox, oy))
        return canvas


def make_contact_sheets(
    rows: list[dict[str, Any]],
    out_dir: Path,
    max_per_sheet: int = 48,
    thumb: int = 140,
) -> list[Path]:
    out_dir = ensure_dir(Path(out_dir))
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("corrupt"):
            continue
        cond = row.get("condition") or "unclassified"
        scale = row.get("comparable_scale_key") or row.get("magnification") or "unknown_scale"
        groups[(str(cond), str(scale))].append(row)

    written: list[Path] = []
    cols = 8
    for (cond, scale), members in sorted(groups.items()):
        for page, start in enumerate(range(0, len(members), max_per_sheet), start=1):
            chunk = members[start : start + max_per_sheet]
            rows_n = (len(chunk) + cols - 1) // cols
            header = 36
            sheet = Image.new(
                "RGB",
                (cols * thumb, header + rows_n * (thumb + 18)),
                (18, 18, 18),
            )
            draw = ImageDraw.Draw(sheet)
            title = f"{cond} | scale={scale} | n={len(members)} | page={page}"
            draw.text((8, 10), title, fill=(230, 230, 230))
            for i, row in enumerate(chunk):
                r, c = divmod(i, cols)
                x = c * thumb
                y = header + r * (thumb + 18)
                try:
                    t = _thumb(Path(row["source_path"]), size=thumb)
                    sheet.paste(t, (x, y))
                except Exception:  # noqa: BLE001
                    draw.rectangle([x, y, x + thumb, y + thumb], fill=(80, 20, 20))
                label = str(row.get("filename", ""))[:22]
                draw.text((x + 2, y + thumb + 2), label, fill=(180, 180, 180))
            safe_scale = str(scale).replace("/", "_").replace("\\", "_").replace(":", "_")
            out = out_dir / f"contact_{cond}_{safe_scale}_p{page}.jpg"
            sheet.save(out, quality=90)
            written.append(out)
    return written
