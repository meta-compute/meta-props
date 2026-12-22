"""Overlays, individual mask grids, and contact sheets for visual validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _rng_colors(n: int, seed: int = 0) -> list[tuple[int, int, int]]:
    rng = np.random.default_rng(seed)
    return [tuple(int(c) for c in rng.integers(40, 255, size=3)) for _ in range(n)]


def overlay_masks(
    image_rgb: np.ndarray,
    masks: list[dict],
    alpha: float = 0.45,
) -> Image.Image:
    base = image_rgb.astype(np.float32).copy()
    colors = _rng_colors(len(masks), seed=1)
    for m, color in zip(masks, colors):
        seg = m["segmentation"]
        for c in range(3):
            channel = base[:, :, c]
            channel[seg] = (1 - alpha) * channel[seg] + alpha * color[c]
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))


def save_individual_montage(
    image_rgb: np.ndarray,
    masks: list[dict],
    out_path: Path,
    max_show: int = 36,
) -> Path:
    """Grid of cropped mask regions for quick inspection of merge/split failures."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    show = sorted(masks, key=lambda m: m["area_px"], reverse=True)[:max_show]
    if not show:
        Image.new("RGB", (256, 64), (30, 30, 30)).save(out_path)
        return out_path

    cell = 128
    cols = 6
    rows = int(np.ceil(len(show) / cols))
    canvas = Image.new("RGB", (cols * cell, rows * cell), (20, 20, 20))
    for i, m in enumerate(show):
        seg = m["segmentation"]
        ys, xs = np.where(seg)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = image_rgb[y0:y1, x0:x1].copy()
        mask_c = seg[y0:y1, x0:x1]
        # tint mask region
        tint = crop.astype(np.float32)
        tint[mask_c] = 0.5 * tint[mask_c] + 0.5 * np.array([0, 255, 80], dtype=np.float32)
        tile = Image.fromarray(np.clip(tint, 0, 255).astype(np.uint8)).resize(
            (cell - 4, cell - 4), Image.BILINEAR
        )
        r, c = divmod(i, cols)
        canvas.paste(tile, (c * cell + 2, r * cell + 2))
    canvas.save(out_path)
    return out_path


def annotate_panel(
    image: Image.Image,
    lines: list[str],
) -> Image.Image:
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    y = 8
    for line in lines:
        draw.rectangle([6, y - 2, 6 + 8 * len(line), y + 14], fill=(0, 0, 0))
        draw.text((8, y), line, fill=(255, 255, 0))
        y += 16
    return img


def build_contact_sheet(
    panels: list[Image.Image],
    out_path: Path,
    thumb_w: int = 480,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not panels:
        Image.new("RGB", (thumb_w, 120), (0, 0, 0)).save(out_path)
        return out_path
    thumbs = []
    for p in panels:
        w, h = p.size
        nh = int(h * thumb_w / max(w, 1))
        thumbs.append(p.resize((thumb_w, nh), Image.BILINEAR))
    width = thumb_w * 2
    # pairs of original | overlay when even
    rows_img = []
    i = 0
    while i < len(thumbs):
        left = thumbs[i]
        right = thumbs[i + 1] if i + 1 < len(thumbs) else Image.new("RGB", left.size, (0, 0, 0))
        # match heights
        h = max(left.size[1], right.size[1])
        row = Image.new("RGB", (width, h), (0, 0, 0))
        row.paste(left, (0, 0))
        row.paste(right, (thumb_w, 0))
        rows_img.append(row)
        i += 2
    total_h = sum(r.size[1] for r in rows_img)
    sheet = Image.new("RGB", (width, total_h), (0, 0, 0))
    y = 0
    for r in rows_img:
        sheet.paste(r, (0, y))
        y += r.size[1]
    sheet.save(out_path)
    return out_path


def save_binary_mask_stack(masks: list[dict], out_path: Path) -> Path:
    """Save NxHxW bool masks for offline inspection (compressed npz)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not masks:
        np.savez_compressed(out_path, masks=np.zeros((0, 1, 1), dtype=bool), areas=np.array([]))
        return out_path
    stack = np.stack([m["segmentation"] for m in masks], axis=0)
    areas = np.array([m["area_px"] for m in masks], dtype=np.int64)
    np.savez_compressed(out_path, masks=stack, areas=areas)
    return out_path
