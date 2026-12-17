"""SEM banner removal and non-overlapping 224×224 patch extraction."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def detect_dark_banner_top(
    image: Image.Image,
    dark_frac_threshold: float = 0.35,
) -> int | None:
    """Return y-index where a dark bottom databar begins, else None.

    Adapted from the existing gnn_morphology dark-row heuristic. Configurable.
    Existing MIL patching did not remove banners; this experiment makes cropping
    explicit and configurable.
    """
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    h = gray.shape[0]
    frac = (gray < 50).mean(axis=1)
    y = h - 1
    while y > h // 2 and frac[y] > dark_frac_threshold:
        y -= 1
    top = y + 1
    if h - top < 40:
        return None
    if frac[top:].mean() < 0.5:
        return None
    return int(top)


def remove_sem_banner(
    image: Image.Image,
    mode: str = "fixed_bottom_px",
    banner_bottom_px: int = 96,
    dark_frac_threshold: float = 0.35,
) -> tuple[Image.Image, dict]:
    """Crop instrument/scale-bar region from an SEM micrograph.

    mode:
      - fixed_bottom_px: drop the bottom N pixels (default; explicit, reproducible)
      - detect_dark_band: dark-row heuristic
      - none: keep full image
    """
    width, height = image.size
    info = {
        "mode": mode,
        "original_width": width,
        "original_height": height,
        "banner_bottom_px_requested": banner_bottom_px,
        "crop_box": None,
    }
    if mode == "none":
        info["usable_height"] = height
        return image, info

    if mode == "fixed_bottom_px":
        cut = max(0, min(int(banner_bottom_px), height - 1))
        y1 = height - cut
        box = (0, 0, width, y1)
        cropped = image.crop(box)
        info.update({"crop_box": box, "usable_height": y1, "banner_removed_px": cut})
        return cropped, info

    if mode == "detect_dark_band":
        top = detect_dark_banner_top(image, dark_frac_threshold=dark_frac_threshold)
        if top is None:
            info.update(
                {
                    "usable_height": height,
                    "banner_detected": False,
                    "fallback": "no_crop",
                }
            )
            return image, info
        box = (0, 0, width, top)
        cropped = image.crop(box)
        info.update(
            {
                "crop_box": box,
                "usable_height": top,
                "banner_detected": True,
                "banner_top": top,
                "banner_removed_px": height - top,
            }
        )
        return cropped, info

    raise ValueError(f"Unknown banner mode: {mode}")


def extract_sem_patches(
    image: Image.Image,
    patch_size: int = 224,
    parent_image: str = "",
) -> list[dict]:
    """Non-overlapping patch_size×patch_size tiles. Incomplete tiles are discarded.

    Does not resize the original micrograph to patch_size.
    """
    width, height = image.size
    records: list[dict] = []
    row = 0
    y = 0
    while y + patch_size <= height:
        col = 0
        x = 0
        while x + patch_size <= width:
            box = (x, y, x + patch_size, y + patch_size)
            patch = image.crop(box)
            records.append(
                {
                    "parent_image": parent_image,
                    "row": row,
                    "col": col,
                    "x0": x,
                    "y0": y,
                    "x1": x + patch_size,
                    "y1": y + patch_size,
                    "width": patch_size,
                    "height": patch_size,
                    "patch": patch,
                }
            )
            col += 1
            x += patch_size
        row += 1
        y += patch_size
    return records


def build_patch_manifest_for_images(
    image_paths: list[Path],
    output_dir: Path,
    patch_size: int = 224,
    banner_mode: str = "fixed_bottom_px",
    banner_bottom_px: int = 96,
    dark_frac_threshold: float = 0.35,
    save_patches: bool = False,
) -> dict:
    """Create image→patch coordinate manifest. Optionally save patch JPEGs.

    By default only the manifest is written (RAM-conscious). Patch pixels are
    discarded after recording coordinates unless save_patches=True.
    """
    output_dir = Path(output_dir)
    patch_dir = output_dir / "cache" / "patches"
    if save_patches:
        patch_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []
    preprocess_rows: list[dict] = []
    for image_path in image_paths:
        image_path = Path(image_path)
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            cropped, crop_info = remove_sem_banner(
                image,
                mode=banner_mode,
                banner_bottom_px=banner_bottom_px,
                dark_frac_threshold=dark_frac_threshold,
            )
            patches = extract_sem_patches(
                cropped, patch_size=patch_size, parent_image=image_path.name
            )
        preprocess_rows.append(
            {
                "filename": image_path.name,
                **{k: v for k, v in crop_info.items() if k != "crop_box"},
                "crop_box": json.dumps(crop_info.get("crop_box")),
                "n_patches": len(patches),
            }
        )
        if not patches:
            raise RuntimeError(
                f"No {patch_size}x{patch_size} patches for {image_path.name} "
                f"after banner crop (usable={crop_info.get('usable_height')})"
            )
        for patch_rec in patches:
            patch_img = patch_rec.pop("patch")
            stem = image_path.stem
            patch_name = f"{stem}__r{patch_rec['row']}_c{patch_rec['col']}.jpg"
            if save_patches:
                dest = patch_dir / patch_name
                patch_img.save(dest, quality=95)
                patch_rec["patch_path"] = str(dest)
            else:
                patch_rec["patch_path"] = ""
            patch_rec["patch_filename"] = patch_name
            patch_rec["filename"] = image_path.name
            patch_rec["image_path"] = str(image_path)
            manifest.append(patch_rec)
            del patch_img

    meta_dir = output_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = meta_dir / "image_to_patch_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)

    pre_path = meta_dir / "banner_crop_report.csv"
    with pre_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(preprocess_rows[0].keys()))
        writer.writeheader()
        writer.writerows(preprocess_rows)

    config = {
        "patch_size": patch_size,
        "banner_mode": banner_mode,
        "banner_bottom_px": banner_bottom_px,
        "dark_frac_threshold": dark_frac_threshold,
        "incomplete_patches": "discarded",
        "resize_original_to_224": False,
        "n_images": len(image_paths),
        "n_patches": len(manifest),
        "save_patches": save_patches,
        "manifest_csv": str(manifest_path),
        "banner_report_csv": str(pre_path),
    }
    (meta_dir / "preprocessing_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    return {
        "manifest": manifest,
        "manifest_csv": str(manifest_path),
        "preprocessing_config": config,
        "n_images": len(image_paths),
        "n_patches": len(manifest),
    }


def iter_image_patches(
    image_path: Path,
    patch_size: int = 224,
    banner_mode: str = "fixed_bottom_px",
    banner_bottom_px: int = 96,
    dark_frac_threshold: float = 0.35,
):
    """Yield (patch_pil, coordinate_dict) without keeping all patches in RAM."""
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        cropped, crop_info = remove_sem_banner(
            image,
            mode=banner_mode,
            banner_bottom_px=banner_bottom_px,
            dark_frac_threshold=dark_frac_threshold,
        )
        patches = extract_sem_patches(
            cropped, patch_size=patch_size, parent_image=Path(image_path).name
        )
    for rec in patches:
        patch = rec.pop("patch")
        rec["banner_info"] = crop_info
        yield patch, rec
