"""Physical calibration: metadata scale_um is the *labeled bar length*, not µm/px."""

from __future__ import annotations

import numpy as np
from PIL import Image

from fracture_representation.four_way_benchmark.patches import remove_sem_banner


def measure_scale_bar_px(
    image: Image.Image,
    banner_bottom_px: int = 96,
) -> dict:
    """Heuristic: find a bright horizontal segment in the bottom databar.

    Returns confidence flag. Does **not** invent µm/px if detection is weak.
    """
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    band_h = max(20, min(int(banner_bottom_px), h // 3))
    band = rgb[h - band_h :, :, :]
    gray = band.mean(axis=2)
    # Bright rows in databar (text/bar)
    row_mean = gray.mean(axis=1)
    bright_rows = np.where(row_mean > np.percentile(row_mean, 60))[0]
    if len(bright_rows) == 0:
        return {
            "bar_length_px": None,
            "confidence": "failed",
            "reason": "no_bright_rows_in_banner",
            "banner_band_h": band_h,
        }

    # Use the brightest contiguous row strip
    y = int(bright_rows[len(bright_rows) // 2])
    profile = gray[y, :]
    thr = float(np.percentile(profile, 75))
    mask = profile >= thr
    # Longest True run
    best_len, cur, start = 0, 0, 0
    best_start = 0
    for i, v in enumerate(mask):
        if v:
            if cur == 0:
                start = i
            cur += 1
            if cur > best_len:
                best_len = cur
                best_start = start
        else:
            cur = 0

    # Typical SEM bars are tens–hundreds of px; reject extremes
    if best_len < 20 or best_len > w * 0.85:
        return {
            "bar_length_px": int(best_len) if best_len else None,
            "confidence": "low",
            "reason": "bar_run_length_out_of_range",
            "banner_band_h": band_h,
            "bar_start_x": int(best_start),
        }

    return {
        "bar_length_px": int(best_len),
        "confidence": "medium",
        "reason": "longest_bright_run_in_banner",
        "banner_band_h": band_h,
        "bar_start_x": int(best_start),
        "bar_row_in_band": int(y),
    }


def resolve_calibration(
    image: Image.Image,
    scale_um_label: float | None,
    banner_bottom_px: int = 96,
) -> dict:
    """Combine metadata bar label (µm) with measured bar length (px).

    `scale_um` in the JOM manifest is the **scale-bar annotation value**
    (e.g. 50 for scale_50um), not micrometres per pixel.
    """
    info = {
        "scale_um_label": scale_um_label,
        "um_per_px": None,
        "calibration_usable": False,
        "calibration_note": "",
    }
    if scale_um_label is None or not np.isfinite(scale_um_label) or scale_um_label <= 0:
        info["calibration_note"] = "No scale_um label in metadata; pixel counts only."
        info["bar_measure"] = measure_scale_bar_px(image, banner_bottom_px)
        return info

    bar = measure_scale_bar_px(image, banner_bottom_px)
    info["bar_measure"] = bar
    if bar.get("confidence") not in ("medium", "high") or not bar.get("bar_length_px"):
        info["calibration_note"] = (
            f"scale_um_label={scale_um_label} present, but scale-bar pixel length "
            f"was not measured reliably ({bar.get('reason')}). Pixel counts only."
        )
        return info

    um_per_px = float(scale_um_label) / float(bar["bar_length_px"])
    # Sanity: SEM FOV typically tens–thousands of µm across image width
    w = image.size[0]
    fov_um = um_per_px * w
    if fov_um < 1.0 or fov_um > 5000.0:
        info["calibration_note"] = (
            f"Derived um_per_px={um_per_px:.6g} implies FOV≈{fov_um:.1f} µm — rejected as ambiguous."
        )
        info["um_per_px_rejected"] = um_per_px
        return info

    info["um_per_px"] = um_per_px
    info["calibration_usable"] = True
    info["fov_width_um"] = fov_um
    info["calibration_note"] = (
        f"um_per_px = scale_um_label ({scale_um_label}) / measured_bar_px "
        f"({bar['bar_length_px']}); confidence={bar['confidence']}."
    )
    return info


def analysed_area(
    image_wh: tuple[int, int],
    banner_info: dict,
    um_per_px: float | None,
    calibration_usable: bool,
) -> dict:
    """Usable (banner-cropped) area in px² and µm² when calibrated."""
    w, h = image_wh
    usable_h = int(banner_info.get("usable_height", h))
    area_px = float(w * max(usable_h, 0))
    out = {
        "image_width_px": w,
        "image_height_px": h,
        "usable_height_px": usable_h,
        "analysed_area_px2": area_px,
        "analysed_area_um2": None,
    }
    if calibration_usable and um_per_px is not None and um_per_px > 0:
        out["analysed_area_um2"] = area_px * (um_per_px**2)
    return out


def prepare_analysis_image(
    image: Image.Image,
    banner_mode: str = "fixed_bottom_px",
    banner_bottom_px: int = 96,
) -> tuple[Image.Image, dict]:
    """Return banner-cropped RGB image used for mask generation + crop metadata."""
    return remove_sem_banner(
        image.convert("RGB"),
        mode=banner_mode,
        banner_bottom_px=banner_bottom_px,
    )
