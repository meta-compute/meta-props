"""Conservative geometric filters — masks remain *candidates*, not labeled dimples."""

from __future__ import annotations

import math

import numpy as np


def equivalent_diameter_px(area_px: float) -> float:
    """Equivalent circular diameter from mask area (not bbox)."""
    return float(2.0 * math.sqrt(max(area_px, 0.0) / math.pi))


def filter_masks_conservative(
    masks: list[dict],
    image_hw: tuple[int, int],
    min_area_px: int = 30,
    max_area_frac: float = 0.25,
    border_touch_px: int = 2,
    border_max_frac: float = 0.35,
) -> tuple[list[dict], list[dict]]:
    """Split into kept / rejected with reasons. Avoid aggressive semantic filtering."""
    h, w = image_hw
    img_area = float(h * w)
    kept, rejected = [], []
    for m in masks:
        seg = m["segmentation"]
        area = int(seg.sum()) if "area" not in m else int(m["area"])
        reason = None
        if area < min_area_px:
            reason = "too_small"
        elif area > max_area_frac * img_area:
            reason = "too_large_backgroundish"
        else:
            # border contact fraction of mask perimeter pixels
            ys, xs = np.where(seg)
            if len(ys) == 0:
                reason = "empty"
            else:
                on_border = (
                    (ys < border_touch_px)
                    | (ys >= h - border_touch_px)
                    | (xs < border_touch_px)
                    | (xs >= w - border_touch_px)
                )
                frac = float(on_border.mean())
                if frac > border_max_frac:
                    reason = "mostly_on_image_border"

        entry = {
            **{k: v for k, v in m.items() if k != "segmentation"},
            "area_px": area,
            "equiv_diameter_px": equivalent_diameter_px(area),
        }
        if reason is None:
            entry["segmentation"] = seg
            entry["filter"] = "kept"
            kept.append(entry)
        else:
            entry["filter"] = "rejected"
            entry["reject_reason"] = reason
            # drop heavy segmentation from rejected to save RAM in reports
            rejected.append(entry)
    return kept, rejected


def attach_physical_sizes(
    masks: list[dict],
    um_per_px: float | None,
    calibration_usable: bool,
) -> list[dict]:
    out = []
    for m in masks:
        e = dict(m)
        if calibration_usable and um_per_px and um_per_px > 0:
            e["area_um2"] = float(m["area_px"]) * (um_per_px**2)
            e["equiv_diameter_um"] = float(m["equiv_diameter_px"]) * um_per_px
        else:
            e["area_um2"] = None
            e["equiv_diameter_um"] = None
        out.append(e)
    return out


def density_from_count(
    n_accepted: int,
    analysed_area_um2: float | None,
    calibration_usable: bool,
) -> dict:
    """Density only when area is physically calibrated. Accepted count is still candidate-level."""
    if not calibration_usable or analysed_area_um2 is None or analysed_area_um2 <= 0:
        return {
            "dimple_density_per_um2": None,
            "density_note": "Calibration unavailable/ambiguous — density not reported.",
        }
    return {
        "dimple_density_per_um2": float(n_accepted) / float(analysed_area_um2),
        "density_note": (
            "Density uses *filtered candidate* count / analysed µm². "
            "Candidates are geometric SAM proposals, not verified dimples."
        ),
    }
