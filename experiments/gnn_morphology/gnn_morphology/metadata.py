"""Per-image metadata and scale audit."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ExifTags

from .conditions import classify_filename
from .databar_ocr import GlyphOCR, parse_databar


_FILENAME_MAG = re.compile(
    r"(?<!\d)(\d{2,5})\s*[xX×](?!\d)|(?:mag|Magnification)[_\- ]?(\d{2,5})",
    re.IGNORECASE,
)


def _file_sha1(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _ahash(path: Path, hash_size: int = 8) -> str:
    with Image.open(path) as im:
        img = im.convert("L").resize((hash_size, hash_size), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
    thresh = arr.mean()
    bits = (arr > thresh).astype(np.uint8).ravel()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def _exif_dict(im: Image.Image) -> dict[str, Any]:
    raw = {}
    try:
        info = im.getexif()
        if not info:
            return {}
        for tag_id, value in info.items():
            tag = ExifTags.TAGS.get(tag_id, str(tag_id))
            if isinstance(value, bytes):
                continue
            raw[tag] = value
    except Exception:  # noqa: BLE001
        return {}
    return raw


def _filename_magnification(name: str) -> tuple[float | None, str, float]:
    m = _FILENAME_MAG.search(name)
    if not m:
        return None, "filename_magnification", 0.0
    val = m.group(1) or m.group(2)
    return float(val), "filename_magnification", 0.7


def audit_image(path: Path, ocr: GlyphOCR, dark_frac_threshold: float = 0.35) -> dict[str, Any]:
    path = Path(path)
    condition = classify_filename(path)

    record: dict[str, Any] = {
        "image_id": path.stem,
        "filename": path.name,
        "source_path": str(path.resolve()),
        "condition": condition.condition,
        "condition_status": condition.status,
        "condition_confidence": condition.confidence,
        "condition_matched_prefix": condition.matched_prefix,
        "specimen_token": condition.specimen_token,
        "specimen_id_status": "unknown_acquisition_index_only"
        if condition.specimen_token
        else "unavailable",
    }

    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            width, height = im.size
            fmt = im.format
            mode = im.mode
            dpi = im.info.get("dpi")
            exif = _exif_dict(im)
            # Some SEM exports stash text in info keys
            info_keys = {k: str(v)[:200] for k, v in im.info.items() if k not in {"exif", "icc_profile"}}
    except Exception as exc:  # noqa: BLE001
        record.update(
            {
                "readable": False,
                "corrupt": True,
                "error": str(exc),
                "metadata_status": "corrupt_or_unreadable",
            }
        )
        return record

    record.update(
        {
            "readable": True,
            "corrupt": False,
            "width": width,
            "height": height,
            "file_format": fmt,
            "mode": mode,
            "file_size_bytes": path.stat().st_size,
            "dpi": str(dpi) if dpi is not None else None,
            "exif_keys": ",".join(sorted(exif.keys())) if exif else None,
            "pil_info_keys": ",".join(sorted(info_keys.keys())) if info_keys else None,
            "sha1": _file_sha1(path),
            "ahash": _ahash(path),
        }
    )

    # Embedded magnification clues in EXIF / info (rarely present for these JPEGs)
    embedded_mag = None
    embedded_method = "embedded_image_metadata"
    embedded_conf = 0.0
    for key, value in {**{k: str(v) for k, v in exif.items()}, **info_keys}.items():
        m = re.search(r"(\d{2,5})\s*[xX×]", str(value))
        if m:
            embedded_mag = float(m.group(1))
            embedded_conf = 0.6
            embedded_method = f"embedded_image_metadata:{key}"
            break

    fn_mag, fn_method, fn_conf = _filename_magnification(path.name)

    databar = parse_databar(path, ocr=ocr, dark_frac_threshold=dark_frac_threshold)
    db = databar.to_dict()

    # Choose magnification with explicit provenance
    mag = None
    mag_method = None
    mag_conf = 0.0
    if databar.magnification.value is not None:
        mag = databar.magnification.value
        mag_method = "sem_databar_ocr"
        mag_conf = databar.magnification.confidence
    elif embedded_mag is not None:
        mag = embedded_mag
        mag_method = embedded_method
        mag_conf = embedded_conf
    elif fn_mag is not None:
        mag = fn_mag
        mag_method = fn_method
        mag_conf = fn_conf

    uncertain_reasons = []
    if condition.status != "ok":
        uncertain_reasons.append("condition_unclassified")
    if mag is None:
        uncertain_reasons.append("magnification_unknown")
    if databar.um_per_px is None:
        uncertain_reasons.append("physical_scale_unknown")
    if databar.scale_crosscheck_ok is False:
        uncertain_reasons.append("scale_crosscheck_failed")
    if databar.ocr_status in {"failed", "partial"}:
        uncertain_reasons.append(f"databar_{databar.ocr_status}")

    record.update(
        {
            "banner_top": databar.banner_top,
            "banner_detected": databar.banner_detected,
            "magnification": mag,
            "magnification_method": mag_method,
            "magnification_confidence": mag_conf,
            "magnification_raw": databar.magnification.raw,
            "filename_magnification": fn_mag,
            "embedded_magnification": embedded_mag,
            "hfw_value": databar.hfw.value,
            "hfw_unit": databar.hfw.unit,
            "hfw_raw": databar.hfw.raw,
            "hfw_confidence": databar.hfw.confidence,
            "scale_bar_value": databar.scale_bar.value,
            "scale_bar_unit": databar.scale_bar.unit,
            "scale_bar_raw": databar.scale_bar.raw,
            "scale_bar_confidence": databar.scale_bar.confidence,
            "um_per_px": databar.um_per_px,
            "um_per_px_from_hfw": databar.um_per_px_from_hfw,
            "um_per_px_from_scale_bar": databar.um_per_px_from_scale_bar,
            "um_per_px_method": databar.um_per_px_method,
            "um_per_px_confidence": databar.um_per_px_confidence,
            "scale_crosscheck_ok": databar.scale_crosscheck_ok,
            "scale_crosscheck_rel_error": databar.scale_crosscheck_rel_error,
            "databar_ocr_status": databar.ocr_status,
            "databar_notes": databar.notes,
            "metadata_uncertain": bool(uncertain_reasons),
            "uncertain_reasons": ";".join(uncertain_reasons),
            "metadata_status": "uncertain" if uncertain_reasons else "ok",
        }
    )
    # Keep nested dump for debugging without exploding the CSV too much
    record["databar_json"] = str(db)
    return record
