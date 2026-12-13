"""Thermo Fisher Apreo SEM databar OCR via glyph template matching.

Templates are bootstrapped from explicitly labelled connected-component crops
on a few verified calibration images (no invented metadata).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass
class FieldParse:
    raw: str | None
    value: float | None
    unit: str | None
    confidence: float
    method: str
    notes: str = ""


@dataclass
class DatabarParse:
    banner_top: int | None
    banner_detected: bool
    magnification: FieldParse
    hfw: FieldParse
    scale_bar: FieldParse
    um_per_px_from_hfw: float | None
    um_per_px_from_scale_bar: float | None
    um_per_px: float | None
    um_per_px_method: str | None
    um_per_px_confidence: float
    scale_crosscheck_ok: bool | None
    scale_crosscheck_rel_error: float | None
    ocr_status: str
    notes: str

    def to_dict(self) -> dict:
        return asdict(self)


def detect_banner_top(gray: np.ndarray, dark_frac_threshold: float = 0.35) -> int | None:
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


def _resize_glyph(glyph: np.ndarray, size: tuple[int, int] = (16, 24)) -> np.ndarray:
    return cv2.resize(glyph.astype(np.float32), size, interpolation=cv2.INTER_AREA)


def _extract_glyphs(
    gray: np.ndarray,
    y0: int,
    y1: int,
    x0: int = 0,
    x1: int | None = None,
    thresh: int = 180,
    min_area: int = 8,
    min_h: int = 4,
) -> list[tuple[int, int, int, int, np.ndarray]]:
    if x1 is None:
        x1 = gray.shape[1]
    band = gray[y0:y1, x0:x1]
    _, bw = cv2.threshold(band, thresh, 255, cv2.THRESH_BINARY)
    n, _labels, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    glyphs = []
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < min_area or h < min_h:
            continue
        crop = band[y : y + h, x : x + w]
        glyphs.append((x0 + x, y0 + y, w, h, crop))
    glyphs.sort(key=lambda g: g[0])
    return glyphs


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32).ravel()
    b = b.astype(np.float32).ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


# Explicit calibration crops: (file, x, y, w, h, label)
# Coordinates verified on Thermo Fisher Apreo exports (1536x1094).
CALIBRATION_GLYPHS: list[tuple[str, int, int, int, int, str]] = [
    # As-Rolled (1): curr 1.6 nA
    ("As-Rolled (1).jpg", 129, 1065, 8, 19, "1"),
    ("As-Rolled (1).jpg", 143, 1080, 5, 4, "dot"),
    ("As-Rolled (1).jpg", 151, 1065, 13, 19, "6"),
    # tilt 0.0
    ("As-Rolled (1).jpg", 254, 1065, 14, 19, "0"),
    ("As-Rolled (1).jpg", 277, 1065, 14, 19, "0"),
    # HV 20.00
    ("As-Rolled (1).jpg", 438, 1065, 13, 19, "2"),
    ("As-Rolled (1).jpg", 454, 1065, 14, 19, "0"),
    ("As-Rolled (1).jpg", 477, 1065, 14, 19, "0"),
    ("As-Rolled (1).jpg", 493, 1065, 14, 19, "0"),
    # HFW 345 µm
    ("As-Rolled (1).jpg", 594, 1065, 12, 19, "3"),
    ("As-Rolled (1).jpg", 609, 1065, 14, 19, "4"),
    ("As-Rolled (1).jpg", 626, 1065, 12, 19, "5"),
    ("As-Rolled (1).jpg", 649, 1070, 13, 16, "u"),
    ("As-Rolled (1).jpg", 666, 1070, 21, 14, "m"),
    # mag 1 200 x
    ("As-Rolled (1).jpg", 736, 1065, 8, 19, "1"),
    ("As-Rolled (1).jpg", 757, 1065, 13, 19, "2"),
    ("As-Rolled (1).jpg", 773, 1065, 14, 19, "0"),
    ("As-Rolled (1).jpg", 789, 1065, 14, 19, "0"),
    ("As-Rolled (1).jpg", 814, 1071, 13, 11, "x"),
    # WD 15.2898 mm
    ("As-Rolled (1).jpg", 990, 1065, 8, 19, "1"),
    ("As-Rolled (1).jpg", 1005, 1065, 12, 19, "5"),
    ("As-Rolled (1).jpg", 1020, 1080, 5, 4, "dot"),
    ("As-Rolled (1).jpg", 1027, 1065, 13, 19, "2"),
    ("As-Rolled (1).jpg", 1043, 1065, 14, 19, "8"),
    ("As-Rolled (1).jpg", 1059, 1065, 14, 19, "9"),
    ("As-Rolled (1).jpg", 1075, 1065, 14, 19, "8"),
    ("As-Rolled (1).jpg", 1099, 1070, 21, 14, "m"),
    ("As-Rolled (1).jpg", 1124, 1070, 21, 14, "m"),
    # scale 50 µm
    ("As-Rolled (1).jpg", 1318, 1030, 11, 19, "5"),
    ("As-Rolled (1).jpg", 1332, 1030, 13, 19, "0"),
    ("As-Rolled (1).jpg", 1355, 1035, 13, 20, "u"),
    ("As-Rolled (1).jpg", 1371, 1035, 19, 14, "m"),
    # 600C (1): HFW 2.07 mm, mag 200 x, scale 400 µm, WD 11.9282
    ("600C (1).jpg", 600, 1065, 13, 19, "2"),
    ("600C (1).jpg", 616, 1080, 5, 4, "dot"),
    ("600C (1).jpg", 623, 1065, 14, 19, "0"),
    ("600C (1).jpg", 639, 1065, 13, 19, "7"),
    ("600C (1).jpg", 663, 1070, 21, 14, "m"),
    ("600C (1).jpg", 688, 1070, 21, 14, "m"),
    ("600C (1).jpg", 755, 1065, 13, 19, "2"),
    ("600C (1).jpg", 771, 1065, 14, 19, "0"),
    ("600C (1).jpg", 787, 1065, 14, 19, "0"),
    ("600C (1).jpg", 812, 1071, 13, 11, "x"),
    ("600C (1).jpg", 1308, 1030, 14, 19, "4"),
    ("600C (1).jpg", 1324, 1030, 13, 19, "0"),
    ("600C (1).jpg", 1339, 1030, 13, 19, "0"),
    # 1200C (1): HFW 414 µm, mag 1 000 x
    ("1200C (1).jpg", 593, 1065, 14, 19, "4"),
    ("1200C (1).jpg", 611, 1065, 8, 19, "1"),
    ("1200C (1).jpg", 625, 1065, 14, 19, "4"),
    ("1200C (1).jpg", 736, 1065, 8, 19, "1"),
    ("1200C (1).jpg", 757, 1065, 14, 19, "0"),
    ("1200C (1).jpg", 773, 1065, 14, 19, "0"),
    ("1200C (1).jpg", 789, 1065, 14, 19, "0"),
]


class GlyphOCR:
    def __init__(self, template_dir: Path):
        self.template_dir = Path(template_dir)
        self.templates: dict[str, list[np.ndarray]] = {}
        self._load()

    def _load(self) -> None:
        meta_path = self.template_dir / "templates.json"
        if not meta_path.exists():
            return
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for label, files in meta.items():
            imgs = []
            for rel in files:
                p = self.template_dir / rel
                if p.exists():
                    arr = np.array(Image.open(p).convert("L"))
                    imgs.append(_resize_glyph(arr))
            if imgs:
                self.templates[label] = imgs

    @property
    def ready(self) -> bool:
        needed = set("0123456789") | {"dot", "x", "u", "m"}
        return needed.issubset(self.templates.keys())

    def classify(self, crop: np.ndarray, candidates: set[str] | None = None) -> tuple[str, float]:
        if not self.templates:
            return "?", 0.0
        g = _resize_glyph(crop)
        best_label, best_score = "?", -1.0
        for label, bank in self.templates.items():
            if candidates is not None and label not in candidates:
                continue
            for t in bank:
                score = _ncc(g, t)
                if score > best_score:
                    best_score = score
                    best_label = label
        return best_label, float(best_score)


def bootstrap_templates(images_dir: Path, template_dir: Path) -> dict:
    template_dir = Path(template_dir)
    template_dir.mkdir(parents=True, exist_ok=True)
    # clear old auto templates
    for p in template_dir.glob("*.png"):
        p.unlink()
    if (template_dir / "templates.json").exists():
        (template_dir / "templates.json").unlink()

    banks: dict[str, list[str]] = {}
    counts: dict[str, int] = {}
    missing = []
    for fname, x, y, w, h, label in CALIBRATION_GLYPHS:
        path = Path(images_dir) / fname
        if not path.exists():
            missing.append(fname)
            continue
        gray = np.array(Image.open(path).convert("L"))
        crop = gray[y : y + h, x : x + w]
        idx = counts.get(label, 0)
        counts[label] = idx + 1
        out_name = f"{label}_{idx:03d}.png"
        Image.fromarray(crop.astype(np.uint8)).save(template_dir / out_name)
        banks.setdefault(label, []).append(out_name)

    (template_dir / "templates.json").write_text(json.dumps(banks, indent=2), encoding="utf-8")
    return {
        "n_labels": len(banks),
        "counts": {k: len(v) for k, v in banks.items()},
        "missing_calibration_files": sorted(set(missing)),
    }


def _is_dot(w: int, h: int, area: int) -> bool:
    return h <= 6 and w <= 8 and area <= 30


def _cluster_by_gap(
    glyphs: list[tuple[int, int, int, int, np.ndarray]], gap: int = 25
) -> list[list[tuple[int, int, int, int, np.ndarray]]]:
    if not glyphs:
        return []
    clusters = [[glyphs[0]]]
    for g in glyphs[1:]:
        prev = clusters[-1][-1]
        if g[0] - (prev[0] + prev[2]) >= gap:
            clusters.append([g])
        else:
            clusters[-1].append(g)
    return clusters


def _read_numeric_cluster(
    ocr: GlyphOCR, cluster: list[tuple[int, int, int, int, np.ndarray]]
) -> tuple[str, float, float | None, str | None]:
    """Read a field cluster and return raw, conf, value, unit."""
    labels = []
    scores = []
    for x, y, w, h, crop in cluster:
        area = int(crop.size)
        if _is_dot(w, h, area):
            labels.append(".")
            scores.append(0.95)
            continue
        # unit-ish short lowercase glyphs sit lower / shorter than digits
        candidates = set("0123456789") | {"x", "u", "m"}
        label, score = ocr.classify(crop, candidates=candidates)
        labels.append(label if score >= 0.45 else "?")
        scores.append(score)

    raw = "".join(labels)
    conf = float(np.mean(scores)) if scores else 0.0

    unit = None
    body = raw
    # Trailing unit patterns
    if body.endswith("x"):
        unit = "x"
        body = body[:-1]
    elif body.endswith("mm"):
        unit = "mm"
        body = body[:-2]
    elif body.endswith("um"):
        unit = "um"
        body = body[:-2]
    elif body.endswith("m") and not body.endswith("mm"):
        # single m after digits often means the second letter of µm was read alone;
        # keep as uncertain unit unless 'u' present.
        if "u" in body:
            unit = "um"
            body = body.replace("u", "").rstrip("m")
        else:
            unit = "m_ambiguous"
            body = body[:-1]

    body = body.replace("?", "")
    # Thermo mag uses thin spaces: already absent in glyph stream
    value = None
    m = re.fullmatch(r"\d+(?:\.\d+)?", body)
    if m:
        value = float(body)
    else:
        m2 = re.search(r"\d+(?:\.\d+)?", body)
        if m2:
            value = float(m2.group(0))
    return raw, conf, value, unit


def _measure_scale_bar(
    gray: np.ndarray, banner_top: int
) -> tuple[int | None, int | None, int | None]:
    h, w = gray.shape
    roi = gray[banner_top : min(banner_top + 45, h), int(w * 0.65) :]
    if roi.size == 0:
        return None, None, None
    bw = (roi > 200).astype(np.uint8)
    best = (0, None, None, None)
    for i, row in enumerate(bw):
        xs = np.where(row)[0]
        if len(xs) < 40:
            continue
        x0, x1 = int(xs[0]), int(xs[-1])
        span = x1 - x0 + 1
        fill = len(xs) / max(span, 1)
        if span > best[0] and fill > 0.4:
            best = (span, x0 + int(w * 0.65), x1 + int(w * 0.65), banner_top + i)
    if best[1] is None:
        return None, None, None
    return best[1], best[2], best[3]


def parse_databar(image_path: Path, ocr: GlyphOCR, dark_frac_threshold: float = 0.35) -> DatabarParse:
    gray = np.array(Image.open(image_path).convert("L"))
    h, w = gray.shape
    banner_top = detect_banner_top(gray, dark_frac_threshold=dark_frac_threshold)
    empty = FieldParse(None, None, None, 0.0, "none", "banner_missing")
    if banner_top is None:
        return DatabarParse(
            banner_top=None,
            banner_detected=False,
            magnification=empty,
            hfw=empty,
            scale_bar=empty,
            um_per_px_from_hfw=None,
            um_per_px_from_scale_bar=None,
            um_per_px=None,
            um_per_px_method=None,
            um_per_px_confidence=0.0,
            scale_crosscheck_ok=None,
            scale_crosscheck_rel_error=None,
            ocr_status="banner_not_detected",
            notes="Could not locate dark SEM databar",
        )

    # Fixed value-row band for this export family (validated across samples)
    y0, y1 = banner_top + 38, banner_top + 66
    y0 = max(banner_top, min(y0, h - 2))
    y1 = min(h, max(y1, y0 + 10))

    glyphs = _extract_glyphs(gray, y0=y0, y1=y1, min_area=8, min_h=4)
    clusters = _cluster_by_gap(glyphs, gap=22)

    mag_field = FieldParse(None, None, None, 0.0, "sem_databar_ocr", "not_found")
    hfw_field = FieldParse(None, None, None, 0.0, "sem_databar_ocr", "not_found")
    parsed_clusters = []
    for cluster in clusters:
        raw, conf, value, unit = _read_numeric_cluster(ocr, cluster)
        parsed_clusters.append((cluster[0][0], raw, conf, value, unit, cluster))
        if unit == "x" and value is not None:
            # Prefer the right-most plausible mag in mid panel
            if mag_field.value is None or cluster[0][0] > 700:
                mag_field = FieldParse(raw, value, "x", conf, "sem_databar_ocr", "ends_with_x")
        if unit in {"um", "mm"} and value is not None:
            # HFW is the length-unit field left of magnification
            if 500 <= cluster[0][0] <= 750:
                hfw_field = FieldParse(raw, value, unit, conf, "sem_databar_ocr", "mid_panel_length_unit")
            elif hfw_field.value is None and cluster[0][0] < 900:
                hfw_field = FieldParse(raw, value, unit, conf, "sem_databar_ocr", "fallback_length_unit")

    # Scale-bar label
    scale_field = FieldParse(None, None, None, 0.0, "scale_bar_label_ocr", "not_found")
    bar_x0, bar_x1, bar_y = _measure_scale_bar(gray, banner_top)
    if bar_y is not None:
        # Labels sit between the end ticks; ignore wide tick decorations.
        x_left = (bar_x0 or 0) + 15
        x_right = (bar_x1 or w) - 15
        label_glyphs = _extract_glyphs(
            gray,
            y0=max(banner_top, bar_y - 28),
            y1=max(banner_top + 1, bar_y - 2),
            x0=max(0, x_left),
            x1=min(w, max(x_left + 1, x_right)),
            min_area=10,
            min_h=8,
        )
        label_glyphs = [g for g in label_glyphs if g[2] < 35 and g[3] < 26]
        if label_glyphs:
            raw, conf, value, unit = _read_numeric_cluster(ocr, label_glyphs)
            if unit in {None, "m_ambiguous", "m"} and value is not None:
                # These exports label the bar in µm.
                if "u" in (raw or "") or str(raw).endswith("m") or unit in {"m_ambiguous", "m", None}:
                    unit = "um"
            scale_field = FieldParse(
                raw,
                value,
                unit,
                conf,
                "scale_bar_label_ocr",
                f"bar_px={(bar_x1 - bar_x0) if bar_x0 is not None and bar_x1 is not None else None}",
            )

    um_per_px_hfw = None
    hfw_note = ""
    if hfw_field.value is not None and hfw_field.unit in {"um", "mm"}:
        # Guard against missed decimals (e.g. 276 mm instead of 2.76 mm).
        implausible = False
        if hfw_field.unit == "mm" and hfw_field.value > 20:
            implausible = True
            hfw_note = "implausible_hfw_mm_value"
        elif hfw_field.unit == "um" and hfw_field.value > 20000:
            implausible = True
            hfw_note = "implausible_hfw_um_value"
        if implausible:
            hfw_field = FieldParse(
                hfw_field.raw,
                hfw_field.value,
                hfw_field.unit,
                hfw_field.confidence * 0.2,
                hfw_field.method,
                hfw_note,
            )
        else:
            hfw_um = hfw_field.value * (1000.0 if hfw_field.unit == "mm" else 1.0)
            um_per_px_hfw = hfw_um / float(w)

    um_per_px_bar = None
    scale_bar_usable = (
        scale_field.value is not None
        and scale_field.unit in {"um", "mm"}
        and scale_field.confidence >= 0.55
        and bar_x0 is not None
        and bar_x1 is not None
        and (bar_x1 - bar_x0) > 10
    )
    if scale_bar_usable:
        bar_um = scale_field.value * (1000.0 if scale_field.unit == "mm" else 1.0)
        # Reject absurd bar calibrations (label OCR failures).
        candidate = bar_um / float(bar_x1 - bar_x0)
        if 0.001 <= candidate <= 5.0:
            um_per_px_bar = candidate
        else:
            notes_pre = f"scale_bar_calibration_out_of_range:{candidate:.6f}"
            scale_field = FieldParse(
                scale_field.raw,
                scale_field.value,
                scale_field.unit,
                scale_field.confidence * 0.2,
                scale_field.method,
                notes_pre,
            )

    cross_ok = None
    rel_err = None
    um_per_px = None
    method = None
    conf = 0.0
    notes = []
    if hfw_note:
        notes.append(hfw_note)
    if scale_field.notes and not str(scale_field.notes).startswith("bar_px"):
        notes.append(scale_field.notes)

    if um_per_px_hfw is not None and um_per_px_bar is not None:
        rel_err = abs(um_per_px_hfw - um_per_px_bar) / max(um_per_px_hfw, 1e-9)
        cross_ok = bool(rel_err < 0.05)
        um_per_px = um_per_px_hfw
        if cross_ok:
            method = "hfw_validated_by_scale_bar"
            conf = float(min(hfw_field.confidence, scale_field.confidence))
        else:
            # Keep HFW, but do not silently blend; mark disagreement explicitly.
            method = "hfw_only_crosscheck_failed"
            conf = float(hfw_field.confidence) * 0.5
            notes.append(f"scale_crosscheck_rel_error={rel_err:.4f}")
    elif um_per_px_hfw is not None:
        um_per_px = um_per_px_hfw
        method = "hfw_only"
        conf = float(hfw_field.confidence) * 0.85
        notes.append("scale_bar_unavailable_or_unreadable")
    elif um_per_px_bar is not None:
        um_per_px = um_per_px_bar
        method = "scale_bar_only"
        conf = float(scale_field.confidence) * 0.8
        notes.append("hfw_unavailable")

    status = "ok"
    if mag_field.value is None and um_per_px is None:
        status = "failed"
    elif mag_field.value is None or um_per_px is None or cross_ok is False:
        status = "partial"

    return DatabarParse(
        banner_top=banner_top,
        banner_detected=True,
        magnification=mag_field,
        hfw=hfw_field,
        scale_bar=scale_field,
        um_per_px_from_hfw=um_per_px_hfw,
        um_per_px_from_scale_bar=um_per_px_bar,
        um_per_px=um_per_px,
        um_per_px_method=method,
        um_per_px_confidence=conf,
        scale_crosscheck_ok=cross_ok,
        scale_crosscheck_rel_error=rel_err,
        ocr_status=status,
        notes=";".join(notes),
    )
