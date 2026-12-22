"""End-to-end zero-shot candidate dimple segmentation for one parent image."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from fracture_representation.zero_shot_dimple.calibration import (
    analysed_area,
    prepare_analysis_image,
    resolve_calibration,
)
from fracture_representation.zero_shot_dimple.postprocess import (
    attach_physical_sizes,
    density_from_count,
    filter_masks_conservative,
)
from fracture_representation.zero_shot_dimple.sam_runner import generate_masks_tiled
from fracture_representation.zero_shot_dimple.visualize import (
    annotate_panel,
    build_contact_sheet,
    overlay_masks,
    save_binary_mask_stack,
    save_individual_montage,
)


def process_one_image(
    row: dict,
    generator_bundle: dict,
    cfg: dict,
    output_dir: Path,
) -> dict:
    """Run SAM AMG → conservative filter → overlays. Does not label masks as dimples."""
    output_dir = Path(output_dir)
    stem = Path(row["filename"]).stem.replace(" ", "_")
    img = Image.open(row["image_path"]).convert("RGB")
    full_wh = img.size

    calib = resolve_calibration(
        img,
        scale_um_label=row.get("scale_um"),
        banner_bottom_px=int(cfg.get("banner_bottom_px", 96)),
    )
    cropped, banner_info = prepare_analysis_image(
        img,
        banner_mode=cfg.get("banner_mode", "fixed_bottom_px"),
        banner_bottom_px=int(cfg.get("banner_bottom_px", 96)),
    )
    area_info = analysed_area(
        cropped.size,
        banner_info,
        um_per_px=calib.get("um_per_px"),
        calibration_usable=bool(calib.get("calibration_usable")),
    )

    rgb = np.asarray(cropped)
    masks_raw, runtime = generate_masks_tiled(
        generator_bundle["generator"], rgb, cfg
    )
    kept, rejected = filter_masks_conservative(
        masks_raw,
        image_hw=rgb.shape[:2],
        min_area_px=int(cfg.get("filter_min_area_px", 30)),
        max_area_frac=float(cfg.get("filter_max_area_frac", 0.25)),
        border_touch_px=int(cfg.get("filter_border_touch_px", 2)),
        border_max_frac=float(cfg.get("filter_border_max_frac", 0.35)),
    )
    kept = attach_physical_sizes(
        kept,
        um_per_px=calib.get("um_per_px"),
        calibration_usable=bool(calib.get("calibration_usable")),
    )
    dens = density_from_count(
        n_accepted=len(kept),
        analysed_area_um2=area_info.get("analysed_area_um2"),
        calibration_usable=bool(calib.get("calibration_usable")),
    )

    # Visuals
    overlay = overlay_masks(rgb, kept)
    overlay_path = output_dir / "overlays" / f"{stem}_overlay.png"
    original_path = output_dir / "overlays" / f"{stem}_original_cropped.png"
    cropped.save(original_path)
    overlay.save(overlay_path)

    montage_path = output_dir / "individuals" / f"{stem}_top_masks.png"
    save_individual_montage(rgb, kept, montage_path)

    mask_npz = output_dir / "masks" / f"{stem}_kept_masks.npz"
    save_binary_mask_stack(kept, mask_npz)

    # Annotated pair for contact sheet
    lines = [
        f"{row['filename']}",
        f"morph={row.get('morph_bucket')} scale={row.get('scale_um')}µm-label",
        f"raw_masks={len(masks_raw)} kept={len(kept)} rejected={len(rejected)}",
        f"calib_ok={calib.get('calibration_usable')} um/px={calib.get('um_per_px')}",
        f"area_um2={area_info.get('analysed_area_um2')}",
        f"density_per_um2={dens.get('dimple_density_per_um2')}",
        "NOTE: kept masks = geometric candidates, NOT verified dimples",
    ]
    panel_o = annotate_panel(cropped, lines[:3])
    panel_m = annotate_panel(overlay, lines[3:])

    # Lightweight mask table (no segmentation arrays)
    mask_csv = output_dir / "masks" / f"{stem}_kept_summary.csv"
    with mask_csv.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "area_px",
            "equiv_diameter_px",
            "area_um2",
            "equiv_diameter_um",
            "predicted_iou",
            "stability_score",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for m in kept:
            writer.writerow({k: m.get(k) for k in fields})

    result = {
        "filename": row["filename"],
        "sample_id": row.get("sample_id"),
        "morph_bucket": row.get("morph_bucket"),
        "scale_bucket": row.get("scale_bucket"),
        "scale_um_label": row.get("scale_um"),
        "condition": row.get("condition"),
        "mag_folder": row.get("mag_folder"),
        "image_wh_full": list(full_wh),
        "banner_info": banner_info,
        "calibration": dict(calib),
        "area": area_info,
        "n_raw_masks": len(masks_raw),
        "n_kept_candidates": len(kept),
        "n_rejected": len(rejected),
        "reject_reasons": _count_reasons(rejected),
        "density": dens,
        "runtime": runtime,
        "model": {
            "backend": generator_bundle.get("backend"),
            "model_type": generator_bundle.get("model_type"),
            "checkpoint": generator_bundle.get("checkpoint"),
            "device": generator_bundle.get("device"),
            "weights_trainable": False,
        },
        "paths": {
            "original_cropped": str(original_path),
            "overlay": str(overlay_path),
            "individuals": str(montage_path),
            "masks_npz": str(mask_npz),
            "mask_csv": str(mask_csv),
        },
        "disclaimer": (
            "SAM masks are geometric proposals. Do not treat kept counts as true dimple counts "
            "without visual validation."
        ),
        "_panels": [panel_o, panel_m],  # ephemeral for contact sheet
    }
    # JSON-safe copy without panels / segmentations
    safe = {k: v for k, v in result.items() if k != "_panels"}
    (output_dir / "reports" / f"{stem}_result.json").write_text(
        json.dumps(safe, indent=2, default=str), encoding="utf-8"
    )
    return result


def _count_reasons(rejected: list[dict]) -> dict:
    out: dict[str, int] = {}
    for r in rejected:
        key = r.get("reject_reason", "unknown")
        out[key] = out.get(key, 0) + 1
    return out


def write_summary_tables(results: list[dict], output_dir: Path) -> dict[str, Path]:
    output_dir = Path(output_dir)
    csv_path = output_dir / "reports" / "per_image_summary.csv"
    fields = [
        "filename",
        "sample_id",
        "morph_bucket",
        "scale_bucket",
        "scale_um_label",
        "condition",
        "n_raw_masks",
        "n_kept_candidates",
        "n_rejected",
        "calibration_usable",
        "um_per_px",
        "analysed_area_px2",
        "analysed_area_um2",
        "candidate_density_per_um2",
        "seconds",
        "n_tiles",
        "cuda_peak_mb",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "filename": r["filename"],
                    "sample_id": r.get("sample_id"),
                    "morph_bucket": r.get("morph_bucket"),
                    "scale_bucket": r.get("scale_bucket"),
                    "scale_um_label": r.get("scale_um_label"),
                    "condition": r.get("condition"),
                    "n_raw_masks": r["n_raw_masks"],
                    "n_kept_candidates": r["n_kept_candidates"],
                    "n_rejected": r["n_rejected"],
                    "calibration_usable": r["calibration"].get("calibration_usable"),
                    "um_per_px": r["calibration"].get("um_per_px"),
                    "analysed_area_px2": r["area"].get("analysed_area_px2"),
                    "analysed_area_um2": r["area"].get("analysed_area_um2"),
                    "candidate_density_per_um2": r["density"].get("dimple_density_per_um2"),
                    "seconds": r["runtime"].get("seconds"),
                    "n_tiles": r["runtime"].get("n_tiles"),
                    "cuda_peak_mb": (r["runtime"].get("memory") or {}).get(
                        "cuda_peak_allocated_mb"
                    ),
                }
            )

    # Contact sheet from all panels
    panels = []
    for r in results:
        panels.extend(r.get("_panels") or [])
    sheet = build_contact_sheet(
        panels, output_dir / "contact_sheets" / "all_representative_contact_sheet.png"
    )

    # Drop ephemeral panels before aggregate json
    aggregate = []
    for r in results:
        aggregate.append({k: v for k, v in r.items() if k != "_panels"})
    agg_path = output_dir / "reports" / "aggregate_results.json"
    agg_path.write_text(json.dumps(aggregate, indent=2, default=str), encoding="utf-8")

    return {"summary_csv": csv_path, "contact_sheet": sheet, "aggregate_json": agg_path}


def write_experiment_report(
    results: list[dict],
    env: dict,
    model_info: dict,
    optional_backends: list[dict],
    selection: list[dict],
    output_dir: Path,
    cfg: dict,
) -> Path:
    """Markdown experiment report — no fabricated accuracy metrics."""
    output_dir = Path(output_dir)
    path = output_dir / "reports" / "EXPERIMENT_REPORT.md"

    n = len(results)
    kept_counts = [r["n_kept_candidates"] for r in results]
    raw_counts = [r["n_raw_masks"] for r in results]
    calib_ok = sum(1 for r in results if r["calibration"].get("calibration_usable"))
    by_scale: dict[str, list[int]] = {}
    for r in results:
        by_scale.setdefault(r.get("scale_bucket") or "unknown", []).append(
            r["n_kept_candidates"]
        )

    lines = [
        "# Experiment 10 — Zero-shot dimple candidate segmentation",
        "",
        "## 1. Model and checkpoints",
        f"- Backend: `{model_info.get('backend')}`",
        f"- Model type: `{model_info.get('model_type')}`",
        f"- Checkpoint: `{model_info.get('checkpoint')}`",
        f"- Device: `{model_info.get('device')}`",
        "- Training / fine-tuning: **none** (weights frozen, `requires_grad=False`)",
        "",
        "### Optional backends probed",
    ]
    if optional_backends:
        for b in optional_backends:
            lines.append(f"- {b}")
    else:
        lines.append("- None enabled / not installed.")

    lines += [
        "",
        "## 2. Installation and runtime",
        f"- Environment probe: `{json.dumps(env)}`",
        "- Install SAM: `pip install git+https://github.com/facebookresearch/segment-anything.git`",
        "- Also useful: `opencv-python`, `matplotlib`, `pillow`",
        f"- Mean runtime/image (s): {_mean([r['runtime']['seconds'] for r in results]):.2f}",
        "",
        "## 3. Data",
        f"- Representative parent images: **{n}** (see `reports/selection.csv`)",
        "- Crops from one parent are **not** treated as independent evaluation units.",
        "",
        "## 4. Candidate counts (geometric proposals)",
        "",
        "| filename | morph | scale_um_label | raw | kept | calib_ok | density_per_um2 |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for r in results:
        dens = r["density"].get("dimple_density_per_um2")
        dens_s = f"{dens:.6g}" if dens is not None else "n/a"
        lines.append(
            f"| {r['filename']} | {r.get('morph_bucket')} | {r.get('scale_um_label')} | "
            f"{r['n_raw_masks']} | {r['n_kept_candidates']} | "
            f"{r['calibration'].get('calibration_usable')} | {dens_s} |"
        )

    lines += [
        "",
        f"- Raw masks: min/mean/max = {_minmax(raw_counts)}",
        f"- Kept candidates: min/mean/max = {_minmax(kept_counts)}",
        f"- Images with usable calibration: {calib_ok}/{n}",
        "",
        "### By physical scale group (kept candidates)",
    ]
    for k, vals in sorted(by_scale.items()):
        lines.append(f"- `{k}`: n={len(vals)}, mean_kept={_mean(vals):.1f}")

    lines += [
        "",
        "## 5. Calibration policy",
        "- Manifest `scale_um` is the **scale-bar label length in µm**, not µm/pixel.",
        "- µm/px is only reported when the banner scale bar can be measured reliably.",
        "- If ambiguous, **pixel counts only** — density left as `n/a` (not invented).",
        "",
        "## 6. Failure modes to inspect visually",
        "- Merged dimples → one mask",
        "- Split dimple → many masks",
        "- Non-dimple texture / tearing ridges segmented",
        "- Missed small dimples",
        "- Scale-bar / border artefacts (should be reduced by crop + filters)",
        "",
        "See `contact_sheets/all_representative_contact_sheet.png` and per-image overlays.",
        "",
        "## 7. Which model looks most promising?",
        "- Default in this run: **Meta SAM Automatic Mask Generator (vit_b)** — widely available,",
        "  no fine-tuning, works as a geometric proposal engine.",
        "- micro-sam / MatSAM: only if installed **and** a verified pretrained checkpoint is available;",
        "  not assumed suitable for JOM fracture SEM just because they are microscopy-related.",
        "",
        "## 8. Is zero-shot good enough to proceed?",
        "- **Decision requires visual review of overlays** (this report does not invent quality scores).",
        "- If overlays routinely merge/split dimples or segment non-dimple texture, treat counts as",
        "  **feasibility diagnostics**, not measurements for publication.",
        "- Do **not** compute precision/recall/IoU without ground-truth masks.",
        "",
        "## Disclaimer",
        "SAM does not understand the semantic concept of a dimple. Kept masks are filtered",
        "geometric candidates only.",
        "",
        f"Config snapshot: `{json.dumps({k: cfg[k] for k in sorted(cfg) if k != 'device'}, default=str)[:1500]}…`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else float("nan")


def _minmax(xs: list[int]) -> str:
    if not xs:
        return "n/a"
    return f"{min(xs)} / {_mean(xs):.1f} / {max(xs)}"
