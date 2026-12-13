"""Print and save a concise audit summary."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from .conditions import CONDITION_ORDER


def build_summary(
    audit_rows: list[dict[str, Any]],
    selection: dict[str, Any],
    duplicate_groups: list[dict[str, Any]],
    stress_strain: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n = len(audit_rows)
    per_cond = Counter(r.get("condition") or "unclassified" for r in audit_rows)
    unclassified = [r["filename"] for r in audit_rows if r.get("condition_status") != "ok"]
    uncertain = [r for r in audit_rows if r.get("metadata_uncertain")]

    scale_dist: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in audit_rows:
        sk = r.get("comparable_scale_key") or "unknown"
        cond = r.get("condition") or "unclassified"
        scale_dist[sk][cond] += 1

    report = selection.get("report", {})
    summary = {
        "n_images_found": n,
        "images_per_condition": {k: int(per_cond.get(k, 0)) for k in list(CONDITION_ORDER) + ["unclassified"]},
        "unclassified_filenames": unclassified,
        "scale_distribution_per_condition": {
            sk: {c: int(v.get(c, 0)) for c in list(CONDITION_ORDER) + ["unclassified"]}
            for sk, v in scale_dist.items()
        },
        "selected_dominant_scale": {
            "status": report.get("selection_status"),
            "scale_key": report.get("selected_scale_key"),
            "scale_type": report.get("selected_scale_type"),
            "notes": report.get("notes"),
            "counts_by_condition": report.get("counts_selected_by_condition"),
        },
        "n_selected_for_training": report.get("n_selected"),
        "n_excluded": report.get("n_excluded"),
        "exclusion_reason_counts": dict(
            Counter(r.get("exclusion_reason") or "n/a" for r in selection.get("excluded_rows", []))
        ),
        "n_uncertain_metadata": len(uncertain),
        "uncertain_reason_counts": dict(
            Counter(
                reason
                for r in uncertain
                for reason in str(r.get("uncertain_reasons") or "unspecified").split(";")
                if reason
            )
        ),
        "duplicate_groups": {
            "n_groups": len(duplicate_groups),
            "n_exact": sum(1 for g in duplicate_groups if g["type"] == "exact_sha1"),
            "n_near": sum(1 for g in duplicate_groups if g["type"] == "near_ahash"),
        },
        "specimen_leakage": {
            "specimen_ids_available": False,
            "policy": (
                "Filename indices are treated as acquisition numbers only. "
                "Images within a condition may belong to a single specimen; "
                "models learn an exploratory condition distinction and cannot "
                "establish specimen-independent generalisation."
            ),
        },
        "stress_strain_catalogue": {
            "n_files": (stress_strain or {}).get("n_files", 0),
            "notes": "Catalogue only; no per-image curve assignment; no regression training.",
        },
        "halt_training": report.get("selection_status") != "ok",
        "halt_reason": None
        if report.get("selection_status") == "ok"
        else "Dominant scale selection is ambiguous or incomplete; training must not proceed silently.",
    }
    return summary


def format_summary_text(summary: dict[str, Any]) -> str:
    lines = []
    lines.append("=== GNN Morphology Audit Summary ===")
    lines.append(f"Images found: {summary['n_images_found']}")
    lines.append("Images per condition:")
    for k, v in summary["images_per_condition"].items():
        lines.append(f"  - {k}: {v}")
    lines.append("Scale distribution (reliable comparable keys):")
    for sk, dist in summary["scale_distribution_per_condition"].items():
        lines.append(f"  - {sk}: {dist}")
    sel = summary["selected_dominant_scale"]
    lines.append(
        f"Selected dominant scale: {sel.get('scale_key')} "
        f"(type={sel.get('scale_type')}, status={sel.get('status')})"
    )
    lines.append(f"  notes: {sel.get('notes')}")
    lines.append(f"  selected counts: {sel.get('counts_by_condition')}")
    lines.append(f"Images selected for training: {summary['n_selected_for_training']}")
    lines.append(f"Images excluded: {summary['n_excluded']}")
    lines.append(f"  exclusion reasons: {summary['exclusion_reason_counts']}")
    lines.append(f"Uncertain metadata images: {summary['n_uncertain_metadata']}")
    lines.append(f"  reasons: {summary['uncertain_reason_counts']}")
    if summary["unclassified_filenames"]:
        lines.append(f"Unclassified files: {summary['unclassified_filenames']}")
    lines.append(f"Duplicate groups: {summary['duplicate_groups']}")
    lines.append(f"Specimen leakage note: {summary['specimen_leakage']['policy']}")
    lines.append(f"Stress-strain files catalogued: {summary['stress_strain_catalogue']['n_files']}")
    if summary["halt_training"]:
        lines.append(f"HALT TRAINING: {summary['halt_reason']}")
    else:
        lines.append("Audit gate: dominant scale selected; training steps may proceed when requested.")
    return "\n".join(lines)
