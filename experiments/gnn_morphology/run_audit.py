#!/usr/bin/env python
"""Run dataset discovery, metadata audit, dominant-scale selection, and prep (steps 1–6).

Does not train MLP/GraphSAGE. Stops with an explicit gate if scale selection is ambiguous.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Allow running as a script from experiments/gnn_morphology/
PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from gnn_morphology.contact_sheets import make_contact_sheets
from gnn_morphology.databar_ocr import GlyphOCR, bootstrap_templates
from gnn_morphology.dataset_prep import (
    find_duplicate_groups,
    materialize_selected_dataset,
    write_duplicate_reports,
)
from gnn_morphology.discovery import discover_images
from gnn_morphology.metadata import audit_image
from gnn_morphology.scale_selection import select_dominant_scale
from gnn_morphology.stress_strain import catalogue_stress_strain
from gnn_morphology.summarize import build_summary, format_summary_text
from gnn_morphology.tinyvit_loader import describe_checkpoint
from gnn_morphology.utils import (
    ensure_dir,
    load_config,
    package_versions,
    resolve_path,
    set_seed,
    write_csv,
    write_json,
)


def _aggregate_counts(rows, key_fields, value_field="count"):
    counter = Counter()
    for row in rows:
        key = tuple(row.get(k) for k in key_fields)
        counter[key] += 1
    out = []
    def _sort_key(kv):
        key, n = kv
        # None-safe lexicographic tie-break
        return (-n, tuple("" if v is None else str(v) for v in key))

    for key, n in sorted(counter.items(), key=_sort_key):
        item = {k: v for k, v in zip(key_fields, key)}
        item[value_field] = n
        out.append(item)
    return out


def run_audit(config_path: Path | None = None) -> dict:
    cfg = load_config(config_path)
    set_seed(int(cfg["experiment"]["random_seed"]))

    repo = Path(cfg["_repo_root"])
    images_dir = resolve_path(cfg, "images_dir")
    audit_dir = ensure_dir(resolve_path(cfg, "audit_dir"))
    processed_dir = ensure_dir(resolve_path(cfg, "processed_dir"))
    outputs_dir = ensure_dir(resolve_path(cfg, "outputs_dir"))
    templates_dir = ensure_dir(resolve_path(cfg, "glyph_templates_dir"))
    data_dir = ensure_dir(resolve_path(cfg, "output_data_dir"))

    write_json(outputs_dir / "package_versions.json", package_versions())
    write_json(outputs_dir / "resolved_config.json", {k: v for k, v in cfg.items() if not k.startswith("_")})

    ckpt = Path(cfg["tinyvit"]["checkpoint"])
    ckpt_info = describe_checkpoint(ckpt)
    write_json(outputs_dir / "tinyvit_checkpoint_info.json", ckpt_info)

    # 1–2 discovery
    images = discover_images(images_dir)

    # Bootstrap OCR templates if needed
    if not (templates_dir / "templates.json").exists():
        boot = bootstrap_templates(images_dir, templates_dir)
        write_json(audit_dir / "glyph_template_bootstrap.json", boot)
    ocr = GlyphOCR(templates_dir)
    if not ocr.ready:
        raise RuntimeError(
            f"Glyph OCR templates missing/unreadable under {templates_dir}. "
            "Audit cannot invent magnification/scale metadata."
        )

    # 3–4 condition + metadata extraction
    audit_rows = []
    for path in images:
        audit_rows.append(
            audit_image(
                path,
                ocr=ocr,
                dark_frac_threshold=float(
                    cfg["metadata_extraction"]["databar"]["dark_row_fraction_threshold"]
                ),
            )
        )

    write_csv(data_dir / "raw_manifest.csv", audit_rows)
    write_csv(audit_dir / "dataset_audit.csv", audit_rows)

    condition_dist = _aggregate_counts(audit_rows, ["condition", "condition_status"])
    write_csv(audit_dir / "condition_distribution.csv", condition_dist)

    mag_dist = _aggregate_counts(
        [
            {
                "condition": r.get("condition"),
                "magnification": r.get("magnification"),
                "magnification_method": r.get("magnification_method"),
            }
            for r in audit_rows
        ],
        ["condition", "magnification", "magnification_method"],
    )
    write_csv(audit_dir / "magnification_distribution.csv", mag_dist)

    # 5 dominant scale
    selection = select_dominant_scale(
        audit_rows,
        prefer_physical=bool(cfg["scale"]["prefer_physical_scale"]),
        decimals=int(cfg["scale"]["physical_scale_rounding_decimals"]),
        require_all_conditions=bool(cfg["scale"]["require_all_three_conditions"]),
        override=cfg["scale"].get("selected_scale_override"),
        selection_mode=cfg["scale"].get("selection_mode", "maximin_across_conditions"),
    )
    annotated = selection["annotated"]
    write_csv(audit_dir / "dataset_audit_with_scale_keys.csv", annotated)

    scale_dist = _aggregate_counts(
        [
            {
                "condition": r.get("condition"),
                "comparable_scale_type": r.get("comparable_scale_type"),
                "comparable_scale_key": r.get("comparable_scale_key"),
                "scale_reliability": r.get("scale_reliability"),
            }
            for r in annotated
        ],
        [
            "condition",
            "comparable_scale_type",
            "comparable_scale_key",
            "scale_reliability",
        ],
    )
    write_csv(audit_dir / "scale_distribution.csv", scale_dist)

    uncertain = [r for r in annotated if r.get("metadata_uncertain")]
    write_csv(audit_dir / "metadata_uncertain.csv", uncertain)

    unclassified = [r for r in annotated if r.get("condition_status") != "ok"]
    write_csv(audit_dir / "unclassified_images.csv", unclassified)

    write_json(audit_dir / "selected_scale.json", selection["report"])
    write_csv(data_dir / "selected_images.csv", selection["selected_rows"])
    write_csv(audit_dir / "selected_images.csv", selection["selected_rows"])
    write_csv(audit_dir / "excluded_scale_images.csv", selection["excluded_rows"])

    # Contact sheets
    sheets = make_contact_sheets(annotated, audit_dir / "contact_sheets")
    write_json(audit_dir / "contact_sheets_index.json", [str(p) for p in sheets])

    # Duplicates on full audit set
    dup_groups = find_duplicate_groups(
        annotated,
        near_max_distance=int(cfg["dataset_preparation"]["near_duplicate_ahash_max_distance"]),
    )
    write_duplicate_reports(dup_groups, audit_dir)

    # 6 dataset prep only if a dominant scale was selected
    processed_rows = []
    if selection["report"]["selection_status"] == "ok" and selection["selected_rows"]:
        processed_rows = materialize_selected_dataset(
            selection["selected_rows"],
            processed_dir=processed_dir,
            copy_mode=cfg["dataset_preparation"]["copy_mode"],
        )
        write_csv(data_dir / "processed_manifest.csv", processed_rows)

    # Stress-strain catalogue (optional)
    ss_dir = repo / cfg["paths"]["stress_strain_dir"]
    notes_pdf = repo / cfg["paths"]["stress_strain_notes_pdf"]
    ss_report = catalogue_stress_strain(
        stress_strain_dir=ss_dir if ss_dir.exists() else None,
        notes_pdf=notes_pdf if notes_pdf.exists() else None,
        out_dir=audit_dir / "stress_strain",
    )

    summary = build_summary(annotated, selection, dup_groups, ss_report)
    summary["tinyvit_checkpoint"] = ckpt_info
    summary["n_contact_sheets"] = len(sheets)
    summary["repo_root"] = str(repo)
    summary["images_dir"] = str(images_dir)
    write_json(outputs_dir / "audit_summary.json", summary)
    text = format_summary_text(summary)
    (outputs_dir / "audit_summary.txt").write_text(text, encoding="utf-8")
    print(text)
    return summary


def main():
    parser = argparse.ArgumentParser(description="GNN morphology dataset audit (steps 1–6)")
    parser.add_argument(
        "--config",
        type=Path,
        default=PACKAGE_ROOT / "configs" / "experiment_config.yaml",
        help="Path to experiment_config.yaml",
    )
    args = parser.parse_args()
    summary = run_audit(args.config)
    raise SystemExit(2 if summary.get("halt_training") else 0)


if __name__ == "__main__":
    main()
