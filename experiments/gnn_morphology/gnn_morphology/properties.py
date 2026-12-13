"""Condition-level property table from the fractography PDF + image joins."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import yaml

from .utils import ensure_dir, write_csv, write_json


def load_condition_properties(config_path: Path) -> dict[str, Any]:
    with Path(config_path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def condition_rows(props: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for c in props["conditions"]:
        rows.append(
            {
                "condition_id": c["condition_id"],
                "process_family": c["process_family"],
                "temperature_label": c["temperature_label"],
                "temperature_C": c.get("temperature_C"),
                "anneal_C": c.get("anneal_C"),
                "approx_fracture_strain_percent": c.get("approx_fracture_strain_percent"),
                "strain_source": c.get("strain_source"),
                "strain_confidence": c.get("strain_confidence"),
                "uts_mpa": c.get("uts_mpa"),
                "fracture_type": c.get("fracture_type"),
                "fracture_type_source": c.get("fracture_type_source"),
                "mixed_mode_notes": c.get("mixed_mode_notes"),
                "morphology_summary": c.get("morphology_summary"),
                "property_level": "condition",
                "independent_per_image": False,
            }
        )
    return rows


def compact_arrays(props: dict[str, Any]) -> dict[str, list[Any]]:
    order = props.get("compact_order") or [c["condition_id"] for c in props["conditions"]]
    by_id = {c["condition_id"]: c for c in props["conditions"]}
    return {
        "condition_id": order,
        "process_family": [by_id[i]["process_family"] for i in order],
        "temperature_label": [by_id[i]["temperature_label"] for i in order],
        "approx_fracture_strain_percent": [
            by_id[i].get("approx_fracture_strain_percent") for i in order
        ],
        "fracture_type": [by_id[i].get("fracture_type") for i in order],
        "uts_mpa": [by_id[i].get("uts_mpa") for i in order],
    }


def join_properties_to_selected_images(
    selected_csv: Path,
    props: dict[str, Any],
    out_csv: Path,
) -> list[dict[str, Any]]:
    by_id = {c["condition_id"]: c for c in props["conditions"]}
    rows_out = []
    with Path(selected_csv).open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cond = row["condition"]
            meta = by_id.get(cond, {})
            rows_out.append(
                {
                    "image_id": row["image_id"],
                    "filename": row["filename"],
                    "source_path": row["source_path"],
                    "condition_id": cond,
                    "process_family": meta.get("process_family"),
                    "temperature_label": meta.get("temperature_label"),
                    "temperature_C": meta.get("temperature_C"),
                    "anneal_C": meta.get("anneal_C"),
                    "approx_fracture_strain_percent": meta.get("approx_fracture_strain_percent"),
                    "strain_confidence": meta.get("strain_confidence"),
                    "uts_mpa": meta.get("uts_mpa"),
                    "fracture_type": meta.get("fracture_type"),
                    "comparable_scale_key": row.get("comparable_scale_key"),
                    "magnification": row.get("magnification"),
                    "um_per_px": row.get("um_per_px"),
                    "property_level": "condition",
                    "independent_per_image": False,
                    "label_warning": (
                        "Numeric strain/UTS are condition-shared; "
                        "images are not independent mechanical tests."
                    ),
                }
            )
    write_csv(out_csv, rows_out)
    return rows_out


def write_property_link_scaffold(
    out_dir: Path,
    condition_properties_yaml: Path,
    selected_csv: Path | None = None,
    graph_embeddings_index_csv: Path | None = None,
    stress_strain_catalogue_json: Path | None = None,
) -> dict[str, Any]:
    out_dir = ensure_dir(Path(out_dir))
    props = load_condition_properties(condition_properties_yaml)
    rows = condition_rows(props)
    compact = compact_arrays(props)

    write_csv(out_dir / "condition_level_properties.csv", rows)
    write_json(out_dir / "condition_properties_compact.json", compact)

    joined = []
    if selected_csv and Path(selected_csv).exists():
        joined = join_properties_to_selected_images(
            selected_csv=selected_csv,
            props=props,
            out_csv=out_dir / "selected_images_with_properties.csv",
        )

    # Supervisable subset: conditions that have a numeric strain target
    numeric = [
        r
        for r in (joined or rows)
        if r.get("approx_fracture_strain_percent") not in (None, "")
    ]
    write_csv(out_dir / "numeric_strain_targets.csv", numeric)

    catalogue = None
    if stress_strain_catalogue_json and Path(stress_strain_catalogue_json).exists():
        catalogue = json.loads(Path(stress_strain_catalogue_json).read_text(encoding="utf-8"))

    plan = {
        "status": "condition_level_numeric_strain_ready",
        "primary_numeric_target": "approx_fracture_strain_percent",
        "uts_status": "missing_from_pdf",
        "compact_arrays": compact,
        "n_conditions_with_strain": sum(
            1 for r in rows if r.get("approx_fracture_strain_percent") is not None
        ),
        "n_selected_images_joined": len(joined),
        "n_selected_images_with_numeric_strain": sum(
            1 for r in joined if r.get("approx_fracture_strain_percent") is not None
        ),
        "rules": [
            "Use fracture strain as the available numeric property target (not UTS).",
            "Values are condition-level and shared across images of that condition.",
            "1200C currently has fracture_type only; no numeric strain in PDF.",
            "Do not invent UTS or stress-strain curve points.",
        ],
        "suggested_model_heads": [
            "classification: fracture_type or condition/temperature",
            "regression: approx_fracture_strain_percent (condition-level exploratory)",
        ],
        "inputs_ready": {
            "condition_level_properties": str((out_dir / "condition_level_properties.csv").resolve()),
            "selected_images_with_properties": str(
                (out_dir / "selected_images_with_properties.csv").resolve()
            )
            if joined
            else None,
            "graph_embeddings_index": str(graph_embeddings_index_csv)
            if graph_embeddings_index_csv and Path(graph_embeddings_index_csv).exists()
            else None,
            "stress_strain_catalogue": str(stress_strain_catalogue_json)
            if catalogue is not None
            else None,
        },
    }
    write_json(out_dir / "property_link_plan.json", plan)
    return plan
