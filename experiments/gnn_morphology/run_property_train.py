#!/usr/bin/env python
"""Train GraphSAGE multi-head property model (no UTS).

Requires:
  - data/splits/splits.csv
  - outputs/property_links/selected_images_with_properties.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

import torch

from gnn_morphology.properties import write_property_link_scaffold
from gnn_morphology.property_train import train_property_heads
from gnn_morphology.utils import ensure_dir, load_config, resolve_path, set_seed, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PACKAGE_ROOT / "configs" / "experiment_config.yaml",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["experiment"]["random_seed"]))
    device = "cuda" if torch.cuda.is_available() and cfg["reproducibility"]["device"] != "cpu" else "cpu"
    if cfg["reproducibility"]["device"] not in ("auto", "cpu", "cuda"):
        device = cfg["reproducibility"]["device"]
    if cfg["reproducibility"]["device"] == "cpu":
        device = "cpu"
    elif cfg["reproducibility"]["device"] == "cuda":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    data_dir = resolve_path(cfg, "output_data_dir")
    audit_dir = resolve_path(cfg, "audit_dir")
    splits_dir = resolve_path(cfg, "splits_dir")
    outputs_dir = ensure_dir(resolve_path(cfg, "outputs_dir"))
    prop_dir = ensure_dir(outputs_dir / "property_links")

    # Refresh property joins from PDF-backed condition table
    write_property_link_scaffold(
        out_dir=prop_dir,
        condition_properties_yaml=PACKAGE_ROOT / "configs" / "condition_properties.yaml",
        selected_csv=data_dir / "selected_images.csv",
        graph_embeddings_index_csv=outputs_dir
        / "training"
        / "graphsage"
        / "graph_embeddings_index.csv",
        stress_strain_catalogue_json=audit_dir
        / "stress_strain"
        / "stress_strain_catalogue.json",
    )

    splits_csv = splits_dir / "splits.csv"
    props_csv = prop_dir / "selected_images_with_properties.csv"
    if not splits_csv.exists():
        raise FileNotFoundError(f"Missing {splits_csv}; run audit/train graph stage first.")
    if not props_csv.exists():
        raise FileNotFoundError(f"Missing {props_csv}")

    tp = cfg.get("property_heads", {})
    summary = train_property_heads(
        splits_csv=splits_csv,
        properties_csv=props_csv,
        out_dir=outputs_dir / "training" / "property_heads",
        device=device,
        epochs=int(tp.get("epochs", cfg["training_placeholders"]["graphsage"]["epochs"])),
        lr=float(tp.get("lr", cfg["training_placeholders"]["graphsage"]["lr"])),
        hidden_dim=int(tp.get("hidden_dim", cfg["training_placeholders"]["graphsage"]["hidden_dim"])),
        dropout=float(tp.get("dropout", cfg["training_placeholders"]["graphsage"]["dropout"])),
        strain_loss_weight=float(tp.get("strain_loss_weight", 0.05)),
        seed=int(cfg["experiment"]["random_seed"]),
    )

    write_json(outputs_dir / "property_train_summary.json", summary)
    test = summary["metrics"]["test"]
    print("=== Property multi-head training ===")
    print(f"device: {device}")
    print(f"params: {summary['param_count']}")
    print(f"test condition macro-F1: {test['condition_macro_f1']}")
    print(f"test fracture-type macro-F1: {test['fracture_type_macro_f1']}")
    print(f"test strain MAE: {test['strain_mae']} (n={test['n_strain']})")
    print(f"warning: {summary['warning']}")
    print(f"checkpoint: {summary['checkpoint']}")


if __name__ == "__main__":
    main()
