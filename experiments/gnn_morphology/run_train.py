#!/usr/bin/env python
"""Morphology learning on CPU/CUDA: TinyViT embeddings -> MLP vs GraphSAGE.

Requires a completed audit with selected_images.csv (run_audit.py first).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

import torch

from gnn_morphology.features import extract_selected_embeddings
from gnn_morphology.graphs import build_graphs_from_embeddings
from gnn_morphology.properties import write_property_link_scaffold
from gnn_morphology.splits import make_splits
from gnn_morphology.train_eval import train_graphsage, train_mlp
from gnn_morphology.utils import (
    ensure_dir,
    load_config,
    package_versions,
    resolve_path,
    set_seed,
    write_json,
)


def pick_device(cfg_device: str) -> str:
    if cfg_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return cfg_device


def run_train(config_path: Path | None = None) -> dict:
    cfg = load_config(config_path)
    set_seed(int(cfg["experiment"]["random_seed"]))
    device = pick_device(cfg["reproducibility"]["device"])

    data_dir = resolve_path(cfg, "output_data_dir")
    audit_dir = resolve_path(cfg, "audit_dir")
    graphs_dir = ensure_dir(resolve_path(cfg, "graphs_dir"))
    splits_dir = ensure_dir(resolve_path(cfg, "splits_dir"))
    outputs_dir = ensure_dir(resolve_path(cfg, "outputs_dir"))
    emb_dir = ensure_dir(data_dir / "embeddings")
    train_out = ensure_dir(outputs_dir / "training")

    selected_csv = data_dir / "selected_images.csv"
    if not selected_csv.exists():
        raise FileNotFoundError(
            f"Missing {selected_csv}. Run `python run_audit.py` first and accept the selected scale."
        )
    scale_json = audit_dir / "selected_scale.json"
    if scale_json.exists():
        import json

        scale_report = json.loads(scale_json.read_text(encoding="utf-8"))
        if scale_report.get("selection_status") != "ok":
            raise RuntimeError(
                f"Audit scale selection status={scale_report.get('selection_status')}; refusing training."
            )

    write_json(outputs_dir / "package_versions_train.json", package_versions())

    ckpt = Path(cfg["tinyvit"]["checkpoint"])
    grid = tuple(cfg["tinyvit"]["node_grid"])
    print(f"[1/6] Extracting frozen TinyViT features on {device} ...")
    emb_meta = extract_selected_embeddings(
        selected_csv=selected_csv,
        checkpoint=ckpt,
        out_dir=emb_dir,
        device=device,
        input_size=int(cfg["tinyvit"]["input_size"]),
        grid=grid,
        crop_databar=bool(cfg["dataset_preparation"]["preprocessing"]["crop_databar_for_model_input"]),
        expected_channels=int(cfg["tinyvit"]["expected_feature_channels"]),
    )
    print(f"  embeddings: {emb_meta}")

    print("[2/6] Building 8-neighbour morphology graphs ...")
    graph_meta = build_graphs_from_embeddings(
        embeddings_index_csv=emb_dir / "embeddings_index.csv",
        out_dir=graphs_dir,
        grid=grid,
        self_loops=True,
    )
    print(f"  graphs: {graph_meta}")
    if not graph_meta.get("all_valid", False):
        raise RuntimeError("Graph validation failed; see graphs_index.csv")

    print("[3/6] Creating splits ...")
    split_meta = make_splits(
        graphs_index_csv=graphs_dir / "graphs_index.csv",
        out_dir=splits_dir,
        ratios=tuple(cfg["splits"]["ratios"]),
        seed=int(cfg["experiment"]["random_seed"]),
        duplicate_csv=audit_dir / "duplicate_groups.csv",
    )
    print(f"  splits: {split_meta['counts']}")

    tp = cfg["training_placeholders"]
    print("[4/6] Training TinyViT + MLP baseline ...")
    mlp_summary = train_mlp(
        splits_csv=splits_dir / "splits.csv",
        out_dir=train_out / "mlp",
        device=device,
        epochs=int(tp["mlp_baseline"]["epochs"]),
        lr=float(tp["mlp_baseline"]["lr"]),
        hidden_dims=tuple(tp["mlp_baseline"]["hidden_dims"]),
        dropout=float(tp["mlp_baseline"]["dropout"]),
        seed=int(cfg["experiment"]["random_seed"]),
    )

    print("[5/6] Training TinyViT + GraphSAGE ...")
    sage_summary = train_graphsage(
        splits_csv=splits_dir / "splits.csv",
        out_dir=train_out / "graphsage",
        device=device,
        epochs=int(tp["graphsage"]["epochs"]),
        lr=float(tp["graphsage"]["lr"]),
        hidden_dim=int(tp["graphsage"]["hidden_dim"]),
        dropout=float(tp["graphsage"]["dropout"]),
        seed=int(cfg["experiment"]["random_seed"]),
    )

    print("[6/6] Writing property-link scaffold ...")
    prop_plan = write_property_link_scaffold(
        out_dir=outputs_dir / "property_links",
        condition_properties_yaml=Path(__file__).resolve().parent
        / "configs"
        / "condition_properties.yaml",
        selected_csv=selected_csv,
        graph_embeddings_index_csv=train_out / "graphsage" / "graph_embeddings_index.csv",
        stress_strain_catalogue_json=audit_dir / "stress_strain" / "stress_strain_catalogue.json",
    )

    comparison = {
        "device": device,
        "n_selected_images": emb_meta["n_images"],
        "tinyvit_checkpoint": str(ckpt),
        "head_bypassed": True,
        "backbone_frozen": True,
        "mlp": {
            "param_count": mlp_summary["param_count"],
            "duration_sec": mlp_summary["duration_sec"],
            "test": mlp_summary["metrics"]["test"],
            "val": mlp_summary["metrics"]["val"],
        },
        "graphsage": {
            "param_count": sage_summary["param_count"],
            "duration_sec": sage_summary["duration_sec"],
            "test": sage_summary["metrics"]["test"],
            "val": sage_summary["metrics"]["val"],
        },
        "specimen_generalisation": "not_claimable_specimen_ids_unavailable",
        "property_link_plan": prop_plan["status"],
    }
    write_json(outputs_dir / "experiment_comparison.json", comparison)

    def _fmt(block, name):
        t = block["test"]
        return (
            f"{name}: test_acc={t['accuracy']:.3f} macro_f1={t['macro_f1']:.3f} "
            f"params={block['param_count']} time={block['duration_sec']:.1f}s"
        )

    text = "\n".join(
        [
            "=== Morphology Learning Summary ===",
            f"Device: {device}",
            f"Images: {emb_meta['n_images']} @ selected scale",
            f"TinyViT: frozen headless {cfg['tinyvit']['architecture']}",
            _fmt(comparison["mlp"], "MLP"),
            _fmt(comparison["graphsage"], "GraphSAGE"),
            f"Property linking: {prop_plan['status']} (condition-level scaffold only)",
            "Note: without specimen IDs this is exploratory condition distinction.",
        ]
    )
    (outputs_dir / "experiment_comparison.txt").write_text(text, encoding="utf-8")
    print(text)
    return comparison


def main():
    parser = argparse.ArgumentParser(description="TinyViT morphology + GraphSAGE training")
    parser.add_argument(
        "--config",
        type=Path,
        default=PACKAGE_ROOT / "configs" / "experiment_config.yaml",
    )
    args = parser.parse_args()
    run_train(args.config)


if __name__ == "__main__":
    main()
