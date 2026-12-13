"""Validation / test evaluation helpers for notebook and scripts."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_fscore_support,
    r2_score,
)

from .conditions import CONDITION_ORDER
from .models import GraphSAGEClassifier, GraphSAGEPropertyModel, TinyViTMLPClassifier
from .property_train import FRACTURE_TYPES, _attach_targets, _load_property_map
from .utils import ensure_dir, write_csv, write_json


def _load_graph(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _load_splits(splits_csv: Path) -> dict[str, list[dict[str, Any]]]:
    rows = list(csv.DictReader(Path(splits_csv).open(encoding="utf-8")))
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        out[r["split"]].append(r)
    return out


@torch.no_grad()
def evaluate_condition_classifier(
    model_type: str,
    checkpoint: Path,
    splits_csv: Path,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate MLP or GraphSAGE condition classifier on val and test."""
    splits = _load_splits(splits_csv)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)

    if model_type == "mlp":
        model = TinyViTMLPClassifier(
            in_dim=int(ckpt["in_dim"]),
            hidden_dims=tuple(ckpt.get("hidden_dims", (256, 128))),
            dropout=float(ckpt.get("dropout", 0.3)),
            num_classes=len(CONDITION_ORDER),
        )
    elif model_type == "graphsage":
        model = GraphSAGEClassifier(
            in_dim=int(ckpt["in_dim"]),
            hidden_dim=int(ckpt.get("hidden_dim", 128)),
            dropout=float(ckpt.get("dropout", 0.3)),
            num_classes=len(CONDITION_ORDER),
        )
    else:
        raise ValueError(model_type)

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    report: dict[str, Any] = {"model_type": model_type, "checkpoint": str(checkpoint), "splits": {}}
    for split_name in ("val", "test"):
        ys, preds = [], []
        for r in splits[split_name]:
            g = _load_graph(r["graph_path"])
            if model_type == "mlp":
                logits = model(g["global_embedding"].to(device).unsqueeze(0))
            else:
                logits = model(g["x"].to(device), g["edge_index"].to(device)).unsqueeze(0)
            ys.append(int(g["y"]))
            preds.append(int(logits.argmax(dim=1).item()))

        prec, rec, f1, support = precision_recall_fscore_support(
            ys, preds, labels=list(range(len(CONDITION_ORDER))), zero_division=0
        )
        report["splits"][split_name] = {
            "n": len(ys),
            "accuracy": float(accuracy_score(ys, preds)),
            "macro_f1": float(f1_score(ys, preds, average="macro", zero_division=0)),
            "per_class_precision": {c: float(prec[i]) for i, c in enumerate(CONDITION_ORDER)},
            "per_class_recall": {c: float(rec[i]) for i, c in enumerate(CONDITION_ORDER)},
            "per_class_f1": {c: float(f1[i]) for i, c in enumerate(CONDITION_ORDER)},
            "support": {c: int(support[i]) for i, c in enumerate(CONDITION_ORDER)},
            "confusion_matrix": confusion_matrix(
                ys, preds, labels=list(range(len(CONDITION_ORDER)))
            ).tolist(),
            "classification_report": classification_report(
                ys,
                preds,
                target_names=list(CONDITION_ORDER),
                zero_division=0,
                output_dict=True,
            ),
        }
    return report


@torch.no_grad()
def evaluate_property_model(
    checkpoint: Path,
    splits_csv: Path,
    properties_csv: Path,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate multi-head property model on val and test."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = GraphSAGEPropertyModel(
        in_dim=int(ckpt["in_dim"]),
        hidden_dim=int(ckpt.get("hidden_dim", 128)),
        n_conditions=len(CONDITION_ORDER),
        n_fracture_types=len(FRACTURE_TYPES),
        dropout=float(ckpt.get("dropout", 0.3)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    prop_map = _load_property_map(properties_csv)
    raw = _load_splits(splits_csv)
    splits = {k: _attach_targets(v, prop_map) for k, v in raw.items()}

    report: dict[str, Any] = {
        "model_type": "graphsage_property_multihead",
        "checkpoint": str(checkpoint),
        "targets": ckpt.get("targets"),
        "excluded_targets": ckpt.get("excluded_targets"),
        "label_level": ckpt.get("label_level"),
        "splits": {},
        "prediction_rows": [],
    }

    for split_name in ("val", "test"):
        cond_y, cond_p = [], []
        frac_y, frac_p = [], []
        strain_y, strain_p = [], []
        for r in splits[split_name]:
            g = _load_graph(r["graph_path"])
            out = model(g["x"].to(device), g["edge_index"].to(device))
            cy = r["condition_y"]
            cp = int(out["condition_logits"].argmax().item())
            fy = r["fracture_y"]
            fp = int(out["fracture_type_logits"].argmax().item())
            cond_y.append(cy)
            cond_p.append(cp)
            frac_y.append(fy)
            frac_p.append(fp)

            row = {
                "image_id": r["image_id"],
                "split": split_name,
                "condition_true": CONDITION_ORDER[cy],
                "condition_pred": CONDITION_ORDER[cp],
                "fracture_type_true": FRACTURE_TYPES[fy],
                "fracture_type_pred": FRACTURE_TYPES[fp],
                "strain_true": r["strain"],
                "strain_pred": None,
                "has_strain_target": r["has_strain"],
            }
            if r["has_strain"]:
                sp = float(out["strain_pred"].item())
                strain_y.append(float(r["strain"]))
                strain_p.append(sp)
                row["strain_pred"] = sp
            report["prediction_rows"].append(row)

        prec_c, rec_c, f1_c, support_c = precision_recall_fscore_support(
            cond_y, cond_p, labels=list(range(len(CONDITION_ORDER))), zero_division=0
        )
        prec_f, rec_f, f1_f, support_f = precision_recall_fscore_support(
            frac_y, frac_p, labels=list(range(len(FRACTURE_TYPES))), zero_division=0
        )
        split_metrics: dict[str, Any] = {
            "n": len(cond_y),
            "condition": {
                "accuracy": float(accuracy_score(cond_y, cond_p)),
                "macro_f1": float(f1_score(cond_y, cond_p, average="macro", zero_division=0)),
                "per_class_precision": {c: float(prec_c[i]) for i, c in enumerate(CONDITION_ORDER)},
                "per_class_recall": {c: float(rec_c[i]) for i, c in enumerate(CONDITION_ORDER)},
                "per_class_f1": {c: float(f1_c[i]) for i, c in enumerate(CONDITION_ORDER)},
                "support": {c: int(support_c[i]) for i, c in enumerate(CONDITION_ORDER)},
                "confusion_matrix": confusion_matrix(
                    cond_y, cond_p, labels=list(range(len(CONDITION_ORDER)))
                ).tolist(),
            },
            "fracture_type": {
                "accuracy": float(accuracy_score(frac_y, frac_p)),
                "macro_f1": float(f1_score(frac_y, frac_p, average="macro", zero_division=0)),
                "per_class_precision": {c: float(prec_f[i]) for i, c in enumerate(FRACTURE_TYPES)},
                "per_class_recall": {c: float(rec_f[i]) for i, c in enumerate(FRACTURE_TYPES)},
                "per_class_f1": {c: float(f1_f[i]) for i, c in enumerate(FRACTURE_TYPES)},
                "support": {c: int(support_f[i]) for i, c in enumerate(FRACTURE_TYPES)},
                "confusion_matrix": confusion_matrix(
                    frac_y, frac_p, labels=list(range(len(FRACTURE_TYPES)))
                ).tolist(),
            },
            "strain": {
                "n": len(strain_y),
                "mae": float(mean_absolute_error(strain_y, strain_p)) if strain_y else None,
                "r2": float(r2_score(strain_y, strain_p)) if len(strain_y) >= 2 else None,
            },
        }
        report["splits"][split_name] = split_metrics

    return report


def save_evaluation_bundle(report: dict[str, Any], out_dir: Path, stem: str) -> Path:
    out_dir = ensure_dir(Path(out_dir))
    json_path = out_dir / f"{stem}_val_test_metrics.json"
    payload = {k: v for k, v in report.items() if k != "prediction_rows"}
    write_json(json_path, payload)
    if report.get("prediction_rows"):
        write_csv(out_dir / f"{stem}_val_test_predictions.csv", report["prediction_rows"])
    return json_path
