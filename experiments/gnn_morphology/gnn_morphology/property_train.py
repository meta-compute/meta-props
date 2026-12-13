"""Multi-head GraphSAGE training: condition + fracture type + fracture strain.

No UTS head. Strain loss is masked when the PDF provides no numeric value.
Labels are condition-level and shared across images of the same condition.
"""

from __future__ import annotations

import csv
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
)

from .conditions import CONDITION_ORDER
from .models import GraphSAGEPropertyModel, count_parameters
from .utils import ensure_dir, write_csv, write_json

FRACTURE_TYPES = ("ductile_dimpled", "brittle_cleavage_mixed")
FRACTURE_TO_INDEX = {k: i for i, k in enumerate(FRACTURE_TYPES)}


def _load_property_map(properties_csv: Path) -> dict[str, dict[str, Any]]:
    out = {}
    with Path(properties_csv).open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            strain = row.get("approx_fracture_strain_percent")
            out[row["image_id"]] = {
                "condition_id": row["condition_id"],
                "fracture_type": row.get("fracture_type"),
                "strain": float(strain) if strain not in (None, "", "None") else None,
                "independent_per_image": row.get("independent_per_image", "False") == "True",
            }
    return out


def _attach_targets(split_rows: list[dict[str, Any]], prop_map: dict[str, dict[str, Any]]):
    attached = []
    for r in split_rows:
        meta = prop_map.get(r["image_id"])
        if meta is None:
            continue
        item = dict(r)
        item["condition_y"] = CONDITION_ORDER.index(meta["condition_id"])
        ft = meta["fracture_type"]
        if ft not in FRACTURE_TO_INDEX:
            continue
        item["fracture_y"] = FRACTURE_TO_INDEX[ft]
        item["strain"] = meta["strain"]
        item["has_strain"] = meta["strain"] is not None
        attached.append(item)
    return attached


def _load_graph(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _metrics_from_batches(
    cond_true,
    cond_pred,
    frac_true,
    frac_pred,
    strain_true,
    strain_pred,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n": len(cond_true),
        "condition_accuracy": float(accuracy_score(cond_true, cond_pred)) if cond_true else None,
        "condition_macro_f1": float(
            f1_score(cond_true, cond_pred, average="macro", zero_division=0)
        )
        if cond_true
        else None,
        "fracture_type_accuracy": float(accuracy_score(frac_true, frac_pred)) if frac_true else None,
        "fracture_type_macro_f1": float(
            f1_score(frac_true, frac_pred, average="macro", zero_division=0)
        )
        if frac_true
        else None,
        "n_strain": len(strain_true),
        "strain_mae": None,
        "strain_r2": None,
    }
    if len(strain_true) >= 2:
        out["strain_mae"] = float(mean_absolute_error(strain_true, strain_pred))
        out["strain_r2"] = float(r2_score(strain_true, strain_pred))
    elif len(strain_true) == 1:
        out["strain_mae"] = float(abs(strain_true[0] - strain_pred[0]))
    return out


@torch.no_grad()
def _eval_property_model(model, rows, device, strain_loss_weight: float):
    model.eval()
    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss()
    cond_true, cond_pred = [], []
    frac_true, frac_pred = [], []
    strain_true, strain_pred = [], []
    losses = []

    for r in rows:
        g = _load_graph(r["graph_path"])
        out = model(g["x"].to(device), g["edge_index"].to(device))
        y_cond = torch.tensor([r["condition_y"]], device=device)
        y_frac = torch.tensor([r["fracture_y"]], device=device)
        loss = ce(out["condition_logits"].unsqueeze(0), y_cond) + ce(
            out["fracture_type_logits"].unsqueeze(0), y_frac
        )
        if r["has_strain"]:
            y_strain = torch.tensor([r["strain"]], device=device, dtype=torch.float32)
            loss = loss + strain_loss_weight * mse(out["strain_pred"].unsqueeze(0), y_strain)
            strain_true.append(float(r["strain"]))
            strain_pred.append(float(out["strain_pred"].item()))
        losses.append(float(loss.item()))
        cond_true.append(r["condition_y"])
        cond_pred.append(int(out["condition_logits"].argmax().item()))
        frac_true.append(r["fracture_y"])
        frac_pred.append(int(out["fracture_type_logits"].argmax().item()))

    metrics = _metrics_from_batches(
        cond_true, cond_pred, frac_true, frac_pred, strain_true, strain_pred
    )
    metrics["loss"] = float(np.mean(losses)) if losses else None
    return metrics


def train_property_heads(
    splits_csv: Path,
    properties_csv: Path,
    out_dir: Path,
    device: str = "cpu",
    epochs: int = 50,
    lr: float = 1e-3,
    hidden_dim: int = 128,
    dropout: float = 0.3,
    strain_loss_weight: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Train shared GraphSAGE with condition, fracture-type, and masked strain heads."""
    torch.manual_seed(seed)
    out_dir = ensure_dir(Path(out_dir))

    prop_map = _load_property_map(properties_csv)
    raw_splits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with Path(splits_csv).open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw_splits[row["split"]].append(row)

    splits = {k: _attach_targets(v, prop_map) for k, v in raw_splits.items()}
    for split_name, rows in splits.items():
        if not rows:
            raise RuntimeError(f"No labelled rows in split={split_name}")

    probe = _load_graph(splits["train"][0]["graph_path"])
    in_dim = int(probe["x"].shape[1])
    model = GraphSAGEPropertyModel(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        n_conditions=len(CONDITION_ORDER),
        n_fracture_types=len(FRACTURE_TYPES),
        dropout=dropout,
    ).to(device)

    # Class weights from training split
    cond_counts = np.zeros(len(CONDITION_ORDER), dtype=np.float64)
    frac_counts = np.zeros(len(FRACTURE_TYPES), dtype=np.float64)
    for r in splits["train"]:
        cond_counts[r["condition_y"]] += 1
        frac_counts[r["fracture_y"]] += 1
    cond_w = torch.tensor(
        cond_counts.sum() / (len(CONDITION_ORDER) * np.maximum(cond_counts, 1.0)),
        dtype=torch.float32,
        device=device,
    )
    frac_w = torch.tensor(
        frac_counts.sum() / (len(FRACTURE_TYPES) * np.maximum(frac_counts, 1.0)),
        dtype=torch.float32,
        device=device,
    )
    ce_cond = nn.CrossEntropyLoss(weight=cond_w)
    ce_frac = nn.CrossEntropyLoss(weight=frac_w)
    mse = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    best = {"score": -1e9, "state": None, "epoch": 0}
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        order = list(splits["train"])
        np.random.shuffle(order)
        train_losses = []
        for r in order:
            g = _load_graph(r["graph_path"])
            opt.zero_grad()
            out = model(g["x"].to(device), g["edge_index"].to(device))
            loss = ce_cond(
                out["condition_logits"].unsqueeze(0),
                torch.tensor([r["condition_y"]], device=device),
            ) + ce_frac(
                out["fracture_type_logits"].unsqueeze(0),
                torch.tensor([r["fracture_y"]], device=device),
            )
            if r["has_strain"]:
                y_strain = torch.tensor([r["strain"]], device=device, dtype=torch.float32)
                loss = loss + strain_loss_weight * mse(
                    out["strain_pred"].unsqueeze(0), y_strain
                )
            loss.backward()
            opt.step()
            train_losses.append(float(loss.item()))

        val_m = _eval_property_model(model, splits["val"], device, strain_loss_weight)
        # Selection score prioritises fracture-type F1 and available strain MAE
        score = (val_m["fracture_type_macro_f1"] or 0.0) + 0.25 * (
            val_m["condition_macro_f1"] or 0.0
        )
        if val_m["strain_mae"] is not None:
            score += max(0.0, 1.0 - val_m["strain_mae"] / 50.0)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "val_loss": val_m["loss"],
                "val_condition_macro_f1": val_m["condition_macro_f1"],
                "val_fracture_type_macro_f1": val_m["fracture_type_macro_f1"],
                "val_strain_mae": val_m["strain_mae"],
                "selection_score": score,
            }
        )
        if score > best["score"]:
            best = {
                "score": score,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "epoch": epoch,
            }

    model.load_state_dict(best["state"])
    duration = time.time() - t0
    ckpt = out_dir / "graphsage_property_best.pt"
    torch.save(
        {
            "model_state_dict": best["state"],
            "epoch": best["epoch"],
            "selection_score": best["score"],
            "in_dim": in_dim,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "strain_loss_weight": strain_loss_weight,
            "conditions": list(CONDITION_ORDER),
            "fracture_types": list(FRACTURE_TYPES),
            "targets": ["condition", "fracture_type", "approx_fracture_strain_percent"],
            "excluded_targets": ["uts_mpa"],
            "label_level": "condition_shared",
        },
        ckpt,
    )

    results = {}
    pred_rows = []
    for split_name in ("train", "val", "test"):
        m = _eval_property_model(model, splits[split_name], device, strain_loss_weight)
        results[split_name] = m
        write_json(out_dir / f"property_{split_name}_metrics.json", m)
        model.eval()
        with torch.no_grad():
            for r in splits[split_name]:
                g = _load_graph(r["graph_path"])
                out = model(g["x"].to(device), g["edge_index"].to(device))
                pred_rows.append(
                    {
                        "image_id": r["image_id"],
                        "split": split_name,
                        "condition_true": CONDITION_ORDER[r["condition_y"]],
                        "condition_pred": CONDITION_ORDER[
                            int(out["condition_logits"].argmax().item())
                        ],
                        "fracture_type_true": FRACTURE_TYPES[r["fracture_y"]],
                        "fracture_type_pred": FRACTURE_TYPES[
                            int(out["fracture_type_logits"].argmax().item())
                        ],
                        "strain_true": r["strain"],
                        "strain_pred": float(out["strain_pred"].item())
                        if r["has_strain"]
                        else None,
                        "has_strain_target": r["has_strain"],
                    }
                )

    write_csv(out_dir / "property_predictions.csv", pred_rows)
    write_csv(out_dir / "property_history.csv", history)
    summary = {
        "model": "graphsage_property_multihead",
        "checkpoint": str(ckpt),
        "best_epoch": best["epoch"],
        "param_count": count_parameters(model),
        "duration_sec": duration,
        "strain_loss_weight": strain_loss_weight,
        "label_level": "condition_shared_not_independent_per_image",
        "targets": {
            "condition": "classification",
            "fracture_type": "classification",
            "approx_fracture_strain_percent": "masked_regression",
            "uts_mpa": "omitted",
        },
        "metrics": results,
        "warning": (
            "Strain/fracture-type labels are condition-level. Metrics are exploratory and "
            "do not establish specimen-independent property prediction."
        ),
    }
    write_json(out_dir / "property_summary.json", summary)
    return summary
