"""Train/evaluate MLP baseline and GraphSAGE on identical splits."""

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
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from .conditions import CONDITION_ORDER
from .models import GraphSAGEClassifier, TinyViTMLPClassifier, count_parameters
from .utils import ensure_dir, write_csv, write_json


def _load_split_rows(splits_csv: Path) -> dict[str, list[dict[str, Any]]]:
    rows = list(csv.DictReader(Path(splits_csv).open(encoding="utf-8")))
    out = defaultdict(list)
    for r in rows:
        out[r["split"]].append(r)
    return out


def _class_weights(train_rows: list[dict[str, Any]], num_classes: int = 3) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for r in train_rows:
        counts[int(r["y"])] += 1
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (num_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


def _load_graph(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


@torch.no_grad()
def _eval_mlp(model, rows, device):
    model.eval()
    ys, preds, losses = [], [], []
    criterion = nn.CrossEntropyLoss()
    for r in rows:
        g = _load_graph(r["graph_path"])
        x = g["global_embedding"].to(device).unsqueeze(0)
        y = torch.tensor([g["y"]], device=device)
        logits = model(x)
        losses.append(float(criterion(logits, y)))
        pred = int(logits.argmax(dim=1).item())
        ys.append(int(g["y"]))
        preds.append(pred)
    return ys, preds, float(np.mean(losses)) if losses else None


@torch.no_grad()
def _eval_sage(model, rows, device):
    model.eval()
    ys, preds, losses = [], [], []
    criterion = nn.CrossEntropyLoss()
    for r in rows:
        g = _load_graph(r["graph_path"])
        x = g["x"].to(device)
        edge_index = g["edge_index"].to(device)
        y = torch.tensor([g["y"]], device=device)
        logits = model(x, edge_index).unsqueeze(0)
        losses.append(float(criterion(logits, y)))
        pred = int(logits.argmax(dim=1).item())
        ys.append(int(g["y"]))
        preds.append(pred)
    return ys, preds, float(np.mean(losses)) if losses else None


def _metrics(ys, preds) -> dict[str, Any]:
    prec, rec, f1, _ = precision_recall_fscore_support(
        ys, preds, labels=list(range(len(CONDITION_ORDER))), zero_division=0
    )
    cm = confusion_matrix(ys, preds, labels=list(range(len(CONDITION_ORDER))))
    return {
        "accuracy": float(accuracy_score(ys, preds)) if ys else None,
        "macro_f1": float(f1_score(ys, preds, average="macro", zero_division=0)) if ys else None,
        "per_class_precision": {c: float(prec[i]) for i, c in enumerate(CONDITION_ORDER)},
        "per_class_recall": {c: float(rec[i]) for i, c in enumerate(CONDITION_ORDER)},
        "per_class_f1": {c: float(f1[i]) for i, c in enumerate(CONDITION_ORDER)},
        "confusion_matrix": cm.tolist(),
        "classes": list(CONDITION_ORDER),
    }


def train_mlp(
    splits_csv: Path,
    out_dir: Path,
    device: str = "cpu",
    epochs: int = 50,
    lr: float = 1e-3,
    hidden_dims=(256, 128),
    dropout: float = 0.3,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    out_dir = ensure_dir(Path(out_dir))
    splits = _load_split_rows(splits_csv)
    probe = _load_graph(splits["train"][0]["graph_path"])
    in_dim = int(probe["global_embedding"].numel())
    model = TinyViTMLPClassifier(in_dim, hidden_dims=hidden_dims, dropout=dropout).to(device)
    weights = _class_weights(splits["train"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    best = {"val_macro_f1": -1.0, "state": None, "epoch": 0}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        order = list(splits["train"])
        np.random.shuffle(order)
        for r in order:
            g = _load_graph(r["graph_path"])
            x = g["global_embedding"].to(device).unsqueeze(0)
            y = torch.tensor([g["y"]], device=device)
            opt.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            train_losses.append(float(loss.item()))
        ys_v, preds_v, val_loss = _eval_mlp(model, splits["val"], device)
        val_m = _metrics(ys_v, preds_v)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "val_loss": val_loss,
                "val_accuracy": val_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
            }
        )
        if (val_m["macro_f1"] or -1) > best["val_macro_f1"]:
            best = {
                "val_macro_f1": val_m["macro_f1"] or -1,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "epoch": epoch,
            }

    model.load_state_dict(best["state"])
    duration = time.time() - t0
    ckpt_path = out_dir / "mlp_best.pt"
    torch.save(
        {
            "model_state_dict": best["state"],
            "epoch": best["epoch"],
            "val_macro_f1": best["val_macro_f1"],
            "in_dim": in_dim,
            "hidden_dims": list(hidden_dims),
            "dropout": dropout,
            "classes": list(CONDITION_ORDER),
        },
        ckpt_path,
    )

    results = {}
    for split_name in ("train", "val", "test"):
        ys, preds, loss = _eval_mlp(model, splits[split_name], device)
        m = _metrics(ys, preds)
        m["loss"] = loss
        results[split_name] = m
        write_json(out_dir / f"mlp_{split_name}_metrics.json", m)

    write_csv(out_dir / "mlp_history.csv", history)
    summary = {
        "model": "tinyvit_mlp",
        "checkpoint": str(ckpt_path),
        "best_epoch": best["epoch"],
        "param_count": count_parameters(model),
        "duration_sec": duration,
        "class_weights": weights.detach().cpu().tolist(),
        "metrics": results,
        "history": history,
    }
    write_json(out_dir / "mlp_summary.json", summary)
    return summary


def train_graphsage(
    splits_csv: Path,
    out_dir: Path,
    device: str = "cpu",
    epochs: int = 50,
    lr: float = 1e-3,
    hidden_dim: int = 128,
    dropout: float = 0.3,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    out_dir = ensure_dir(Path(out_dir))
    splits = _load_split_rows(splits_csv)
    probe = _load_graph(splits["train"][0]["graph_path"])
    in_dim = int(probe["x"].shape[1])
    model = GraphSAGEClassifier(in_dim, hidden_dim=hidden_dim, dropout=dropout).to(device)
    weights = _class_weights(splits["train"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    best = {"val_macro_f1": -1.0, "state": None, "epoch": 0}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        order = list(splits["train"])
        np.random.shuffle(order)
        for r in order:
            g = _load_graph(r["graph_path"])
            x = g["x"].to(device)
            edge_index = g["edge_index"].to(device)
            y = torch.tensor([g["y"]], device=device)
            opt.zero_grad()
            logits = model(x, edge_index).unsqueeze(0)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            train_losses.append(float(loss.item()))
        ys_v, preds_v, val_loss = _eval_sage(model, splits["val"], device)
        val_m = _metrics(ys_v, preds_v)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "val_loss": val_loss,
                "val_accuracy": val_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
            }
        )
        if (val_m["macro_f1"] or -1) > best["val_macro_f1"]:
            best = {
                "val_macro_f1": val_m["macro_f1"] or -1,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "epoch": epoch,
            }

    model.load_state_dict(best["state"])
    duration = time.time() - t0
    ckpt_path = out_dir / "graphsage_best.pt"
    torch.save(
        {
            "model_state_dict": best["state"],
            "epoch": best["epoch"],
            "val_macro_f1": best["val_macro_f1"],
            "in_dim": in_dim,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "classes": list(CONDITION_ORDER),
        },
        ckpt_path,
    )

    results = {}
    graph_emb_rows = []
    for split_name in ("train", "val", "test"):
        ys, preds, loss = _eval_sage(model, splits[split_name], device)
        m = _metrics(ys, preds)
        m["loss"] = loss
        results[split_name] = m
        write_json(out_dir / f"graphsage_{split_name}_metrics.json", m)
        # Save graph-level morphology embeddings for later property linking
        model.eval()
        with torch.no_grad():
            for r in splits[split_name]:
                g = _load_graph(r["graph_path"])
                emb = model.graph_embedding(g["x"].to(device), g["edge_index"].to(device)).cpu()
                emb_path = out_dir / "graph_embeddings" / f"{g['image_id']}.pt"
                ensure_dir(emb_path.parent)
                torch.save(
                    {
                        "image_id": g["image_id"],
                        "condition": g["condition"],
                        "split": split_name,
                        "graph_embedding": emb,
                        "source_path": g["source_path"],
                        "property_link_ready": True,
                        "note": (
                            "Morphology graph embedding for structure-property analysis. "
                            "Do not invent per-image stress-strain labels from condition-level curves."
                        ),
                    },
                    emb_path,
                )
                graph_emb_rows.append(
                    {
                        "image_id": g["image_id"],
                        "condition": g["condition"],
                        "split": split_name,
                        "embedding_path": str(emb_path.resolve()),
                        "embedding_dim": int(emb.numel()),
                    }
                )

    write_csv(out_dir / "graphsage_history.csv", history)
    write_csv(out_dir / "graph_embeddings_index.csv", graph_emb_rows)
    summary = {
        "model": "tinyvit_graphsage",
        "checkpoint": str(ckpt_path),
        "best_epoch": best["epoch"],
        "param_count": count_parameters(model),
        "duration_sec": duration,
        "class_weights": weights.detach().cpu().tolist(),
        "metrics": results,
        "history": history,
    }
    write_json(out_dir / "graphsage_summary.json", summary)
    return summary
