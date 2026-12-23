"""Minimal evaluation: macro-F1 + per-label confusion matrices only."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from fracture_representation.four_way_benchmark.data import LABEL_NAMES


def evaluate_multilabel(
    Y_true: np.ndarray,
    Y_prob: np.ndarray,
    threshold: float = 0.5,
    available_labels: np.ndarray | None = None,
) -> dict:
    from sklearn.metrics import confusion_matrix, f1_score

    Y_true = np.asarray(Y_true)
    Y_prob = np.asarray(Y_prob)
    if available_labels is None:
        available_labels = np.ones(Y_true.shape[1], dtype=bool)
    Y_pred = np.zeros_like(Y_true, dtype=np.int64)
    for j in range(Y_true.shape[1]):
        if available_labels[j] and not np.isnan(Y_prob[:, j]).any():
            Y_pred[:, j] = (Y_prob[:, j] >= threshold).astype(np.int64)

    per_label = {}
    f1s = []
    for j, name in enumerate(LABEL_NAMES):
        if not available_labels[j] or np.isnan(Y_prob[:, j]).any():
            per_label[name] = {
                "available": False,
                "f1": None,
                "confusion_matrix": None,
                "note": "unavailable",
            }
            continue
        yt, yp = Y_true[:, j], Y_pred[:, j]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        f1 = float(f1_score(yt, yp, zero_division=0))
        f1s.append(f1)
        per_label[name] = {
            "available": True,
            "f1": f1,
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            },
        }

    avail_idx = [
        j
        for j, a in enumerate(available_labels)
        if a and not np.isnan(Y_prob[:, j]).any()
    ]
    if avail_idx:
        macro_f1 = float(
            f1_score(
                Y_true[:, avail_idx],
                Y_pred[:, avail_idx],
                average="macro",
                zero_division=0,
            )
        )
    else:
        macro_f1 = None

    return {
        "threshold": threshold,
        "macro_f1": macro_f1,
        "per_label": per_label,
        "n_images": int(Y_true.shape[0]),
    }


def write_predictions_csv(
    path: Path,
    image_ids: list[str],
    filenames: list[str],
    Y_true: np.ndarray,
    Y_prob: np.ndarray,
    threshold: float,
    experiment: str,
    split_name: str = "test",
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Y_pred = (Y_prob >= threshold).astype(np.int64)
    rows = []
    for i, image_id in enumerate(image_ids):
        row = {
            "experiment": experiment,
            "split": split_name,
            "image_id": image_id,
            "filename": filenames[i],
        }
        for j, name in enumerate(LABEL_NAMES):
            row[f"actual_{name}"] = int(Y_true[i, j])
            row[f"prob_{name}"] = (
                float(Y_prob[i, j]) if not np.isnan(Y_prob[i, j]) else ""
            )
            row[f"pred_{name}"] = (
                int(Y_pred[i, j]) if not np.isnan(Y_prob[i, j]) else ""
            )
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_simple_metrics(
    path: Path,
    experiment: str,
    metrics: dict,
    extra: dict | None = None,
) -> Path:
    """One-row summary: macro_f1 + classwise f1 + confusion flattened."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "experiment": experiment,
        "n_images": metrics.get("n_images"),
        "macro_f1": metrics.get("macro_f1"),
        "threshold": metrics.get("threshold"),
    }
    if extra:
        row.update(extra)
    for name in LABEL_NAMES:
        entry = metrics.get("per_label", {}).get(name, {})
        row[f"f1_{name}"] = entry.get("f1")
        cm = entry.get("confusion_matrix") or {}
        row[f"cm_{name}_tn"] = cm.get("tn")
        row[f"cm_{name}_fp"] = cm.get("fp")
        row[f"cm_{name}_fn"] = cm.get("fn")
        row[f"cm_{name}_tp"] = cm.get("tp")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    path.with_suffix(".json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return path


def write_comparison_table(aggregates: dict[str, dict], output_dir: Path) -> Path:
    path = Path(output_dir) / "metrics" / "four_way_comparison.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for experiment, agg in aggregates.items():
        # Accept either evaluate_multilabel dict or wrapped {metrics, status, note}
        metrics = agg.get("metrics", agg)
        row = {
            "experiment": experiment,
            "status": agg.get("status", "ok"),
            "note": agg.get("note"),
            "n_images": metrics.get("n_images"),
            "macro_f1": metrics.get("macro_f1"),
        }
        for name in LABEL_NAMES:
            entry = metrics.get("per_label", {}).get(name, {})
            row[f"f1_{name}"] = entry.get("f1")
            cm = entry.get("confusion_matrix") or {}
            row[f"cm_{name}"] = (
                f"tn={cm.get('tn')},fp={cm.get('fp')},fn={cm.get('fn')},tp={cm.get('tp')}"
                if cm
                else ""
            )
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (Path(output_dir) / "metrics" / "four_way_comparison.json").write_text(
        json.dumps(aggregates, indent=2), encoding="utf-8"
    )
    return path


# Kept so older imports do not break
def aggregate_fold_metrics(fold_metrics: list[dict]) -> dict:
    vals = [m["macro_f1"] for m in fold_metrics if m.get("macro_f1") is not None]
    return {
        "n_folds": len(fold_metrics),
        "macro_f1_mean": float(np.mean(vals)) if vals else None,
        "macro_f1_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if vals else None),
        "per_label": {},
    }
