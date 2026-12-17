"""Shared multi-label MLP head + fold training for experiments 1–3."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fracture_representation.four_way_benchmark.data import LABEL_NAMES
from fracture_representation.mil_morphology import pick_device


class MultiLabelMLP(nn.Module):
    def __init__(self, input_dim: int, n_labels: int = 4, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_labels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def positive_weights_from_train(Y_train: np.ndarray) -> torch.Tensor:
    """pos_weight = n_neg/n_pos per label from training fold only."""
    weights = []
    for j in range(Y_train.shape[1]):
        pos = float((Y_train[:, j] == 1).sum())
        neg = float((Y_train[:, j] == 0).sum())
        if pos <= 0:
            weights.append(1.0)
        else:
            weights.append(neg / pos)
    return torch.tensor(weights, dtype=torch.float32)


def train_multilabel_head(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    checkpoint_path: Path,
    device: str | None = None,
    hidden: int = 128,
    dropout: float = 0.3,
    epochs: int = 40,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    seed: int = 42,
) -> dict:
    """Train MLP on frozen image embeddings. Early-stop on val BCE."""
    device = pick_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = MultiLabelMLP(X_train.shape[1], n_labels=Y_train.shape[1], hidden=hidden, dropout=dropout)
    model.to(device)
    pos_weight = positive_weights_from_train(Y_train).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_ds = TensorDataset(
        torch.from_numpy(X_train.astype(np.float32)),
        torch.from_numpy(Y_train.astype(np.float32)),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val.astype(np.float32)),
        torch.from_numpy(Y_val.astype(np.float32)),
    )
    train_loader = DataLoader(train_ds, batch_size=min(16, len(train_ds)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(16, len(val_ds)), shuffle=False)

    best_val = float("inf")
    best_state = None
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optim.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_losses.append(float(criterion(model(xb), yb).item()))
        tr = float(np.mean(train_losses)) if train_losses else float("nan")
        va = float(np.mean(val_losses)) if val_losses else float("nan")
        history.append({"epoch": epoch, "train_loss": tr, "val_loss": va})
        if va < best_val - 1e-6:
            best_val = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "input_dim": int(X_train.shape[1]),
            "n_labels": int(Y_train.shape[1]),
            "label_names": list(LABEL_NAMES),
            "hidden": hidden,
            "dropout": dropout,
            "best_val_loss": best_val,
            "pos_weight": pos_weight.detach().cpu().tolist(),
            "history": history,
        },
        checkpoint_path,
    )

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_val.astype(np.float32)).to(device))
        probs = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
    return {
        "checkpoint": str(checkpoint_path),
        "best_val_loss": best_val,
        "history": history,
        "val_probs": probs,
        "pos_weight": pos_weight.detach().cpu().tolist(),
    }


@torch.no_grad()
def predict_multilabel_head(
    checkpoint_path: Path,
    X: np.ndarray,
    device: str | None = None,
) -> np.ndarray:
    device = pick_device(device)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = MultiLabelMLP(
        payload["input_dim"],
        n_labels=payload["n_labels"],
        hidden=payload.get("hidden", 128),
        dropout=payload.get("dropout", 0.3),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    logits = model(torch.from_numpy(X.astype(np.float32)).to(device))
    return torch.sigmoid(logits).cpu().numpy().astype(np.float64)
