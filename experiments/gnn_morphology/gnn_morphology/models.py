"""MLP baseline and pure-PyTorch GraphSAGE (no torch-geometric required)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyViTMLPClassifier(nn.Module):
    """Image-level MLP on frozen TinyViT global embeddings."""

    def __init__(self, in_dim: int, hidden_dims=(256, 128), num_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, global_embedding: torch.Tensor) -> torch.Tensor:
        return self.net(global_embedding)


class SAGEConv(nn.Module):
    """Mean-aggregation GraphSAGE convolution with self features."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # x: [N, F], edge_index: [2, E]
        src, dst = edge_index
        n = x.size(0)
        # mean neighbourhood aggregation
        neigh_sum = torch.zeros_like(x)
        deg = torch.zeros(n, device=x.device, dtype=x.dtype)
        neigh_sum.index_add_(0, dst, x[src])
        deg.index_add_(0, dst, torch.ones(dst.numel(), device=x.device, dtype=x.dtype))
        deg = deg.clamp_min(1.0).unsqueeze(-1)
        neigh_mean = neigh_sum / deg
        return self.lin_self(x) + self.lin_neigh(neigh_mean)


class GraphSAGEEncoder(nn.Module):
    """Two-layer GraphSAGE + global mean pool."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.dropout = dropout
        self.out_dim = hidden_dim

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.conv2(h, edge_index))
        return h.mean(dim=0)


class GraphSAGEClassifier(nn.Module):
    """Two-layer GraphSAGE + global mean pool + 3-class condition head.

    Keeps flat `conv1`/`conv2` keys for compatibility with earlier checkpoints.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 128, num_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.dropout = dropout
        self.head = nn.Linear(hidden_dim, num_classes)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.conv2(h, edge_index))
        return h.mean(dim=0)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x, edge_index))

    def graph_embedding(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encode(x, edge_index)


class GraphSAGEPropertyModel(nn.Module):
    """Shared GraphSAGE encoder with condition, fracture-type, and strain heads.

    UTS head is intentionally omitted until measured values exist.
    Strain regression is masked when the target is missing (e.g. 1200C).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        n_conditions: int = 3,
        n_fracture_types: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.encoder = GraphSAGEEncoder(in_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.condition_head = nn.Linear(hidden_dim, n_conditions)
        self.fracture_type_head = nn.Linear(hidden_dim, n_fracture_types)
        self.strain_head = nn.Linear(hidden_dim, 1)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> dict[str, torch.Tensor]:
        g = self.encode(x, edge_index)
        return {
            "graph_embedding": g,
            "condition_logits": self.condition_head(g),
            "fracture_type_logits": self.fracture_type_head(g),
            "strain_pred": self.strain_head(g).squeeze(-1),
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
