"""Build undirected 8-neighbour spatial graphs from TinyViT node features."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch

from .utils import ensure_dir, write_csv, write_json


def grid_edge_index(grid_h: int, grid_w: int, self_loops: bool = True) -> torch.Tensor:
    """Return COO edge_index [2, E] for an undirected 8-neighbour grid."""
    edges: set[tuple[int, int]] = set()
    for r in range(grid_h):
        for c in range(grid_w):
            i = r * grid_w + c
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        if self_loops:
                            edges.add((i, i))
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < grid_h and 0 <= cc < grid_w:
                        j = rr * grid_w + cc
                        edges.add((i, j))
                        edges.add((j, i))
    src, dst = zip(*sorted(edges))
    return torch.tensor([src, dst], dtype=torch.long)


def validate_graph(x: torch.Tensor, edge_index: torch.Tensor, expected_nodes: int) -> list[str]:
    issues = []
    if x.ndim != 2:
        issues.append(f"node_features ndim={x.ndim}")
    if x.shape[0] != expected_nodes:
        issues.append(f"n_nodes={x.shape[0]} expected={expected_nodes}")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        issues.append(f"bad edge_index shape {tuple(edge_index.shape)}")
    if edge_index.numel() and int(edge_index.max()) >= x.shape[0]:
        issues.append("edge_index references missing node")
    # connectivity: every node should have degree >= 1 if self-loops
    n = x.shape[0]
    deg = torch.zeros(n, dtype=torch.long)
    deg.scatter_add_(0, edge_index[0], torch.ones(edge_index.shape[1], dtype=torch.long))
    if int((deg == 0).sum()) > 0:
        issues.append("disconnected_nodes_without_edges")
    return issues


def build_graphs_from_embeddings(
    embeddings_index_csv: Path,
    out_dir: Path,
    grid: tuple[int, int] = (4, 4),
    self_loops: bool = True,
) -> dict[str, Any]:
    out_dir = ensure_dir(Path(out_dir))
    edge_index = grid_edge_index(grid[0], grid[1], self_loops=self_loops)
    expected_nodes = grid[0] * grid[1]

    rows = list(csv.DictReader(Path(embeddings_index_csv).open(encoding="utf-8")))
    graph_rows = []
    all_ok = True
    for row in rows:
        payload = torch.load(row["embedding_path"], map_location="cpu", weights_only=False)
        x = payload["node_features"]
        issues = validate_graph(x, edge_index, expected_nodes)
        graph = {
            "image_id": payload["image_id"],
            "filename": payload["filename"],
            "source_path": payload["source_path"],
            "condition": payload["condition"],
            "y": int(payload["label_index"]),
            "x": x,
            "edge_index": edge_index.clone(),
            "global_embedding": payload["global_embedding"],
            "um_per_px": payload.get("um_per_px"),
            "magnification": payload.get("magnification"),
            "comparable_scale_key": payload.get("comparable_scale_key"),
            "grid": list(grid),
            "validation_issues": issues,
            "valid": len(issues) == 0,
        }
        out_pt = out_dir / f"{payload['image_id']}.pt"
        torch.save(graph, out_pt)
        if issues:
            all_ok = False
        graph_rows.append(
            {
                "image_id": payload["image_id"],
                "condition": payload["condition"],
                "y": int(payload["label_index"]),
                "graph_path": str(out_pt.resolve()),
                "n_nodes": int(x.shape[0]),
                "feature_dim": int(x.shape[1]),
                "n_edges": int(edge_index.shape[1]),
                "valid": len(issues) == 0,
                "validation_issues": ";".join(issues),
                "source_path": payload["source_path"],
            }
        )

    write_csv(out_dir / "graphs_index.csv", graph_rows)
    meta = {
        "n_graphs": len(graph_rows),
        "grid": list(grid),
        "n_nodes": expected_nodes,
        "n_edges": int(edge_index.shape[1]),
        "self_loops": self_loops,
        "connectivity": "undirected_8_neighbour",
        "all_valid": all_ok,
    }
    write_json(out_dir / "graphs_meta.json", meta)
    return meta
