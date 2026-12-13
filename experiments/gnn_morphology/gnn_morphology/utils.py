"""Shared helpers for the gnn_morphology experiment."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def repo_root_from_config_path(config_path: Path) -> Path:
    # configs/experiment_config.yaml -> experiments/gnn_morphology -> experiments -> repo
    return config_path.resolve().parents[3]


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    if config_path is None:
        config_path = Path(__file__).resolve().parents[1] / "configs" / "experiment_config.yaml"
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = repo_root_from_config_path(config_path)
    cfg["_config_path"] = str(config_path)
    cfg["_repo_root"] = str(root)
    return cfg


def resolve_path(cfg: dict[str, Any], key: str) -> Path:
    root = Path(cfg["_repo_root"])
    rel = cfg["paths"][key]
    path = Path(rel)
    return path if path.is_absolute() else root / path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    import csv

    ensure_dir(path.parent)
    if fieldnames is None:
        keys: list[str] = []
        seen = set()
        for row in rows:
            for k in row:
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def package_versions() -> dict[str, str]:
    versions = {}
    for name in ("numpy", "PIL", "cv2", "yaml", "torch", "timm", "sklearn", "pandas"):
        try:
            if name == "PIL":
                import PIL

                versions["Pillow"] = PIL.__version__
            elif name == "cv2":
                import cv2

                versions["opencv-python"] = cv2.__version__
            elif name == "yaml":
                import yaml as _yaml

                versions["PyYAML"] = _yaml.__version__
            else:
                mod = __import__(name)
                versions[name] = getattr(mod, "__version__", "unknown")
        except Exception as exc:  # noqa: BLE001
            versions[name] = f"unavailable: {exc}"
    return versions
