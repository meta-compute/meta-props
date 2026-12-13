"""Single-image inference for the morphology + property pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

from .conditions import CONDITION_ORDER, classify_filename
from .databar_ocr import GlyphOCR, detect_banner_top
from .features import extract_for_image
from .graphs import grid_edge_index
from .models import GraphSAGEClassifier, GraphSAGEPropertyModel, TinyViTMLPClassifier
from .property_train import FRACTURE_TYPES
from .tinyvit_loader import load_frozen_backbone
from .utils import load_config, resolve_path


def _preprocess_image(
    path: Path,
    banner_top: int | None,
    input_size: int,
    crop_databar: bool,
):
    from torchvision import transforms

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    with Image.open(path) as im:
        im = im.convert("RGB")
        if crop_databar and banner_top is not None and 0 < banner_top < im.height:
            im = im.crop((0, 0, im.width, int(banner_top)))
        tfm = transforms.Compose(
            [
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        return tfm(im)


@torch.no_grad()
def predict_single_image(
    image_path: Path | str,
    experiment_dir: Path | str | None = None,
    device: str | None = None,
    use_cached_graph: bool = True,
) -> dict[str, Any]:
    """Run end-to-end inference on one SEM image.

    Returns condition / fracture-type / strain predictions from the property model,
    plus optional MLP and GraphSAGE condition-only baselines when checkpoints exist.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if experiment_dir is None:
        experiment_dir = Path(__file__).resolve().parents[1]
    experiment_dir = Path(experiment_dir)
    cfg = load_config(experiment_dir / "configs" / "experiment_config.yaml")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    outputs_dir = resolve_path(cfg, "outputs_dir")
    graphs_dir = resolve_path(cfg, "graphs_dir")
    grid = tuple(cfg["tinyvit"]["node_grid"])
    input_size = int(cfg["tinyvit"]["input_size"])
    crop_databar = bool(
        cfg["dataset_preparation"]["preprocessing"]["crop_databar_for_model_input"]
    )

    parse = classify_filename(image_path)
    image_id = image_path.stem

    # Prefer cached graph if this image was already processed.
    cached_graph = graphs_dir / f"{image_id}.pt"
    node_features = None
    global_embedding = None
    edge_index = None
    banner_top = None
    source_used = None

    if use_cached_graph and cached_graph.exists():
        g = torch.load(cached_graph, map_location="cpu", weights_only=False)
        node_features = g["x"]
        global_embedding = g["global_embedding"]
        edge_index = g["edge_index"]
        source_used = "cached_graph"
    else:
        import numpy as np

        gray = np.array(Image.open(image_path).convert("L"))
        banner_top = detect_banner_top(gray)
        backbone = load_frozen_backbone(Path(cfg["tinyvit"]["checkpoint"]), device=device)
        tensor = _preprocess_image(image_path, banner_top, input_size, crop_databar).to(device)
        node_features, global_embedding, _spatial = extract_for_image(backbone, tensor, grid)
        edge_index = grid_edge_index(grid[0], grid[1], self_loops=True)
        source_used = "fresh_tinyvit_extraction"

    # Property multi-head
    prop_ckpt_path = outputs_dir / "training" / "property_heads" / "graphsage_property_best.pt"
    if not prop_ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing property checkpoint: {prop_ckpt_path}. Run property training first."
        )
    prop_ckpt = torch.load(prop_ckpt_path, map_location="cpu", weights_only=False)
    prop_model = GraphSAGEPropertyModel(
        in_dim=int(prop_ckpt["in_dim"]),
        hidden_dim=int(prop_ckpt.get("hidden_dim", 128)),
        n_conditions=len(CONDITION_ORDER),
        n_fracture_types=len(FRACTURE_TYPES),
        dropout=float(prop_ckpt.get("dropout", 0.3)),
    )
    prop_model.load_state_dict(prop_ckpt["model_state_dict"])
    prop_model.to(device).eval()

    out = prop_model(node_features.to(device), edge_index.to(device))
    cond_logits = out["condition_logits"]
    frac_logits = out["fracture_type_logits"]
    cond_prob = F.softmax(cond_logits, dim=0).detach().cpu().tolist()
    frac_prob = F.softmax(frac_logits, dim=0).detach().cpu().tolist()
    cond_idx = int(cond_logits.argmax().item())
    frac_idx = int(frac_logits.argmax().item())
    strain_pred = float(out["strain_pred"].item())

    result: dict[str, Any] = {
        "image_path": str(image_path.resolve()),
        "image_id": image_id,
        "filename_condition_guess": parse.condition,
        "feature_source": source_used,
        "banner_top": banner_top,
        "property_model": {
            "predicted_condition": CONDITION_ORDER[cond_idx],
            "condition_probabilities": {
                c: float(cond_prob[i]) for i, c in enumerate(CONDITION_ORDER)
            },
            "predicted_fracture_type": FRACTURE_TYPES[frac_idx],
            "fracture_type_probabilities": {
                c: float(frac_prob[i]) for i, c in enumerate(FRACTURE_TYPES)
            },
            "predicted_fracture_strain_percent": strain_pred,
            "note": (
                "Strain head always emits a number; for true 1200C morphology the "
                "training target was masked, so treat strain as exploratory."
            ),
        },
        "baselines": {},
    }

    # Optional condition baselines
    mlp_ckpt_path = outputs_dir / "training" / "mlp" / "mlp_best.pt"
    if mlp_ckpt_path.exists():
        mlp_ckpt = torch.load(mlp_ckpt_path, map_location="cpu", weights_only=False)
        mlp = TinyViTMLPClassifier(
            in_dim=int(mlp_ckpt["in_dim"]),
            hidden_dims=tuple(mlp_ckpt.get("hidden_dims", (256, 128))),
            dropout=float(mlp_ckpt.get("dropout", 0.3)),
        )
        mlp.load_state_dict(mlp_ckpt["model_state_dict"])
        mlp.to(device).eval()
        logits = mlp(global_embedding.to(device).unsqueeze(0))[0]
        probs = F.softmax(logits, dim=0).detach().cpu().tolist()
        idx = int(logits.argmax().item())
        result["baselines"]["mlp_condition"] = {
            "predicted_condition": CONDITION_ORDER[idx],
            "probabilities": {c: float(probs[i]) for i, c in enumerate(CONDITION_ORDER)},
        }

    sage_ckpt_path = outputs_dir / "training" / "graphsage" / "graphsage_best.pt"
    if sage_ckpt_path.exists():
        sage_ckpt = torch.load(sage_ckpt_path, map_location="cpu", weights_only=False)
        sage = GraphSAGEClassifier(
            in_dim=int(sage_ckpt["in_dim"]),
            hidden_dim=int(sage_ckpt.get("hidden_dim", 128)),
            dropout=float(sage_ckpt.get("dropout", 0.3)),
        )
        sage.load_state_dict(sage_ckpt["model_state_dict"])
        sage.to(device).eval()
        logits = sage(node_features.to(device), edge_index.to(device))
        probs = F.softmax(logits, dim=0).detach().cpu().tolist()
        idx = int(logits.argmax().item())
        result["baselines"]["graphsage_condition"] = {
            "predicted_condition": CONDITION_ORDER[idx],
            "probabilities": {c: float(probs[i]) for i, c in enumerate(CONDITION_ORDER)},
        }

    return result
