"""Load pretrained SAM (weights frozen) and run automatic mask generation."""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image


SAM_CHECKPOINTS = {
    "vit_b": (
        "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        "sam_vit_b_01ec64.pth",
    ),
    "vit_l": (
        "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
        "sam_vit_l_0b3195.pth",
    ),
    "vit_h": (
        "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
        "sam_vit_h_4b8939.pth",
    ),
    # MobileSAM Tiny-ViT (~40 MB) — preferred on CPU
    "vit_t": (
        "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt",
        "mobile_sam.pt",
    ),
}


def probe_environment() -> dict:
    info = {
        "torch": None,
        "cuda_available": False,
        "gpu_name": None,
        "segment_anything": False,
        "mobile_sam": False,
        "cv2": False,
        "microsam": False,
        "matsam": False,
    }
    try:
        import torch as _t

        info["torch"] = str(_t.__version__)
        info["cuda_available"] = bool(_t.cuda.is_available())
        if info["cuda_available"]:
            info["gpu_name"] = _t.cuda.get_device_name(0)
    except Exception as exc:  # noqa: BLE001
        info["torch_error"] = str(exc)
    try:
        import segment_anything  # noqa: F401

        info["segment_anything"] = True
        info["segment_anything_version"] = getattr(segment_anything, "__version__", "unknown")
    except Exception as exc:  # noqa: BLE001
        info["segment_anything_error"] = str(exc)
    try:
        import mobile_sam  # noqa: F401

        info["mobile_sam"] = True
    except Exception as exc:  # noqa: BLE001
        info["mobile_sam_error"] = str(exc)
    try:
        import cv2  # noqa: F401

        info["cv2"] = True
    except Exception as exc:  # noqa: BLE001
        info["cv2_error"] = str(exc)
    try:
        import micro_sam  # noqa: F401

        info["microsam"] = True
    except Exception:
        info["microsam"] = False
    try:
        import matsam  # noqa: F401

        info["matsam"] = True
    except Exception:
        info["matsam"] = False
    return info


def ensure_sam_checkpoint(checkpoint_dir: Path, model_type: str = "vit_b") -> Path:
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    url, name = SAM_CHECKPOINTS[model_type]
    dest = checkpoint_dir / name
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        return dest
    print(f"Downloading SAM checkpoint {name} …", flush=True)
    urllib.request.urlretrieve(url, dest)
    return dest


def configure_torch_threads(cfg: dict) -> int:
    """Use all physical cores on CPU unless cfg['torch_num_threads'] is set (>0)."""
    import os

    n = int(cfg.get("torch_num_threads") or 0)
    if n <= 0:
        n = os.cpu_count() or 4
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(max(1, min(4, n // 2)))
    except RuntimeError:
        # Already set in this process
        pass
    return n


def _import_sam_stack(backend: str):
    """Return (sam_model_registry, SamAutomaticMaskGenerator, backend_name)."""
    backend = (backend or "segment_anything").lower()
    if backend in ("mobile_sam", "mobilesam", "vit_t"):
        try:
            from mobile_sam import SamAutomaticMaskGenerator, sam_model_registry

            return sam_model_registry, SamAutomaticMaskGenerator, "mobile_sam"
        except ImportError as exc:
            print(
                f"  mobile_sam not installed ({exc}); falling back to Meta SAM vit_b. "
                "Install with: pip install git+https://github.com/ChaoningZhang/MobileSAM.git",
                flush=True,
            )
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    return sam_model_registry, SamAutomaticMaskGenerator, "segment_anything"


def load_sam_mask_generator(cfg: dict, checkpoint_dir: Path):
    """Load AutomaticMaskGenerator. Weights are not modified / fine-tuned."""
    backend = str(cfg.get("sam_backend") or "segment_anything")
    model_type = str(cfg.get("sam_model_type") or "vit_b")
    sam_model_registry, SamAutomaticMaskGenerator, backend = _import_sam_stack(backend)
    if backend == "segment_anything" and model_type == "vit_t":
        model_type = "vit_b"  # Meta SAM has no vit_t

    ckpt = ensure_sam_checkpoint(checkpoint_dir, model_type)
    device = cfg.get("device", "cpu")
    n_threads = None
    if not str(device).startswith("cuda"):
        n_threads = configure_torch_threads(cfg)
        print(
            f"  CPU-fast: backend={backend} model={model_type} "
            f"points_per_side={cfg.get('sam_points_per_side')} "
            f"crop_n_layers={cfg.get('sam_crop_n_layers')} "
            f"long_side_cap={cfg.get('sam_long_side_cap')} threads={n_threads}",
            flush=True,
        )

    sam = sam_model_registry[model_type](checkpoint=str(ckpt))
    sam.to(device=device)
    sam.eval()
    for p in sam.parameters():
        p.requires_grad_(False)

    generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=int(cfg.get("sam_points_per_side", 32)),
        points_per_batch=int(cfg.get("sam_points_per_batch", 64)),
        pred_iou_thresh=float(cfg.get("sam_pred_iou_thresh", 0.86)),
        stability_score_thresh=float(cfg.get("sam_stability_score_thresh", 0.92)),
        crop_n_layers=int(cfg.get("sam_crop_n_layers", 1)),
        min_mask_region_area=int(cfg.get("sam_min_mask_region_area", 25)),
    )
    return {
        "generator": generator,
        "model_type": model_type,
        "checkpoint": str(ckpt),
        "device": device,
        "backend": backend,
        "weights_trainable": False,
        "torch_num_threads": n_threads,
        "speed_profile": cfg.get("speed_profile"),
        "checkpoint_size_mb": round(Path(ckpt).stat().st_size / (1024**2), 2),
    }


def _tiles(h: int, w: int, tile: int, overlap: int) -> list[tuple[int, int, int, int]]:
    if max(h, w) <= tile:
        return [(0, 0, h, w)]
    step = max(tile - overlap, 1)
    boxes = []
    for y0 in range(0, h, step):
        for x0 in range(0, w, step):
            y1 = min(y0 + tile, h)
            x1 = min(x0 + tile, w)
            # snap last tile to edge
            if y1 - y0 < tile // 2 and y0 > 0:
                y0 = max(0, h - tile)
                y1 = h
            if x1 - x0 < tile // 2 and x0 > 0:
                x0 = max(0, w - tile)
                x1 = w
            boxes.append((y0, x0, y1, x1))
    # unique
    uniq = []
    seen = set()
    for b in boxes:
        if b not in seen:
            seen.add(b)
            uniq.append(b)
    return uniq


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union + 1e-6)


def _maybe_downscale_for_amg(
    image_rgb: np.ndarray, long_side_cap: int | None
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Return (amg_image, scale_to_full, full_hw). scale maps AMG coords → full crop."""
    h, w = image_rgb.shape[:2]
    if not long_side_cap or max(h, w) <= int(long_side_cap):
        return image_rgb, 1.0, (h, w)
    cap = int(long_side_cap)
    scale = cap / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    # LANCZOS via PIL for quality
    from PIL import Image

    small = np.asarray(
        Image.fromarray(image_rgb).resize((new_w, new_h), Image.BILINEAR)
    )
    return small, (1.0 / scale), (h, w)


def generate_masks_tiled(
    generator,
    image_rgb: np.ndarray,
    cfg: dict,
) -> tuple[list[dict], dict]:
    """Run AMG on full image or overlapping tiles; merge with IoU dedup.

    On CPU, cfg['sam_long_side_cap'] (e.g. 1024) runs AMG on a downscaled copy
    and maps masks back to full resolution for overlays / area in px.
    """
    h0, w0 = image_rgb.shape[:2]
    long_cap = cfg.get("sam_long_side_cap")
    amg_img, up_scale, (h, w) = _maybe_downscale_for_amg(image_rgb, long_cap)
    assert (h, w) == (h0, w0)

    max_side = int(cfg.get("tile_max_side", 2048))
    tile = int(cfg.get("tile_size", 1024))
    overlap = int(cfg.get("tile_overlap", 128))
    t0 = time.perf_counter()
    mem = {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    ah, aw = amg_img.shape[:2]
    boxes = _tiles(ah, aw, tile, overlap) if max(ah, aw) > max_side else [(0, 0, ah, aw)]
    all_masks: list[dict] = []
    for y0, x0, y1, x1 in boxes:
        crop = amg_img[y0:y1, x0:x1]
        with torch.inference_mode():
            local = generator.generate(crop)
        for m in local:
            seg_small = m["segmentation"]
            # Place into AMG-resolution canvas, then upscale to full crop
            canvas = np.zeros((ah, aw), dtype=bool)
            canvas[y0:y1, x0:x1] = seg_small
            if up_scale != 1.0:
                from PIL import Image

                full = np.asarray(
                    Image.fromarray(canvas.astype(np.uint8) * 255).resize(
                        (w, h), Image.NEAREST
                    )
                ).astype(bool)
            else:
                full = canvas
            entry = {
                "segmentation": full,
                "area": int(full.sum()),
                "bbox": [
                    float(m["bbox"][0] + x0) * up_scale,
                    float(m["bbox"][1] + y0) * up_scale,
                    float(m["bbox"][2]) * up_scale,
                    float(m["bbox"][3]) * up_scale,
                ],
                "predicted_iou": float(m.get("predicted_iou", np.nan)),
                "stability_score": float(m.get("stability_score", np.nan)),
                "tile": [int(y0), int(x0), int(y1), int(x1)],
            }
            all_masks.append(entry)

    # Greedy IoU dedup (keep higher predicted_iou)
    all_masks.sort(key=lambda m: m.get("predicted_iou", 0.0), reverse=True)
    kept: list[dict] = []
    for m in all_masks:
        if any(_mask_iou(m["segmentation"], k["segmentation"]) > 0.7 for k in kept):
            continue
        kept.append(m)

    elapsed = time.perf_counter() - t0
    if torch.cuda.is_available():
        mem["cuda_peak_allocated_mb"] = float(torch.cuda.max_memory_allocated() / (1024**2))
    meta = {
        "n_tiles": len(boxes),
        "n_raw_masks_pre_dedup": len(all_masks),
        "n_masks": len(kept),
        "seconds": elapsed,
        "memory": mem,
        "image_hw": [h, w],
        "amg_hw": [ah, aw],
        "amg_up_scale": up_scale,
        "long_side_cap": long_cap,
    }
    return kept, meta


def try_load_optional_backends(cfg: dict) -> list[dict]:
    """Probe micro-sam / MatSAM; return descriptors only if importable (no silent use)."""
    available = []
    if cfg.get("try_microsam"):
        try:
            import micro_sam  # noqa: F401

            available.append(
                {
                    "name": "micro_sam",
                    "status": "import_ok_but_not_wired",
                    "note": (
                        "micro_sam is installed, but this experiment defaults to Meta SAM AMG. "
                        "Enable a dedicated runner only after confirming a suitable pretrained "
                        "checkpoint for SEM fracture surfaces."
                    ),
                }
            )
        except Exception as exc:  # noqa: BLE001
            available.append({"name": "micro_sam", "status": "unavailable", "error": str(exc)})
    if cfg.get("try_matsam"):
        try:
            import matsam  # noqa: F401

            available.append(
                {
                    "name": "matsam",
                    "status": "import_ok_but_not_wired",
                    "note": "MatSAM import succeeded; not used as default without verified checkpoint access.",
                }
            )
        except Exception as exc:  # noqa: BLE001
            available.append({"name": "matsam", "status": "unavailable", "error": str(exc)})
    return available
