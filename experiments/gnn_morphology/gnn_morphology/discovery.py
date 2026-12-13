"""Image discovery for the morphology experiment."""

from __future__ import annotations

from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def discover_images(images_dir: Path) -> list[Path]:
    images_dir = Path(images_dir)
    if not images_dir.exists():
        raise FileNotFoundError(f"images directory not found: {images_dir}")
    files = [
        p
        for p in sorted(images_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return files
