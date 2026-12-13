"""Create the additive manual morphology labelling CSV and contact sheets."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from fracture_representation.morphology_classifier import MORPHOLOGY_LABELS


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "experiment_4_morphology"
IMAGES_DIR = ROOT / "images"


def _font(size: int):
    for candidate in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def contact_sheet(paths: list[Path], destination: Path, title: str, cols: int = 5) -> None:
    if not paths:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    thumb = (220, 165)
    pad = 8
    label_h = 36
    title_h = 48
    cell_w = thumb[0] + pad * 2
    cell_h = thumb[1] + label_h + pad * 2
    rows = (len(paths) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell_w, title_h + rows * cell_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 12), title, fill="black", font=_font(18))
    for position, path in enumerate(paths):
        row = position // cols
        col = position % cols
        x = col * cell_w + pad
        y = title_h + row * cell_h + pad
        with Image.open(path) as source:
            image = source.convert("RGB")
            image.thumbnail(thumb)
        tile = Image.new("RGB", thumb, (245, 245, 245))
        tile.paste(image, ((thumb[0] - image.width) // 2, (thumb[1] - image.height) // 2))
        canvas.paste(tile, (x, y))
        draw.text((x, y + thumb[1] + 2), path.name, fill="black", font=_font(13))
    canvas.save(destination, quality=92)


def main() -> dict:
    selected_path = ROOT / "outputs" / "experiment_3_1" / "selected_images.csv"
    if not selected_path.is_file():
        raise FileNotFoundError(selected_path)
    with selected_path.open(newline="", encoding="utf-8-sig") as handle:
        selected_rows = list(csv.DictReader(handle))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    label_path = OUTPUT_DIR / "morphology_labels.csv"
    fields = [
        "image_id",
        "filename",
        "parent_image",
        *MORPHOLOGY_LABELS,
        "comments",
    ]

    existing = {}
    if label_path.is_file():
        with label_path.open(newline="", encoding="utf-8-sig") as handle:
            existing = {row["filename"]: row for row in csv.DictReader(handle)}

    label_rows = []
    for row in selected_rows:
        filename = row["filename"].strip()
        prior = existing.get(filename, {})
        label_row = {
            "image_id": prior.get("image_id") or row.get("image_id", ""),
            "filename": filename,
            "parent_image": prior.get("parent_image") or filename,
        }
        for label in MORPHOLOGY_LABELS:
            label_row[label] = prior.get(label, "")
        label_row["comments"] = prior.get("comments", "")
        label_rows.append(label_row)

    with label_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(label_rows)

    sheet_dir = OUTPUT_DIR / "contact_sheets"
    all_paths = []
    cluster_paths = {str(cluster_id): [] for cluster_id in range(4)}
    for row in selected_rows:
        path = IMAGES_DIR / row["filename"]
        if not path.is_file():
            raise FileNotFoundError(path)
        all_paths.append(path)
        cluster_paths[row["cluster_id"]].append(path)

    contact_sheet(all_paths, sheet_dir / "all_selected.jpg", "Selected JOM images")
    for cluster_id, paths in cluster_paths.items():
        contact_sheet(
            paths,
            sheet_dir / f"cluster_{int(cluster_id):02d}.jpg",
            f"Cluster {int(cluster_id):02d} selected JOM images",
        )

    print(f"Created {label_path}")
    print(f"Rows: {len(label_rows)}")
    print("Morphology fields left empty for manual labelling")
    return {"label_csv": str(label_path), "row_count": len(label_rows)}


if __name__ == "__main__":
    main()
