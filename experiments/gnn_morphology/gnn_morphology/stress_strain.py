"""Optional stress-strain catalogue (no regression training)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .utils import ensure_dir, write_csv, write_json


CONDITION_HINTS = (
    (re.compile(r"as[_\- ]?rolled", re.I), "as_rolled"),
    (re.compile(r"600", re.I), "600C_annealed"),
    (re.compile(r"1200", re.I), "1200C_annealed"),
)


def _guess_condition(text: str) -> str | None:
    for pattern, label in CONDITION_HINTS:
        if pattern.search(text):
            return label
    return None


def catalogue_stress_strain(
    stress_strain_dir: Path | None,
    notes_pdf: Path | None,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir = ensure_dir(Path(out_dir))
    files: list[dict[str, Any]] = []

    if stress_strain_dir and Path(stress_strain_dir).exists():
        for p in sorted(Path(stress_strain_dir).rglob("*")):
            if not p.is_file():
                continue
            suffix = p.suffix.lower()
            kind = "unknown"
            if suffix in {".csv", ".txt"}:
                kind = "numerical_table"
            elif suffix in {".xlsx", ".xls"}:
                kind = "numerical_spreadsheet"
            elif suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
                kind = "curve_plot_image"
            elif suffix == ".pdf":
                kind = "document"
            files.append(
                {
                    "path": str(p.resolve()),
                    "filename": p.name,
                    "kind": kind,
                    "condition_guess": _guess_condition(p.name),
                    "units_stress": "unknown_not_inferred",
                    "units_strain": "unknown_not_inferred",
                    "notes": "Detected only; values not digitised or invented.",
                }
            )

    pdf_extract = None
    if notes_pdf and Path(notes_pdf).exists():
        pdf_path = Path(notes_pdf)
        text_pages = []
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(pdf_path))
            for i, page in enumerate(reader.pages):
                text_pages.append({"page": i, "text": page.extract_text() or ""})
        except Exception as exc:  # noqa: BLE001
            text_pages = [{"page": None, "text": "", "error": str(exc)}]

        # Condition-level qualitative notes + reported fracture strains if present
        joined = "\n".join(p.get("text", "") for p in text_pages)
        strain_hits = re.findall(
            r"(as[-\s]?rolled|600\s*°?C|1200\s*°?C)[\s\S]{0,120}?~\s*(\d+)\s*%",
            joined,
            flags=re.IGNORECASE,
        )
        # Broader: capture '~ 35%' style near condition headers
        approx_strains = re.findall(r"~\s*(\d+)\s*%", joined)

        pdf_extract = {
            "path": str(pdf_path.resolve()),
            "n_pages": len(text_pages),
            "approximate_strain_mentions_percent": [int(x) for x in approx_strains],
            "condition_linked_strain_hits": [
                {"context_label": a, "approx_percent": int(b)} for a, b in strain_hits
            ],
            "pages": text_pages,
            "interpretation": (
                "PDF provides qualitative fractography observations and approximate "
                "fracture-strain mentions at condition level. These are NOT per-image "
                "labels and must not be joined onto individual SEM graphs as independent "
                "measurements."
            ),
            "curve_digitisation_status": (
                "not_started — no numerical stress-strain table detected; "
                "if only plots appear later under stress_strain/, open a digitisation workflow."
            ),
        }
        files.append(
            {
                "path": str(pdf_path.resolve()),
                "filename": pdf_path.name,
                "kind": "condition_notes_pdf",
                "condition_guess": None,
                "units_stress": "not_applicable",
                "units_strain": "percent_mentioned_qualitatively",
                "notes": "Catalogue only; no regression training in this experiment.",
            }
        )

    report = {
        "mandatory": False,
        "n_files": len(files),
        "files": files,
        "pdf_extract": pdf_extract,
        "do_not_assign_condition_curves_to_individual_images": True,
        "do_not_train_regression_in_this_experiment": True,
    }
    write_json(out_dir / "stress_strain_catalogue.json", report)
    write_csv(
        out_dir / "stress_strain_files.csv",
        [
            {
                "filename": f["filename"],
                "kind": f["kind"],
                "condition_guess": f["condition_guess"],
                "units_stress": f["units_stress"],
                "units_strain": f["units_strain"],
                "path": f["path"],
                "notes": f["notes"],
            }
            for f in files
        ],
    )
    return report
