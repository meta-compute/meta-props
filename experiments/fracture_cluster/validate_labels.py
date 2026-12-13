"""Validate morphology labels. No training."""

from __future__ import annotations

import json
from pathlib import Path

from fracture_representation.morphology_classifier import (
    MORPHOLOGY_LABELS,
    read_morphology_labels,
)


ROOT = Path(__file__).resolve().parent
LABEL_PATH = ROOT / "outputs" / "experiment_4_morphology" / "morphology_labels.csv"


def main() -> dict:
    report = read_morphology_labels(LABEL_PATH)
    warnings = []
    usable_labels = 0
    for label in MORPHOLOGY_LABELS:
        count = report["label_counts"][label]
        positive = count["positive"]
        negative = count["negative"]
        usable = count["usable"]
        if usable == 0:
            warnings.append(f"{label}: no usable 0/1 examples")
        elif positive == 0 or negative == 0:
            warnings.append(f"{label}: needs positive and negative examples")
        if usable < 10:
            warnings.append(f"{label}: too few usable examples ({usable})")
        if positive > 0 and negative > 0:
            usable_labels += 1

    report["usable_label_count"] = usable_labels
    report["warnings"] = warnings
    report["ready_for_training"] = (
        report["labelled_image_count"] >= 2
        and usable_labels == len(MORPHOLOGY_LABELS)
    )
    report["disallowed_labels_used"] = False
    report["source"] = str(LABEL_PATH)

    output_dir = LABEL_PATH.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "label_validation.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "labelled_image_count": report["labelled_image_count"],
        "usable_label_count": usable_labels,
        "ready_for_training": report["ready_for_training"],
        "warnings": warnings,
    }, indent=2))
    return report


if __name__ == "__main__":
    main()
