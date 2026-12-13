"""Dominant comparable-scale selection across the three conditions."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .conditions import CONDITION_ORDER


def _scale_key(row: dict[str, Any], prefer_physical: bool, decimals: int) -> tuple[str, str] | None:
    """Return (scale_type, scale_key) or None if unreliable."""
    if prefer_physical and row.get("um_per_px") is not None and row.get("um_per_px_confidence", 0) >= 0.5:
        if row.get("scale_crosscheck_ok") is False and row.get("um_per_px_confidence", 0) < 0.6:
            return None
        val = round(float(row["um_per_px"]), decimals)
        return ("um_per_px", f"{val:.{decimals}f}")
    mag = row.get("magnification")
    if mag is not None and row.get("magnification_confidence", 0) >= 0.5:
        return ("magnification_x", f"{int(round(float(mag)))}x")
    return None


def build_scale_tables(
    rows: list[dict[str, Any]],
    prefer_physical: bool = True,
    decimals: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    annotated = []
    for row in rows:
        key = _scale_key(row, prefer_physical=prefer_physical, decimals=decimals)
        out = dict(row)
        if key is None:
            out["comparable_scale_type"] = None
            out["comparable_scale_key"] = None
            out["scale_reliability"] = "unreliable"
        else:
            out["comparable_scale_type"] = key[0]
            out["comparable_scale_key"] = key[1]
            out["scale_reliability"] = "reliable"
        annotated.append(out)
    return annotated, {}


def select_dominant_scale(
    rows: list[dict[str, Any]],
    prefer_physical: bool = True,
    decimals: int = 4,
    require_all_conditions: bool = True,
    override: Any = None,
    selection_mode: str = "maximin_across_conditions",
) -> dict[str, Any]:
    annotated, _ = build_scale_tables(rows, prefer_physical=prefer_physical, decimals=decimals)

    # counts[scale_key][condition] = n
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    scale_type_for: dict[str, str] = {}
    members: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in annotated:
        if row.get("condition") not in CONDITION_ORDER:
            continue
        if row.get("scale_reliability") != "reliable":
            continue
        if row.get("corrupt"):
            continue
        sk = row["comparable_scale_key"]
        st = row["comparable_scale_type"]
        counts[sk][row["condition"]] += 1
        scale_type_for[sk] = st
        members[sk].append(row)

    distribution = []
    for sk, per_cond in sorted(counts.items(), key=lambda kv: kv[0]):
        entry = {
            "scale_key": sk,
            "scale_type": scale_type_for[sk],
            **{c: int(per_cond.get(c, 0)) for c in CONDITION_ORDER},
            "total": int(sum(per_cond.values())),
            "min_across_conditions": int(min(per_cond.get(c, 0) for c in CONDITION_ORDER)),
            "present_in_all_conditions": all(per_cond.get(c, 0) > 0 for c in CONDITION_ORDER),
        }
        distribution.append(entry)

    selected = None
    selection_status = "ok"
    selection_notes = []

    if selection_mode == "all_images" and override is None:
        selected = "all_images"
        selection_notes.append("all_images mode: bypassed scale filtering")
    elif override is not None:
        if isinstance(override, dict):
            if "um_per_px" in override:
                sk = f"{round(float(override['um_per_px']), decimals):.{decimals}f}"
            elif "magnification_x" in override:
                sk = str(override["magnification_x"])
                if not sk.endswith("x"):
                    sk = f"{sk}x"
            else:
                sk = str(override)
        else:
            sk = str(override)
        if sk in counts:
            selected = sk
            selection_notes.append("selected_via_config_override")
        else:
            selection_status = "override_not_found"
            selection_notes.append(f"override={sk} not present in reliable counts")
    else:
        candidates = distribution
        if require_all_conditions:
            candidates = [d for d in distribution if d["present_in_all_conditions"]]
        if not candidates:
            selection_status = "insufficient_comparable_scale"
            selection_notes.append(
                "No reliable scale is represented in all three conditions; "
                "refusing to mix incompatible scales automatically."
            )
        else:
            # Prefer physical-scale keys over magnification-only when both exist
            phys = [d for d in candidates if d["scale_type"] == "um_per_px"]
            pool = phys if phys else candidates
            pool = sorted(
                pool,
                key=lambda d: (d["min_across_conditions"], d["total"]),
                reverse=True,
            )
            selected = pool[0]["scale_key"]
            selection_notes.append(
                "maximin across conditions"
                + ("; preferred physical um/px keys" if phys else "; used magnification bins")
            )

    selected_rows = []
    excluded_rows = []
    for row in annotated:
        reason = []
        if row.get("condition") not in CONDITION_ORDER:
            reason.append("unclassified_or_invalid_condition")
        if row.get("corrupt"):
            reason.append("corrupt")
        if selection_mode != "all_images":
            if row.get("scale_reliability") != "reliable":
                reason.append("unreliable_scale_metadata")
            if selected is not None and row.get("comparable_scale_key") != selected:
                reason.append(f"scale_not_selected:{row.get('comparable_scale_key')}")
        if selected is None:
            reason.append("no_dominant_scale_selected")

        out = dict(row)
        if selected is not None and not reason:
            out["selection_status"] = "selected"
            out["exclusion_reason"] = None
            selected_rows.append(out)
        else:
            out["selection_status"] = "excluded"
            out["exclusion_reason"] = ";".join(reason) if reason else "excluded"
            excluded_rows.append(out)

    report = {
        "selection_status": selection_status,
        "selected_scale_key": selected,
        "selected_scale_type": scale_type_for.get(selected) if selected else None,
        "prefer_physical_scale": prefer_physical,
        "require_all_three_conditions": require_all_conditions,
        "notes": selection_notes,
        "distribution": distribution,
        "n_selected": len(selected_rows),
        "n_excluded": len(excluded_rows),
        "counts_selected_by_condition": {
            c: sum(1 for r in selected_rows if r["condition"] == c) for c in CONDITION_ORDER
        },
    }
    return {
        "annotated": annotated,
        "selected_rows": selected_rows,
        "excluded_rows": excluded_rows,
        "report": report,
    }
