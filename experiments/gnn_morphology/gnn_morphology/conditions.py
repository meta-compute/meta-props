"""Filename-based processing-condition classification."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path


CONDITION_ORDER = ("as_rolled", "600C_annealed", "1200C_annealed")


@dataclass
class ConditionParse:
    filename: str
    condition: str | None
    status: str
    confidence: float
    matched_prefix: str | None
    specimen_token: str | None
    notes: str


_AS_ROLLED = re.compile(r"^(As[-_ ]?Rolled)", re.IGNORECASE)
_1200 = re.compile(r"^1200", re.IGNORECASE)
_600 = re.compile(r"^600", re.IGNORECASE)
_INDEX = re.compile(r"\((\d+)\)")


def classify_filename(path: Path | str) -> ConditionParse:
    """Classify by filename prefix only (never substring of the full name)."""
    name = Path(path).name
    stem = Path(path).stem

    specimen_token = None
    m_idx = _INDEX.search(stem)
    if m_idx:
        specimen_token = m_idx.group(1)

    # Order matters: test 1200 before 600 so a leading 1200 cannot match 600.
    m1200 = _1200.match(stem)
    if m1200:
        return ConditionParse(
            filename=name,
            condition="1200C_annealed",
            status="ok",
            confidence=1.0,
            matched_prefix=m1200.group(0),
            specimen_token=specimen_token,
            notes="prefix_1200",
        )

    m600 = _600.match(stem)
    if m600:
        return ConditionParse(
            filename=name,
            condition="600C_annealed",
            status="ok",
            confidence=1.0,
            matched_prefix=m600.group(0),
            specimen_token=specimen_token,
            notes="prefix_600",
        )

    m_ar = _AS_ROLLED.match(stem)
    if m_ar:
        return ConditionParse(
            filename=name,
            condition="as_rolled",
            status="ok",
            confidence=1.0,
            matched_prefix=m_ar.group(0),
            specimen_token=specimen_token,
            notes="prefix_as_rolled",
        )

    return ConditionParse(
        filename=name,
        condition=None,
        status="unclassified",
        confidence=0.0,
        matched_prefix=None,
        specimen_token=specimen_token,
        notes="no_matching_condition_prefix",
    )


def parse_to_dict(result: ConditionParse) -> dict:
    return asdict(result)
