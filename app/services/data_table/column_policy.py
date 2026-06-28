"""Column hygiene for user-facing generated tables."""

from __future__ import annotations

import re
from typing import TypeVar

T = TypeVar("T")

_INTERNAL_COLUMN_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"^evidence(?:\s|_|-)*strength$",
        r"^evidence(?:\s|_|-)*score$",
        r"^evidence$",
        r"^confidence(?:\s|_|-)*(?:score|level)?$",
        r"^citation[s]?$",
        r"^source(?:\s|_|-)*(?:quote|evidence|id|ref|reference)$",
        r"^support(?:\s|_|-)*(?:level|score|status)?$",
        r"^verification(?:\s|_|-)*(?:status|notes?)?$",
        r"^grounding(?:\s|_|-)*(?:score|status)?$",
        r"^status$",
    ]
]


def is_user_facing_column_name(name: str) -> bool:
    clean = str(name or "").strip()
    if not clean:
        return False
    return not any(pattern.match(clean) for pattern in _INTERNAL_COLUMN_PATTERNS)


def filter_user_facing_columns(columns: list[T], name_getter) -> list[T]:
    """Drop internal/debug columns while preserving order."""
    filtered: list[T] = []
    seen: set[str] = set()
    for col in columns:
        name = str(name_getter(col) or "").strip()
        if not is_user_facing_column_name(name):
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        filtered.append(col)
    return filtered
