"""Class labels shared by the pipeline modules."""

from __future__ import annotations

from collections.abc import Iterable

APPLE = "Apple"
ORANGE = "Orange"
UNKNOWN = "Unknown"
FRUIT_LABELS: tuple[str, ...] = (APPLE, ORANGE)
ALL_LABELS: tuple[str, ...] = (APPLE, ORANGE, UNKNOWN)


def normalize_label(label: str) -> str:
    """Return the canonical spelling of a label (case-insensitive)."""
    for known in ALL_LABELS:
        if label.strip().lower() == known.lower():
            return known
    raise ValueError(f"Unknown label '{label}'. Expected one of: {', '.join(ALL_LABELS)}.")


def count_labels(labels: Iterable[str]) -> dict[str, int]:
    """Count labels and return totals in a fixed key order."""
    counts = {"total": 0, "apple": 0, "orange": 0, "unknown": 0}
    for label in labels:
        counts["total"] += 1
        counts[label.lower()] += 1
    return counts
