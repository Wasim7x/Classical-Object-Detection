"""Rule-based Apple / Orange / Unknown classification.

Colour is the main cue and shape is a weaker one. The result is a rule-based
score between 0 and 1, not a calibrated probability. Regions with weak or
conflicting evidence are reported as Unknown instead of being forced into a
class.
"""

from __future__ import annotations

from dataclasses import dataclass

from config.settings import ClassifierSettings
from src.feature_extraction import ColorFeatures, RegionFeatures, ShapeFeatures
from src.labels import APPLE, ORANGE, UNKNOWN


@dataclass(frozen=True)
class Classification:
    label: str
    confidence: float | None  # Score of the assigned class; None for Unknown.
    scores: dict[str, float]  # Rule-based score per fruit class.
    reason: str


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def check_shape(shape: ShapeFeatures, settings: ClassifierSettings) -> str | None:
    """Return why the shape is not fruit-like, or ``None`` if it is plausible."""
    if shape.circularity < settings.min_circularity:
        return (
            f"shape not round enough "
            f"(circularity {shape.circularity:.2f} < {settings.min_circularity:.2f})"
        )
    if not settings.min_aspect_ratio <= shape.aspect_ratio <= settings.max_aspect_ratio:
        return (
            f"aspect ratio {shape.aspect_ratio:.2f} outside "
            f"[{settings.min_aspect_ratio:.2f}, {settings.max_aspect_ratio:.2f}]"
        )
    if shape.solidity < settings.min_solidity:
        return f"irregular outline (solidity {shape.solidity:.2f} < {settings.min_solidity:.2f})"
    return None


def roundness_score(circularity: float, settings: ClassifierSettings) -> float:
    """Map circularity to 0 (typical apple) .. 1 (typical orange)."""
    span = settings.orange_circularity - settings.apple_circularity
    if span <= 0:
        return 0.5
    return _clamp((circularity - settings.apple_circularity) / span)


def compute_class_scores(
    color: ColorFeatures, shape: ShapeFeatures, settings: ClassifierSettings
) -> dict[str, float]:
    """Combine the colour share and the shape cue into a score per class."""
    apple_fraction = color.class_fractions[APPLE]
    orange_fraction = color.class_fractions[ORANGE]
    coverage = apple_fraction + orange_fraction
    apple_color_share = apple_fraction / coverage if coverage > 0 else 0.5
    roundness = roundness_score(shape.circularity, settings)
    total_weight = settings.color_weight + settings.shape_weight
    if total_weight <= 0:
        raise ValueError("Classifier weights must sum to a positive value.")
    color_weight, shape_weight = settings.color_weight, settings.shape_weight
    apple_score = color_weight * apple_color_share + shape_weight * (1.0 - roundness)
    orange_score = color_weight * (1.0 - apple_color_share) + shape_weight * roundness
    return {APPLE: apple_score / total_weight, ORANGE: orange_score / total_weight}


def describe_evidence(color: ColorFeatures, shape: ShapeFeatures) -> str:
    """Summarise the dominant colour and roundness of a region."""
    if color.dominant_color is None:
        return f"circularity {shape.circularity:.2f}"
    share = color.family_fractions[color.dominant_color]
    return f"mostly {color.dominant_color} ({share:.0%}), circularity {shape.circularity:.2f}"


def classify_region(features: RegionFeatures, settings: ClassifierSettings) -> Classification:
    """Classify a region as Apple, Orange or Unknown."""
    color, shape = features.color, features.shape
    scores = compute_class_scores(color, shape, settings)

    def unknown(reason: str) -> Classification:
        return Classification(UNKNOWN, None, scores, reason)

    coverage = sum(color.class_fractions.values())
    if coverage < settings.min_color_coverage:
        return unknown(f"too little fruit colour ({coverage:.0%} of pixels)")
    shape_problem = check_shape(shape, settings)
    if shape_problem is not None:
        return unknown(shape_problem)
    best_label = max(scores, key=scores.get)
    if scores[best_label] < settings.min_confidence:
        return unknown(
            f"ambiguous evidence (best score {scores[best_label]:.2f} "
            f"< {settings.min_confidence:.2f}); {describe_evidence(color, shape)}"
        )
    return Classification(best_label, scores[best_label], scores, describe_evidence(color, shape))
