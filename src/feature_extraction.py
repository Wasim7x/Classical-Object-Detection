"""Geometric and colour features of candidate regions."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from src.labels import FRUIT_LABELS
from src.segmentation import SegmentationResult


@dataclass(frozen=True)
class ShapeFeatures:
    bbox: tuple[int, int, int, int]  # x, y, width, height in processed-image pixels
    area: float
    perimeter: float
    aspect_ratio: float  # width / height of the bounding box
    circularity: float  # 4 * pi * area / perimeter^2 (1.0 for a perfect circle)
    solidity: float  # area / convex hull area
    extent: float  # area / bounding box area


@dataclass(frozen=True)
class ColorFeatures:
    mean_hue: float  # Saturation-weighted circular mean, OpenCV scale 0-179
    mean_saturation: float
    mean_value: float
    family_fractions: dict[str, float]  # Share of region pixels per colour family
    class_fractions: dict[str, float]  # Share of region pixels per fruit colour
    dominant_color: str | None  # Colour family covering most pixels, if any


@dataclass(frozen=True)
class RegionFeatures:
    shape: ShapeFeatures
    color: ColorFeatures

    def to_dict(self) -> dict:
        return {"shape": asdict(self.shape), "color": asdict(self.color)}


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def compute_shape_features(contour: np.ndarray) -> ShapeFeatures:
    """Compute area, perimeter, bounding box and shape descriptors of a contour."""
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, width, height = (int(value) for value in cv2.boundingRect(contour))
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    circularity = min(1.0, _safe_ratio(4.0 * math.pi * area, perimeter**2))
    return ShapeFeatures(
        bbox=(x, y, width, height),
        area=area,
        perimeter=perimeter,
        aspect_ratio=_safe_ratio(width, height),
        circularity=circularity,
        solidity=_safe_ratio(area, hull_area),
        extent=_safe_ratio(area, width * height),
    )


def region_pixels_mask(contour: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Return a boolean mask of the filled contour, cropped to its bounding box."""
    x, y, width, height = bbox
    region = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(region, [contour], -1, 255, thickness=cv2.FILLED, offset=(-x, -y))
    return region > 0


def circular_mean_hue(hues: np.ndarray, weights: np.ndarray) -> float:
    """Average OpenCV hues (0-179) on the hue circle, so 178 and 2 average to ~0."""
    if hues.size == 0 or float(weights.sum()) == 0.0:
        return 0.0
    angles = hues.astype(np.float64) * (2.0 * math.pi / 180.0)
    mean_angle = math.atan2(
        float(np.sum(weights * np.sin(angles))), float(np.sum(weights * np.cos(angles)))
    )
    return (math.degrees(mean_angle) % 360.0) / 2.0


def compute_color_features(
    contour: np.ndarray,
    bbox: tuple[int, int, int, int],
    hsv: np.ndarray,
    segmentation: SegmentationResult,
) -> ColorFeatures:
    """Describe the HSV colour distribution inside a contour."""
    x, y, width, height = bbox
    inside = region_pixels_mask(contour, bbox)
    pixel_count = int(inside.sum())
    hsv_pixels = hsv[y : y + height, x : x + width][inside].astype(np.float64)
    family_ids = segmentation.color_labels[y : y + height, x : x + width][inside]
    counts = np.bincount(family_ids, minlength=len(segmentation.families) + 1)

    family_fractions: dict[str, float] = {}
    class_fractions = dict.fromkeys(FRUIT_LABELS, 0.0)
    for index, family in enumerate(segmentation.families, start=1):
        fraction = _safe_ratio(float(counts[index]), pixel_count)
        family_fractions[family.name] = family_fractions.get(family.name, 0.0) + fraction
        class_fractions[family.fruit_label] += fraction

    dominant = max(family_fractions, key=family_fractions.get) if family_fractions else None
    if dominant is not None and family_fractions[dominant] == 0.0:
        dominant = None

    if pixel_count:
        mean_hue = circular_mean_hue(hsv_pixels[:, 0], hsv_pixels[:, 1])
        mean_saturation, mean_value = (float(v) for v in hsv_pixels[:, 1:].mean(axis=0))
    else:
        mean_hue = mean_saturation = mean_value = 0.0
    return ColorFeatures(
        mean_hue=mean_hue,
        mean_saturation=mean_saturation,
        mean_value=mean_value,
        family_fractions=family_fractions,
        class_fractions=class_fractions,
        dominant_color=dominant,
    )


def extract_features(
    contour: np.ndarray, hsv: np.ndarray, segmentation: SegmentationResult
) -> RegionFeatures:
    """Compute shape and colour features for one candidate region."""
    shape = compute_shape_features(contour)
    color = compute_color_features(contour, shape.bbox, hsv, segmentation)
    return RegionFeatures(shape=shape, color=color)
