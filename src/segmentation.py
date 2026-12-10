"""HSV colour segmentation and morphological clean-up."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from config.settings import HSVRange, SegmentationSettings
from src.labels import APPLE, ORANGE


@dataclass(frozen=True)
class ColorFamily:
    """A named colour range group (for example "red") and the fruit it suggests."""

    name: str
    fruit_label: str


@dataclass(frozen=True)
class SegmentationResult:
    """Masks produced by colour segmentation (binary masks use 0 and 255)."""

    color_labels: np.ndarray  # uint8 map: 0 = no fruit colour, i = families[i - 1]
    families: tuple[ColorFamily, ...]
    apple_mask: np.ndarray
    orange_mask: np.ndarray
    fruit_mask: np.ndarray  # Cleaned union of both masks; used to find objects.


def hsv_range_mask(hsv: np.ndarray, hsv_range: HSVRange) -> np.ndarray:
    """Return a binary mask of pixels inside ``hsv_range``.

    Ranges whose hue wraps past 179 (red) are split into two ranges,
    ``[lower_h, 179]`` and ``[0, upper_h]``, and combined.
    """
    lower = np.array(hsv_range.lower, dtype=np.uint8)
    upper = np.array(hsv_range.upper, dtype=np.uint8)
    if not hsv_range.wraps_hue:
        return cv2.inRange(hsv, lower, upper)
    upper_part = cv2.inRange(hsv, lower, np.array([179, upper[1], upper[2]], dtype=np.uint8))
    lower_part = cv2.inRange(hsv, np.array([0, lower[1], lower[2]], dtype=np.uint8), upper)
    return cv2.bitwise_or(upper_part, lower_part)


def clean_mask(
    mask: np.ndarray, kernel_size: int, open_iterations: int, close_iterations: int
) -> np.ndarray:
    """Remove small noise with opening, then fill small gaps with closing."""
    if kernel_size < 1:
        raise ValueError("Morphological kernel size must be positive.")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    cleaned = mask
    if open_iterations > 0:
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=open_iterations)
    if close_iterations > 0:
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=close_iterations)
    return cleaned


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill holes enclosed by foreground regions (for example specular highlights)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def build_color_label_map(
    hsv: np.ndarray, settings: SegmentationSettings
) -> tuple[np.ndarray, tuple[ColorFamily, ...]]:
    """Label each pixel with the first colour family whose range contains it.

    Apple ranges are checked before orange ranges, so if ranges overlap the
    overlapping pixels count as apple colour.
    """
    labels = np.zeros(hsv.shape[:2], dtype=np.uint8)
    families: list[ColorFamily] = []
    for fruit_label, ranges in ((APPLE, settings.apple_ranges), (ORANGE, settings.orange_ranges)):
        for hsv_range in ranges:
            family = ColorFamily(hsv_range.name, fruit_label)
            if family not in families:
                families.append(family)
            unassigned_match = (hsv_range_mask(hsv, hsv_range) > 0) & (labels == 0)
            labels[unassigned_match] = families.index(family) + 1
    return labels, tuple(families)


def class_mask(
    color_labels: np.ndarray, families: tuple[ColorFamily, ...], fruit_label: str
) -> np.ndarray:
    """Return a binary mask of pixels whose colour family suggests ``fruit_label``."""
    indices = [
        index for index, family in enumerate(families, start=1) if family.fruit_label == fruit_label
    ]
    return np.where(np.isin(color_labels, indices), 255, 0).astype(np.uint8)


def segment_fruits(hsv: np.ndarray, settings: SegmentationSettings) -> SegmentationResult:
    """Build apple, orange and combined fruit masks from an HSV image."""
    color_labels, families = build_color_label_map(hsv, settings)
    apple_raw = class_mask(color_labels, families, APPLE)
    orange_raw = class_mask(color_labels, families, ORANGE)

    def clean(mask: np.ndarray) -> np.ndarray:
        return clean_mask(
            mask, settings.morph_kernel_size, settings.open_iterations, settings.close_iterations
        )

    fruit_mask = clean(cv2.bitwise_or(apple_raw, orange_raw))
    if settings.fill_holes:
        fruit_mask = fill_holes(fruit_mask)
    return SegmentationResult(
        color_labels=color_labels,
        families=families,
        apple_mask=clean(apple_raw),
        orange_mask=clean(orange_raw),
        fruit_mask=fruit_mask,
    )
