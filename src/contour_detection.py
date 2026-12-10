"""Contour extraction, separation of touching objects and area filtering."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from config.settings import ContourSettings


@dataclass(frozen=True)
class SeedCircle:
    """Largest inscribed circle around a distance-transform peak."""

    x: float
    y: float
    radius: float


def find_external_contours(mask: np.ndarray) -> list[np.ndarray]:
    """Return the outer contours of all foreground regions in a binary mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)


def neck_width(blob_distance: np.ndarray, first: SeedCircle, second: SeedCircle) -> float:
    """Smallest distance-transform value on the straight line between two seeds.

    This is half the width of the narrowest point (the "neck") between them.
    """
    steps = max(2, int(math.hypot(second.x - first.x, second.y - first.y)))
    xs = np.linspace(first.x, second.x, steps).round().astype(int)
    ys = np.linspace(first.y, second.y, steps).round().astype(int)
    return float(blob_distance[ys, xs].min())


def find_seed_circles(blob_distance: np.ndarray, settings: ContourSettings) -> list[SeedCircle]:
    """Find one seed circle per round object in a blob.

    Seeds are local maxima of the distance transform. Peaks weaker than
    ``min_peak_ratio`` times the blob's strongest peak are ignored. A weaker
    peak is kept as a separate object only if the blob narrows to a neck
    between it and every stronger peak; otherwise both belong to one object.
    """
    peak = float(blob_distance.max())
    if peak <= 0:
        return []
    window_radius = max(1, round(settings.peak_window_ratio * peak))
    # A square window keeps the max filter fast (OpenCV applies it separably).
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * window_radius + 1,) * 2)
    is_peak = (blob_distance >= cv2.dilate(blob_distance, kernel)) & (
        blob_distance >= settings.min_peak_ratio * peak
    )
    count, peak_labels, _, centroids = cv2.connectedComponentsWithStats(is_peak.astype(np.uint8))
    candidates = sorted(
        (
            SeedCircle(float(cx), float(cy), float(blob_distance[peak_labels == label].max()))
            for label, (cx, cy) in enumerate(centroids[1:count], start=1)
        ),
        key=lambda seed: seed.radius,
        reverse=True,
    )
    seeds: list[SeedCircle] = []
    for candidate in candidates:
        if all(
            neck_width(blob_distance, seed, candidate) < settings.neck_ratio * candidate.radius
            for seed in seeds
        ):
            seeds.append(candidate)
    return seeds


def partition_blob(
    blob: np.ndarray, seeds: list[SeedCircle], max_radius_factor: float
) -> list[np.ndarray]:
    """Split a blob into one region per seed circle.

    Each pixel goes to the seed whose circle edge is nearest, so the cut between
    two touching round objects passes through their contact point. Pixels
    farther than ``max_radius_factor`` times the seed radius from its centre are
    dropped; this trims thin background leaks attached to a fruit.
    """
    if not seeds:
        return []
    ys, xs = np.nonzero(blob)
    best_edge_distance = np.full(xs.size, np.inf)
    owner = np.zeros(xs.size, dtype=np.int32)
    owner_center_distance = np.zeros(xs.size)
    for index, seed in enumerate(seeds):
        center_distance = np.hypot(xs - seed.x, ys - seed.y)
        closer = center_distance - seed.radius < best_edge_distance
        best_edge_distance[closer] = center_distance[closer] - seed.radius
        owner[closer] = index
        owner_center_distance[closer] = center_distance[closer]
    radii = np.array([seed.radius for seed in seeds])
    within_reach = owner_center_distance <= max_radius_factor * radii[owner]
    parts = []
    for index in range(len(seeds)):
        selected = (owner == index) & within_reach
        part = np.zeros_like(blob)
        part[ys[selected], xs[selected]] = True
        parts.append(part)
    return parts


def smooth_region(region: np.ndarray, kernel_size: int) -> np.ndarray:
    """Open a boolean region with an elliptical kernel.

    This removes protrusions thinner than the kernel, such as stems, leaves
    and speckled background leaks, and smooths a jagged outline.
    """
    if kernel_size < 3:
        return region
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0


def largest_contour(region: np.ndarray, offset: tuple[int, int] = (0, 0)) -> np.ndarray | None:
    """Return the largest outer contour of a region, shifted by ``offset``."""
    contours, _ = cv2.findContours(
        region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=offset
    )
    return max(contours, key=cv2.contourArea) if contours else None


def split_touching_objects(
    mask: np.ndarray, settings: ContourSettings, min_area: float = 0.0
) -> list[np.ndarray]:
    """Return one contour per object, separating touching round objects.

    Blobs smaller than ``min_area`` are skipped because they cannot contain a
    valid object.
    """
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    contours = []
    for component in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[component])
        if area < min_area:
            continue
        roi = (slice(y, y + height), slice(x, x + width))
        blob = components[roi] == component
        blob_distance = np.where(blob, distance[roi], 0).astype(np.float32)
        seeds = find_seed_circles(blob_distance, settings)
        parts = partition_blob(blob, seeds, settings.max_radius_factor)
        for seed, part in zip(seeds, parts, strict=True):
            kernel_size = round(settings.smoothing_ratio * seed.radius) | 1
            contour = largest_contour(smooth_region(part, kernel_size), offset=(x, y))
            if contour is not None:
                contours.append(contour)
    return contours


def filter_contours_by_area(
    contours: list[np.ndarray], min_area: float, max_area: float
) -> list[np.ndarray]:
    """Keep contours whose area lies within ``[min_area, max_area]``."""
    return [contour for contour in contours if min_area <= cv2.contourArea(contour) <= max_area]


def area_limits(image_shape: tuple[int, ...], settings: ContourSettings) -> tuple[float, float]:
    """Convert the configured area ratios into pixel areas for this image."""
    image_area = float(image_shape[0] * image_shape[1])
    min_area = max(settings.min_area_ratio * image_area, float(settings.min_area_pixels))
    return min_area, settings.max_area_ratio * image_area


def extract_object_contours(mask: np.ndarray, settings: ContourSettings) -> list[np.ndarray]:
    """Find one contour per candidate object in the fruit mask."""
    min_area, max_area = area_limits(mask.shape, settings)
    if settings.split_touching:
        contours = split_touching_objects(mask, settings, min_area)
    else:
        contours = find_external_contours(mask)
    return filter_contours_by_area(contours, min_area, max_area)
