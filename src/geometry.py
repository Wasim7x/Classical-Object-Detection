"""Bounding-box helpers. Boxes are ``(x, y, width, height)`` tuples."""

from __future__ import annotations

BBox = tuple[int, int, int, int]


def box_area(box: BBox) -> int:
    return max(0, box[2]) * max(0, box[3])


def intersection_area(box_a: BBox, box_b: BBox) -> int:
    """Area of the overlap between two boxes."""
    left = max(box_a[0], box_b[0])
    top = max(box_a[1], box_b[1])
    right = min(box_a[0] + box_a[2], box_b[0] + box_b[2])
    bottom = min(box_a[1] + box_a[3], box_b[1] + box_b[3])
    return max(0, right - left) * max(0, bottom - top)


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    """Intersection over union of two boxes (0.0 when they do not overlap)."""
    overlap = intersection_area(box_a, box_b)
    union = box_area(box_a) + box_area(box_b) - overlap
    return overlap / union if union > 0 else 0.0


def containment_ratio(box_a: BBox, box_b: BBox) -> float:
    """Share of the smaller box that lies inside the other box."""
    smaller = min(box_area(box_a), box_area(box_b))
    return intersection_area(box_a, box_b) / smaller if smaller > 0 else 0.0


def scale_box(box: BBox, scale_x: float, scale_y: float, width: int, height: int) -> BBox:
    """Map a box from processed-image pixels back to original-image pixels."""
    x, y, box_width, box_height = box
    left = min(width, max(0, round(x / scale_x)))
    top = min(height, max(0, round(y / scale_y)))
    right = min(width, max(0, round((x + box_width) / scale_x)))
    bottom = min(height, max(0, round((y + box_height) / scale_y)))
    return left, top, right - left, bottom - top
