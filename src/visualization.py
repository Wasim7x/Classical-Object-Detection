"""Bounding boxes, labels, mask visualisation and image encoding."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from config.settings import VisualizationSettings
from src.detection import Detection
from src.labels import APPLE, ORANGE, count_labels
from src.segmentation import SegmentationResult

Color = tuple[int, int, int]
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_MASK_FILL_COLOR: Color = (80, 80, 80)  # Pixels added by hole filling and closing.
_OUTLINE_COLOR: Color = (255, 255, 255)


def class_color(label: str, settings: VisualizationSettings) -> Color:
    """Return the BGR box colour for a class label."""
    if label == APPLE:
        return settings.apple_color
    if label == ORANGE:
        return settings.orange_color
    return settings.unknown_color


def text_color_for(background: Color) -> Color:
    """Pick black or white text, whichever contrasts better with ``background``."""
    blue, green, red = background
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    return (0, 0, 0) if luminance > 150 else (255, 255, 255)


def drawing_sizes(image: np.ndarray) -> tuple[int, float, int]:
    """Return line thickness, font scale and text thickness suited to the image size."""
    shortest_side = min(image.shape[:2])
    font_scale = max(0.45, shortest_side / 1100)
    return max(2, round(shortest_side / 300)), font_scale, max(1, round(font_scale * 2))


def draw_label(
    image: np.ndarray,
    text: str,
    anchor: tuple[int, int],
    color: Color,
    font_scale: float,
    thickness: int,
) -> None:
    """Draw ``text`` on a filled background just above ``anchor`` (inside if no room)."""
    (text_width, text_height), baseline = cv2.getTextSize(text, _FONT, font_scale, thickness)
    padding = max(2, text_height // 4)
    box_height = text_height + baseline + 2 * padding
    x = min(max(0, anchor[0]), max(0, image.shape[1] - text_width - 2 * padding))
    top = anchor[1] - box_height if anchor[1] - box_height >= 0 else anchor[1]
    cv2.rectangle(
        image, (x, top), (x + text_width + 2 * padding, top + box_height), color, cv2.FILLED
    )
    text_origin = (x + padding, top + padding + text_height)
    cv2.putText(
        image, text, text_origin, _FONT, font_scale, text_color_for(color), thickness, cv2.LINE_AA
    )


def detection_caption(detection: Detection) -> str:
    """Return the label text drawn above a box, for example '#3 Apple 0.87'."""
    caption = f"#{detection.object_id} {detection.label}"
    if detection.confidence is not None:
        caption += f" {detection.confidence:.2f}"
    return caption


def draw_summary(
    image: np.ndarray, counts: dict[str, int], font_scale: float, thickness: int
) -> None:
    """Draw class counts on a translucent bar in the bottom-left corner."""
    text = f"Apples: {counts['apple']}   Oranges: {counts['orange']}   Unknown: {counts['unknown']}"
    (text_width, text_height), baseline = cv2.getTextSize(text, _FONT, font_scale, thickness)
    padding = max(4, text_height // 2)
    height, width = image.shape[:2]
    right = min(width, text_width + 2 * padding)
    top = max(0, height - text_height - baseline - 2 * padding)
    region = image[top:height, 0:right]
    region[:] = cv2.convertScaleAbs(region, alpha=0.35)  # darken the background
    origin = (padding, height - padding - baseline)
    cv2.putText(image, text, origin, _FONT, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_detections(
    image: np.ndarray, detections: Sequence[Detection], settings: VisualizationSettings
) -> np.ndarray:
    """Return a copy of ``image`` with boxes, labels and a count summary drawn on it."""
    annotated = image.copy()
    line_thickness, font_scale, text_thickness = drawing_sizes(annotated)
    for detection in detections:
        color = class_color(detection.label, settings)
        x, y, width, height = detection.bbox
        cv2.rectangle(annotated, (x, y), (x + width - 1, y + height - 1), color, line_thickness)
        draw_label(
            annotated, detection_caption(detection), (x, y), color, font_scale, text_thickness
        )
    counts = count_labels(detection.label for detection in detections)
    draw_summary(annotated, counts, font_scale, text_thickness)
    return annotated


def create_mask_visualization(
    segmentation: SegmentationResult,
    detections: Sequence[Detection],
    settings: VisualizationSettings,
) -> np.ndarray:
    """Colour-code the segmentation masks and outline each detected region.

    Apple-coloured pixels use the apple colour, orange-coloured pixels the
    orange colour, and pixels added by hole filling are grey.
    """
    view = np.zeros((*segmentation.fruit_mask.shape, 3), dtype=np.uint8)
    view[segmentation.fruit_mask > 0] = _MASK_FILL_COLOR
    view[segmentation.apple_mask > 0] = settings.apple_color
    view[segmentation.orange_mask > 0] = settings.orange_color
    _, font_scale, text_thickness = drawing_sizes(view)
    for detection in detections:
        cv2.drawContours(view, [detection.contour], -1, _OUTLINE_COLOR, 2)
        x, y, _, _ = cv2.boundingRect(detection.contour)
        draw_label(
            view, f"#{detection.object_id}", (x, y), _OUTLINE_COLOR, font_scale, text_thickness
        )
    return view


def encode_image(image: np.ndarray, extension: str, jpeg_quality: int = 90) -> bytes:
    """Encode an image as JPEG or PNG bytes."""
    extension = extension.lower()
    if extension in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    elif extension == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    else:
        raise ValueError(f"Unsupported output format '{extension}'.")
    success, buffer = cv2.imencode(extension, image, params)
    if not success:
        raise RuntimeError(f"Could not encode the image as {extension}.")
    return buffer.tobytes()


def save_image(image: np.ndarray, path: str | Path, jpeg_quality: int = 90) -> Path:
    """Write an image to disk, creating the parent folder if needed."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(encode_image(image, output_path.suffix, jpeg_quality))
    return output_path
