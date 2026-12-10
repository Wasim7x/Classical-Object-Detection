"""Test helpers: small synthetic scenes drawn with flat colours (BGR)."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

BACKGROUND = (200, 200, 200)
RED_APPLE = (40, 30, 200)
GREEN_APPLE = (50, 190, 90)
ORANGE = (20, 140, 245)

Circle = tuple[tuple[int, int], int, tuple[int, int, int]]


def draw_scene(circles: Sequence[Circle], size: tuple[int, int] = (480, 640)) -> np.ndarray:
    """Draw filled circles ``(center, radius, colour)`` on a grey background."""
    image = np.full((*size, 3), BACKGROUND, dtype=np.uint8)
    for center, radius, color in circles:
        cv2.circle(image, center, radius, color, thickness=cv2.FILLED, lineType=cv2.LINE_AA)
    return image


def encode(image: np.ndarray, extension: str = ".png") -> bytes:
    """Encode an image to JPEG or PNG bytes."""
    success, buffer = cv2.imencode(extension, image)
    assert success
    return buffer.tobytes()
