"""Resizing, blurring and colour-space conversion."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from config.settings import PreprocessingSettings


@dataclass(frozen=True)
class PreprocessedImage:
    """Output of preprocessing. The original image is never modified."""

    hsv: np.ndarray
    scale_x: float  # processed width / original width
    scale_y: float  # processed height / original height


def ensure_bgr_image(image: np.ndarray) -> None:
    """Raise ``ValueError`` unless ``image`` is an 8-bit, 3-channel array."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a 3-channel BGR image.")
    if image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit (uint8) image.")


def resize_keep_aspect(image: np.ndarray, max_dimension: int) -> tuple[np.ndarray, float, float]:
    """Shrink ``image`` so its longest side is at most ``max_dimension``.

    Returns the resized image and the horizontal and vertical scale factors.
    Images that are already small enough are returned as they are.
    """
    if max_dimension <= 0:
        raise ValueError("max_dimension must be positive.")
    height, width = image.shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_dimension:
        return image, 1.0, 1.0
    scale = max_dimension / longest_side
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return resized, new_width / width, new_height / height


def apply_gaussian_blur(image: np.ndarray, kernel_size: int) -> np.ndarray:
    """Reduce noise with a Gaussian blur. A kernel size of 1 disables blurring."""
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Blur kernel size must be a positive odd integer.")
    if kernel_size == 1:
        return image
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def convert_to_hsv(image_bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR image to OpenCV HSV (H 0-179, S and V 0-255)."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)


def preprocess_image(image: np.ndarray, settings: PreprocessingSettings) -> PreprocessedImage:
    """Resize, blur and convert ``image`` to HSV."""
    ensure_bgr_image(image)
    resized, scale_x, scale_y = resize_keep_aspect(image, settings.max_dimension)
    blurred = apply_gaussian_blur(resized, settings.blur_kernel_size)
    return PreprocessedImage(hsv=convert_to_hsv(blurred), scale_x=scale_x, scale_y=scale_y)
