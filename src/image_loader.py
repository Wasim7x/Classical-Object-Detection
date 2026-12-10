"""Image loading and validation for files on disk and uploaded bytes."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from config.settings import SETTINGS, LoadingSettings

_JPEG_SIGNATURE = b"\xff\xd8\xff"
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class ImageLoadError(ValueError):
    """Raised when an image cannot be loaded or fails validation."""


def validate_extension(filename: str, allowed_extensions: tuple[str, ...]) -> str:
    """Return the lower-case extension of ``filename`` if it is allowed."""
    extension = Path(filename).suffix.lower()
    allowed = ", ".join(allowed_extensions)
    if not extension:
        raise ImageLoadError(f"The file has no extension. Allowed formats: {allowed}.")
    if extension not in allowed_extensions:
        raise ImageLoadError(f"Unsupported file format '{extension}'. Allowed formats: {allowed}.")
    return extension


def validate_file_size(size_bytes: int, max_file_size_mb: float) -> None:
    """Reject empty files and files above the configured size limit."""
    if size_bytes == 0:
        raise ImageLoadError("The file is empty.")
    if size_bytes > max_file_size_mb * 1024 * 1024:
        raise ImageLoadError(f"The file is larger than the {max_file_size_mb:g} MB limit.")


def decode_image(data: bytes, min_dimension: int) -> np.ndarray:
    """Decode JPEG or PNG bytes into a BGR image."""
    if not (data.startswith(_JPEG_SIGNATURE) or data.startswith(_PNG_SIGNATURE)):
        raise ImageLoadError("The file content is not a valid JPEG or PNG image.")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ImageLoadError("The image could not be decoded. The file may be corrupted.")
    height, width = image.shape[:2]
    if min(height, width) < min_dimension:
        raise ImageLoadError(
            f"The image is too small ({width}x{height}). "
            f"Both sides must be at least {min_dimension} pixels."
        )
    return image


def load_image_from_bytes(
    data: bytes, filename: str, settings: LoadingSettings = SETTINGS.loading
) -> np.ndarray:
    """Validate and decode an uploaded image."""
    validate_extension(filename, settings.allowed_extensions)
    validate_file_size(len(data), settings.max_file_size_mb)
    return decode_image(data, settings.min_image_dimension)


def load_image(path: str | Path, settings: LoadingSettings = SETTINGS.loading) -> np.ndarray:
    """Validate and load an image file from disk.

    The bytes are read with Python and decoded with ``cv2.imdecode`` so that
    paths containing non-ASCII characters also work on Windows.
    """
    image_path = Path(path)
    if not image_path.is_file():
        raise ImageLoadError(f"Image file not found: {image_path}")
    return load_image_from_bytes(image_path.read_bytes(), image_path.name, settings)
