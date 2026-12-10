from dataclasses import replace

import numpy as np
import pytest

from config.settings import SETTINGS
from src.image_loader import ImageLoadError, load_image, load_image_from_bytes
from tests.helpers import encode


@pytest.fixture
def small_image() -> np.ndarray:
    return np.full((64, 80, 3), 127, dtype=np.uint8)


@pytest.mark.parametrize("extension", [".jpg", ".jpeg", ".png", ".JPG"])
def test_loads_supported_formats(tmp_path, small_image, extension):
    encoding = ".png" if extension.lower() == ".png" else ".jpg"
    path = tmp_path / f"image{extension}"
    path.write_bytes(encode(small_image, encoding))
    image = load_image(path)
    assert image.shape == (64, 80, 3)
    assert image.dtype == np.uint8


def test_loads_path_with_non_ascii_characters(tmp_path, small_image):
    path = tmp_path / "äpfel_und_orangen.png"
    path.write_bytes(encode(small_image))
    assert load_image(path).shape == (64, 80, 3)


def test_missing_file_raises(tmp_path):
    with pytest.raises(ImageLoadError, match="not found"):
        load_image(tmp_path / "missing.jpg")


def test_directory_path_raises(tmp_path):
    with pytest.raises(ImageLoadError, match="not found"):
        load_image(tmp_path)


@pytest.mark.parametrize("filename", ["image.bmp", "image.gif", "notes.txt"])
def test_unsupported_extension_raises(small_image, filename):
    with pytest.raises(ImageLoadError, match="Unsupported file format"):
        load_image_from_bytes(encode(small_image), filename)


def test_missing_extension_raises(small_image):
    with pytest.raises(ImageLoadError, match="no extension"):
        load_image_from_bytes(encode(small_image), "image")


def test_empty_file_raises():
    with pytest.raises(ImageLoadError, match="empty"):
        load_image_from_bytes(b"", "image.png")


def test_non_image_content_raises():
    with pytest.raises(ImageLoadError, match="not a valid JPEG or PNG"):
        load_image_from_bytes(b"GIF89a fake content", "image.png")


def test_corrupted_jpeg_raises():
    with pytest.raises(ImageLoadError, match="could not be decoded"):
        load_image_from_bytes(b"\xff\xd8\xff" + b"\x00" * 100, "broken.jpg")


def test_too_small_image_raises():
    tiny = np.zeros((10, 10, 3), dtype=np.uint8)
    with pytest.raises(ImageLoadError, match="too small"):
        load_image_from_bytes(encode(tiny), "tiny.png")


def test_file_above_size_limit_raises(small_image):
    settings = replace(SETTINGS.loading, max_file_size_mb=0.00001)  # about 10 bytes
    with pytest.raises(ImageLoadError, match="larger than"):
        load_image_from_bytes(encode(small_image), "image.png", settings)


def test_png_with_alpha_channel_is_converted_to_bgr():
    rgba = np.full((40, 40, 4), 200, dtype=np.uint8)
    image = load_image_from_bytes(encode(rgba), "alpha.png")
    assert image.shape == (40, 40, 3)
