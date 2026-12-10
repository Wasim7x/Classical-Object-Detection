import numpy as np
import pytest

from config.settings import PreprocessingSettings
from src.preprocessing import (
    apply_gaussian_blur,
    convert_to_hsv,
    preprocess_image,
    resize_keep_aspect,
)


def test_resize_landscape_keeps_aspect_ratio():
    image = np.zeros((1000, 2000, 3), dtype=np.uint8)
    resized, scale_x, scale_y = resize_keep_aspect(image, 800)
    assert resized.shape[:2] == (400, 800)
    assert scale_x == pytest.approx(0.4)
    assert scale_y == pytest.approx(0.4)


def test_resize_portrait_limits_longest_side():
    image = np.zeros((1200, 900, 3), dtype=np.uint8)
    resized, _, _ = resize_keep_aspect(image, 800)
    assert resized.shape[:2] == (800, 600)


def test_small_image_is_not_upscaled_or_copied():
    image = np.zeros((300, 400, 3), dtype=np.uint8)
    resized, scale_x, scale_y = resize_keep_aspect(image, 800)
    assert resized is image
    assert (scale_x, scale_y) == (1.0, 1.0)


def test_resize_rejects_non_positive_dimension():
    with pytest.raises(ValueError):
        resize_keep_aspect(np.zeros((10, 10, 3), dtype=np.uint8), 0)


@pytest.mark.parametrize("kernel_size", [0, 4, -3])
def test_blur_rejects_invalid_kernel(kernel_size):
    with pytest.raises(ValueError):
        apply_gaussian_blur(np.zeros((10, 10, 3), dtype=np.uint8), kernel_size)


def test_blur_reduces_noise():
    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 256, size=(100, 100, 3), dtype=np.uint8)
    blurred = apply_gaussian_blur(noisy, 5)
    assert blurred.std() < noisy.std() * 0.6


def test_blur_with_kernel_one_returns_input():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    assert apply_gaussian_blur(image, 1) is image


@pytest.mark.parametrize(
    ("bgr", "expected_hue"),
    [((0, 0, 255), 0), ((0, 255, 0), 60), ((255, 0, 0), 120)],
)
def test_convert_to_hsv_uses_opencv_hue_scale(bgr, expected_hue):
    image = np.full((2, 2, 3), bgr, dtype=np.uint8)
    hsv = convert_to_hsv(image)
    assert hsv.shape == image.shape
    assert int(hsv[0, 0, 0]) == expected_hue
    assert int(hsv[0, 0, 1]) == 255


def test_preprocess_leaves_original_unchanged(fruit_scene):
    original = fruit_scene.copy()
    result = preprocess_image(fruit_scene, PreprocessingSettings(max_dimension=320))
    assert np.array_equal(fruit_scene, original)
    assert result.hsv.shape == (240, 320, 3)
    assert result.scale_x == pytest.approx(0.5)


@pytest.mark.parametrize(
    "image",
    [np.zeros((50, 50), dtype=np.uint8), np.zeros((50, 50, 3), dtype=np.float32), "not an image"],
)
def test_preprocess_rejects_invalid_input(image):
    with pytest.raises(ValueError):
        preprocess_image(image, PreprocessingSettings())
