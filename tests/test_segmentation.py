import numpy as np

from config.settings import HSVRange, SegmentationSettings
from src.labels import APPLE, ORANGE
from src.preprocessing import convert_to_hsv
from src.segmentation import (
    build_color_label_map,
    clean_mask,
    fill_holes,
    hsv_range_mask,
    segment_fruits,
)
from tests.helpers import ORANGE as ORANGE_BGR
from tests.helpers import RED_APPLE, draw_scene


def hsv_row(*values: tuple[int, int, int]) -> np.ndarray:
    """Build a 1 x N HSV image from explicit HSV values."""
    return np.array([values], dtype=np.uint8)


def test_red_range_wraps_around_hue_zero():
    red = HSVRange("red", lower=(160, 90, 40), upper=(8, 255, 255))
    assert red.wraps_hue
    mask = hsv_row((2, 200, 200), (175, 200, 200), (90, 200, 200), (100, 200, 200))
    assert hsv_range_mask(mask, red).ravel().tolist() == [255, 255, 0, 0]


def test_non_wrapping_range():
    orange = HSVRange("orange", lower=(9, 120, 80), upper=(22, 255, 255))
    pixels = hsv_row((15, 200, 200), (5, 200, 200), (30, 200, 200))
    assert hsv_range_mask(pixels, orange).ravel().tolist() == [255, 0, 0]


def test_low_saturation_and_dark_pixels_are_rejected():
    red = HSVRange("red", lower=(160, 90, 40), upper=(8, 255, 255))
    highlight_and_shadow = hsv_row((2, 20, 250), (2, 200, 10))
    assert hsv_range_mask(highlight_and_shadow, red).ravel().tolist() == [0, 0]


def test_color_label_map_assigns_each_family():
    settings = SegmentationSettings()
    pixels = hsv_row((2, 200, 200), (28, 200, 200), (50, 200, 200), (15, 200, 200), (0, 0, 200))
    labels, families = build_color_label_map(pixels, settings)
    names = [families[i - 1].name if i else None for i in labels.ravel()]
    assert names == ["red", "yellow", "green", "orange", None]
    assert {family.name: family.fruit_label for family in families}["orange"] == ORANGE
    assert {family.name: family.fruit_label for family in families}["green"] == APPLE


def test_clean_mask_removes_speckles_and_closes_gaps():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:80, 20:80] = 255
    mask[50, 22:78] = 0  # thin crack
    mask[5, 5] = 255  # isolated noise pixel
    cleaned = clean_mask(mask, kernel_size=5, open_iterations=1, close_iterations=2)
    assert cleaned[5, 5] == 0
    assert cleaned[50, 50] == 255


def test_fill_holes_fills_enclosed_regions():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:90, 10:90] = 255
    mask[40:60, 40:60] = 0
    filled = fill_holes(mask)
    assert filled[50, 50] == 255
    assert filled[5, 5] == 0


def test_segment_fruits_separates_apple_and_orange():
    image = draw_scene([((80, 80), 40, RED_APPLE), ((220, 80), 40, ORANGE_BGR)], size=(160, 300))
    result = segment_fruits(convert_to_hsv(image), SegmentationSettings())
    assert result.apple_mask[80, 80] == 255 and result.orange_mask[80, 80] == 0
    assert result.orange_mask[80, 220] == 255 and result.apple_mask[80, 220] == 0
    assert result.fruit_mask[80, 80] == 255 and result.fruit_mask[80, 220] == 255
    assert result.fruit_mask[5, 5] == 0  # grey background


def test_hole_filling_covers_specular_highlight():
    image = draw_scene([((80, 80), 50, RED_APPLE)], size=(160, 160))
    image[70:85, 70:85] = (250, 250, 250)  # white highlight: not a fruit colour
    result = segment_fruits(convert_to_hsv(image), SegmentationSettings())
    assert result.fruit_mask[77, 77] == 255
