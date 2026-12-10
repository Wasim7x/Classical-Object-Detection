import cv2
import numpy as np
import pytest

from config.settings import ContourSettings, SegmentationSettings
from src.contour_detection import (
    extract_object_contours,
    filter_contours_by_area,
    find_external_contours,
    split_touching_objects,
)
from src.feature_extraction import circular_mean_hue, compute_shape_features, extract_features
from src.preprocessing import convert_to_hsv
from src.segmentation import segment_fruits
from tests.helpers import RED_APPLE, draw_scene


def circles_mask(circles, size=(200, 300)) -> np.ndarray:
    mask = np.zeros(size, dtype=np.uint8)
    for center, radius in circles:
        cv2.circle(mask, center, radius, 255, thickness=cv2.FILLED)
    return mask


def test_touching_circles_are_split_into_two_regions():
    mask = circles_mask([((100, 100), 50), ((195, 100), 50)])  # overlap of 5 px
    contours = split_touching_objects(mask, ContourSettings())
    assert len(contours) == 2
    left, right = sorted(cv2.boundingRect(contour)[0] for contour in contours)
    assert left == pytest.approx(50, abs=3)
    assert right > 140


def test_touching_circles_of_different_size_are_split():
    mask = circles_mask([((100, 100), 60), ((190, 100), 40)])
    assert len(split_touching_objects(mask, ContourSettings())) == 2


def test_single_circle_is_not_split():
    mask = circles_mask([((150, 100), 60)])
    assert len(split_touching_objects(mask, ContourSettings())) == 1


def test_heavily_overlapping_circles_are_split():
    mask = circles_mask([((110, 100), 50), ((180, 100), 50)], size=(200, 300))  # 30 px overlap
    assert len(split_touching_objects(mask, ContourSettings())) == 2


def test_thin_leak_attached_to_circle_is_trimmed():
    mask = circles_mask([((100, 100), 50)], size=(200, 300))
    mask[95:105, 150:290] = 255  # thin strip, like a table edge touching a fruit
    contours = extract_object_contours(mask, ContourSettings())
    assert len(contours) == 1
    x, _, width, _ = cv2.boundingRect(contours[0])
    assert x + width < 170


def test_splitting_can_be_disabled():
    mask = circles_mask([((100, 100), 50), ((195, 100), 50)], size=(300, 400))
    settings = ContourSettings(split_touching=False)
    assert len(extract_object_contours(mask, settings)) == 1
    assert len(extract_object_contours(mask, ContourSettings())) == 2


def test_area_filter_removes_too_small_and_too_large_regions():
    mask = circles_mask([((40, 40), 5), ((150, 100), 40)])
    contours = find_external_contours(mask)
    kept = filter_contours_by_area(contours, min_area=500, max_area=10_000)
    assert len(contours) == 2 and len(kept) == 1


def test_shape_features_of_circle():
    contour = find_external_contours(circles_mask([((150, 100), 60)]))[0]
    shape = compute_shape_features(contour)
    assert shape.area == pytest.approx(np.pi * 60**2, rel=0.03)
    assert shape.circularity > 0.85
    assert shape.aspect_ratio == pytest.approx(1.0, abs=0.03)
    assert shape.solidity > 0.97
    assert shape.bbox[2] == pytest.approx(121, abs=2)


def test_shape_features_of_elongated_rectangle():
    mask = np.zeros((200, 300), dtype=np.uint8)
    mask[90:110, 20:280] = 255
    shape = compute_shape_features(find_external_contours(mask)[0])
    assert shape.aspect_ratio > 10
    assert shape.circularity < 0.3


def test_color_features_of_red_region():
    image = draw_scene([((150, 100), 60, RED_APPLE)], size=(200, 300))
    hsv = convert_to_hsv(image)
    segmentation = segment_fruits(hsv, SegmentationSettings())
    contour = find_external_contours(segmentation.fruit_mask)[0]
    features = extract_features(contour, hsv, segmentation)
    assert features.color.dominant_color == "red"
    assert features.color.family_fractions["red"] > 0.9
    assert features.color.class_fractions["Apple"] > 0.9
    hue = features.color.mean_hue
    assert min(hue, 180 - hue) < 5  # red sits at the hue wrap-around


def test_circular_mean_hue_handles_wrap_around():
    hue = circular_mean_hue(np.array([178.0, 2.0]), np.array([1.0, 1.0]))
    assert min(hue, 180 - hue) < 0.5
