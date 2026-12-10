from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from config.settings import INPUT_DIR, SETTINGS, DetectionSettings
from src.detection import detect_objects, remove_duplicate_detections
from src.evaluation import evaluate_detections, load_ground_truth
from src.image_loader import load_image
from src.labels import APPLE, ORANGE
from src.visualization import create_mask_visualization, draw_detections
from tests.helpers import ORANGE as ORANGE_BGR
from tests.helpers import RED_APPLE, draw_scene


def test_detects_apples_and_oranges(fruit_scene):
    result = detect_objects(fruit_scene)
    assert result.counts == {"total": 5, "apple": 3, "orange": 2, "unknown": 0}


def test_detections_have_sequential_ids_and_valid_scores(fruit_scene):
    detections = detect_objects(fruit_scene).detections
    assert [detection.object_id for detection in detections] == [1, 2, 3, 4, 5]
    assert all(0.0 <= detection.confidence <= 1.0 for detection in detections)


def test_ids_follow_reading_order(fruit_scene):
    detections = detect_objects(fruit_scene).detections
    top_row = [detection.label for detection in detections[:3]]
    assert top_row == [APPLE, ORANGE, APPLE]


def test_touching_fruits_are_detected_separately():
    image = draw_scene(
        [((200, 200), 70, ORANGE_BGR), ((335, 200), 70, ORANGE_BGR), ((470, 200), 70, RED_APPLE)]
    )
    result = detect_objects(image)
    assert result.counts["orange"] == 2
    assert result.counts["apple"] == 1


def test_blank_image_has_no_detections():
    result = detect_objects(np.full((300, 400, 3), 200, dtype=np.uint8))
    assert result.detections == []
    assert result.counts["total"] == 0


def test_tiny_fruit_coloured_specks_are_ignored():
    image = draw_scene([((100, 100), 4, RED_APPLE), ((300, 200), 3, ORANGE_BGR)])
    assert detect_objects(image).counts["total"] == 0


def test_boxes_are_reported_in_original_image_coordinates():
    image = draw_scene([((800, 500), 200, RED_APPLE)], size=(1000, 1600))
    result = detect_objects(image)
    assert result.processed_size == (800, 500)
    x, y, width, height = result.detections[0].bbox
    assert (x, y) == pytest.approx((600, 300), abs=6)
    assert (width, height) == pytest.approx((401, 401), abs=8)


def test_input_image_is_not_modified(fruit_scene):
    original = fruit_scene.copy()
    detect_objects(fruit_scene)
    assert np.array_equal(fruit_scene, original)


def test_duplicate_detections_are_removed(fruit_scene):
    detection = detect_objects(fruit_scene).detections[0]
    x, y, width, height = detection.bbox
    shifted = replace(detection, bbox=(x + 2, y + 2, width, height))
    kept = remove_duplicate_detections([detection, shifted], DetectionSettings())
    assert len(kept) == 1


def test_result_serialises_to_plain_dict(fruit_scene):
    data = detect_objects(fruit_scene).to_dict()
    assert data["summary"]["total"] == 5
    first = data["detections"][0]
    assert set(first["bbox"]) == {"x", "y", "width", "height"}
    assert first["label"] in {"Apple", "Orange", "Unknown"}


def test_annotation_returns_new_image_of_same_size(fruit_scene):
    original = fruit_scene.copy()
    result = detect_objects(fruit_scene)
    annotated = draw_detections(fruit_scene, result.detections, SETTINGS.visualization)
    assert annotated.shape == fruit_scene.shape
    assert not np.array_equal(annotated, fruit_scene)
    assert np.array_equal(fruit_scene, original)


def test_mask_visualisation_matches_processed_size(fruit_scene):
    result = detect_objects(fruit_scene)
    view = create_mask_visualization(result.segmentation, result.detections, SETTINGS.visualization)
    assert view.shape == (480, 640, 3)
    assert view.any()


@pytest.mark.skipif(
    not (INPUT_DIR / "sample_ground_truth.json").exists(), reason="sample image not generated"
)
def test_sample_image_matches_its_ground_truth():
    ground_truth = load_ground_truth(INPUT_DIR / "sample_ground_truth.json")
    image = load_image(Path(INPUT_DIR / "sample_image.jpg"))
    evaluation = evaluate_detections(detect_objects(image).detections, ground_truth)
    assert evaluation["overall"]["recall"] == 1.0
    assert evaluation["overall"]["precision"] == 1.0
