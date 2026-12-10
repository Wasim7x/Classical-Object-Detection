import json
from types import SimpleNamespace

import pytest

from src.evaluation import (
    GroundTruthObject,
    evaluate_detections,
    load_ground_truth,
    precision_recall_f1,
)
from src.geometry import compute_iou, containment_ratio
from src.labels import APPLE, ORANGE, UNKNOWN

TRUTH = [
    GroundTruthObject(APPLE, (0, 0, 100, 100)),
    GroundTruthObject(ORANGE, (200, 0, 100, 100)),
]


def prediction(label: str, bbox: tuple[int, int, int, int]) -> SimpleNamespace:
    return SimpleNamespace(label=label, bbox=bbox)


def test_iou_values():
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert compute_iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0
    assert compute_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_containment_ratio():
    assert containment_ratio((0, 0, 100, 100), (10, 10, 20, 20)) == 1.0


def test_perfect_predictions():
    predictions = [prediction(APPLE, (2, 2, 100, 100)), prediction(ORANGE, (198, 0, 100, 100))]
    result = evaluate_detections(predictions, TRUTH)
    assert result["overall"]["precision"] == 1.0
    assert result["overall"]["recall"] == 1.0
    assert result["overall"]["f1"] == 1.0


def test_missed_object_lowers_recall():
    result = evaluate_detections([prediction(APPLE, (0, 0, 100, 100))], TRUTH)
    assert result["overall"]["precision"] == 1.0
    assert result["overall"]["recall"] == 0.5
    assert result["per_class"][ORANGE]["fn"] == 1


def test_wrong_label_counts_for_localisation_only():
    result = evaluate_detections([prediction(ORANGE, (0, 0, 100, 100))], TRUTH[:1])
    assert result["localization"]["tp"] == 1
    assert result["overall"]["tp"] == 0
    assert result["per_class"][ORANGE]["fp"] == 1
    assert result["per_class"][APPLE]["fn"] == 1


def test_unknown_detection_is_a_false_positive_in_class_metrics():
    result = evaluate_detections([prediction(UNKNOWN, (0, 0, 100, 100))], TRUTH[:1])
    assert result["overall"]["fp"] == 1 and result["overall"]["fn"] == 1
    assert result["localization"]["tp"] == 1


def test_low_overlap_is_not_a_match():
    result = evaluate_detections([prediction(APPLE, (60, 60, 100, 100))], TRUTH[:1])
    assert result["overall"]["tp"] == 0


def test_no_predictions_leaves_precision_undefined():
    metrics = precision_recall_f1(0, 0, 3)
    assert metrics["precision"] is None
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0


def test_load_ground_truth(tmp_path):
    path = tmp_path / "truth.json"
    path.write_text(json.dumps({"objects": [{"label": "orange", "bbox": [1, 2, 30, 40]}]}))
    assert load_ground_truth(path) == [GroundTruthObject(ORANGE, (1, 2, 30, 40))]


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        json.dumps({"objects": [{"label": "apple"}]}),
        json.dumps({"objects": [{"label": "banana", "bbox": [0, 0, 5, 5]}]}),
        json.dumps({"objects": [{"label": "apple", "bbox": [0, 0, -5, 5]}]}),
        json.dumps({"objects": "apple"}),
    ],
)
def test_invalid_ground_truth_raises(tmp_path, content):
    path = tmp_path / "truth.json"
    path.write_text(content)
    with pytest.raises(ValueError):
        load_ground_truth(path)


def test_missing_ground_truth_file_raises(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        load_ground_truth(tmp_path / "missing.json")
