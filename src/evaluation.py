"""Optional evaluation against manually entered ground-truth boxes.

Metrics are only computed when ground truth is supplied. Without annotations
the pipeline reports counts, not accuracy.

Ground-truth JSON format (boxes in original-image pixels)::

    {"objects": [{"label": "apple", "bbox": [x, y, width, height]}, ...]}
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from src.detection import Detection
from src.geometry import BBox, compute_iou
from src.labels import FRUIT_LABELS, count_labels, normalize_label


@dataclass(frozen=True)
class GroundTruthObject:
    label: str
    bbox: BBox


def parse_ground_truth_object(entry: object, index: int) -> GroundTruthObject:
    """Validate one ground-truth entry."""
    if not isinstance(entry, dict) or "label" not in entry or "bbox" not in entry:
        raise ValueError(f"Ground-truth object {index} needs 'label' and 'bbox' fields.")
    label = normalize_label(str(entry["label"]))
    if label not in FRUIT_LABELS:
        raise ValueError(f"Ground-truth object {index} must be labelled apple or orange.")
    bbox = entry["bbox"]
    if (
        not isinstance(bbox, (list, tuple))
        or len(bbox) != 4
        or not all(isinstance(value, (int, float)) for value in bbox)
        or bbox[2] <= 0
        or bbox[3] <= 0
    ):
        raise ValueError(
            f"Ground-truth object {index} needs bbox [x, y, width, height] with positive size."
        )
    return GroundTruthObject(label, tuple(int(round(value)) for value in bbox))


def load_ground_truth(path: str | Path) -> list[GroundTruthObject]:
    """Load ground-truth boxes from a JSON file."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"Ground-truth file not found: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Ground-truth file is not valid JSON: {error}") from error
    entries = data.get("objects") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise ValueError("Ground-truth JSON must contain an 'objects' list.")
    return [parse_ground_truth_object(entry, index) for index, entry in enumerate(entries)]


def match_boxes(
    predictions: Sequence[tuple[str, BBox]],
    ground_truth: Sequence[GroundTruthObject],
    iou_threshold: float,
    class_aware: bool,
) -> list[tuple[int, int, float]]:
    """Greedily pair predictions with ground truth, highest IoU first.

    Returns ``(prediction_index, ground_truth_index, iou)`` tuples. Each box is
    used at most once.
    """
    candidates = []
    for p_index, (label, box) in enumerate(predictions):
        for g_index, truth in enumerate(ground_truth):
            if class_aware and label != truth.label:
                continue
            iou = compute_iou(box, truth.bbox)
            if iou >= iou_threshold:
                candidates.append((iou, p_index, g_index))
    matches, used_predictions, used_truths = [], set(), set()
    for iou, p_index, g_index in sorted(candidates, reverse=True):
        if p_index not in used_predictions and g_index not in used_truths:
            matches.append((p_index, g_index, iou))
            used_predictions.add(p_index)
            used_truths.add(g_index)
    return matches


def precision_recall_f1(true_positives: int, false_positives: int, false_negatives: int) -> dict:
    """Return counts plus precision, recall and F1 (``None`` when undefined)."""
    predicted = true_positives + false_positives
    actual = true_positives + false_negatives
    f1_denominator = 2 * true_positives + false_positives + false_negatives
    return {
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
        "precision": true_positives / predicted if predicted else None,
        "recall": true_positives / actual if actual else None,
        "f1": 2 * true_positives / f1_denominator if f1_denominator else None,
    }


def evaluate_detections(
    detections: Sequence[Detection],
    ground_truth: Sequence[GroundTruthObject],
    iou_threshold: float = 0.5,
) -> dict:
    """Compare detections with ground truth.

    ``localization`` ignores class labels (did we find the objects?), while
    ``overall`` and ``per_class`` also require the label to be correct.
    Unknown detections count as false positives in the class-aware metrics.
    """
    predictions = [(detection.label, detection.bbox) for detection in detections]
    class_matches = match_boxes(predictions, ground_truth, iou_threshold, class_aware=True)
    location_matches = match_boxes(predictions, ground_truth, iou_threshold, class_aware=False)

    per_class = {}
    for label in FRUIT_LABELS:
        true_positives = sum(
            1 for p_index, _, _ in class_matches if predictions[p_index][0] == label
        )
        predicted = sum(1 for predicted_label, _ in predictions if predicted_label == label)
        actual = sum(1 for truth in ground_truth if truth.label == label)
        per_class[label] = precision_recall_f1(
            true_positives, predicted - true_positives, actual - true_positives
        )

    def summary(matches: list[tuple[int, int, float]]) -> dict:
        return precision_recall_f1(
            len(matches), len(predictions) - len(matches), len(ground_truth) - len(matches)
        )

    localization = summary(location_matches)
    localization["mean_iou"] = (
        sum(iou for _, _, iou in location_matches) / len(location_matches)
        if location_matches
        else None
    )
    return {
        "iou_threshold": iou_threshold,
        "localization": localization,
        "overall": summary(class_matches),
        "per_class": per_class,
        "predicted_counts": count_labels(label for label, _ in predictions),
        "ground_truth_counts": count_labels(truth.label for truth in ground_truth),
    }


def format_evaluation(evaluation: dict) -> str:
    """Format evaluation results as a short plain-text report."""

    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    def line(name: str, metrics: dict) -> str:
        return (
            f"  {name:<13} TP={metrics['tp']:<3} FP={metrics['fp']:<3} FN={metrics['fn']:<3} "
            f"precision={fmt(metrics['precision'])} recall={fmt(metrics['recall'])} "
            f"f1={fmt(metrics['f1'])}"
        )

    rows = [f"Evaluation (IoU >= {evaluation['iou_threshold']:.2f})"]
    rows.append(line("Localization", evaluation["localization"]))
    rows.append(f"  {'':<13} mean IoU={fmt(evaluation['localization']['mean_iou'])}")
    rows.append(line("Overall", evaluation["overall"]))
    rows.extend(line(label, metrics) for label, metrics in evaluation["per_class"].items())
    return "\n".join(rows)
