"""Complete detection pipeline and result aggregation."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, replace

import numpy as np

from config.settings import SETTINGS, DetectionSettings, Settings
from src.classifier import Classification, classify_region
from src.contour_detection import extract_object_contours
from src.feature_extraction import RegionFeatures, extract_features
from src.geometry import BBox, compute_iou, containment_ratio, scale_box
from src.labels import UNKNOWN, count_labels
from src.preprocessing import PreprocessedImage, preprocess_image
from src.segmentation import SegmentationResult, segment_fruits


@dataclass(frozen=True)
class Detection:
    object_id: int
    label: str
    confidence: float | None
    bbox: BBox  # Original-image pixels.
    contour: np.ndarray  # Processed-image pixels.
    features: RegionFeatures
    classification: Classification

    def to_dict(self) -> dict:
        x, y, width, height = self.bbox
        features = self.features.to_dict()
        features["shape"]["processed_bbox"] = features["shape"].pop("bbox")
        return {
            "id": self.object_id,
            "label": self.label,
            "confidence": self.confidence,
            "bbox": {"x": x, "y": y, "width": width, "height": height},
            "scores": self.classification.scores,
            "reason": self.classification.reason,
            "features": features,
        }


@dataclass(frozen=True)
class DetectionResult:
    detections: list[Detection]
    original_size: tuple[int, int]  # width, height
    processed_size: tuple[int, int]  # width, height
    segmentation: SegmentationResult
    processing_time_ms: float

    @property
    def counts(self) -> dict[str, int]:
        return count_labels(detection.label for detection in self.detections)

    def to_dict(self) -> dict:
        return round_floats(
            {
                "summary": self.counts,
                "detections": [detection.to_dict() for detection in self.detections],
                "image_size": {"width": self.original_size[0], "height": self.original_size[1]},
                "processed_size": {
                    "width": self.processed_size[0],
                    "height": self.processed_size[1],
                },
                "processing_time_ms": self.processing_time_ms,
            }
        )


def round_floats(value, digits: int = 3):
    """Round every float in a nested structure of dicts and lists."""
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {key: round_floats(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [round_floats(item, digits) for item in value]
    return value


def is_duplicate(box_a: BBox, box_b: BBox, settings: DetectionSettings) -> bool:
    """Return True if two boxes overlap enough to describe the same object."""
    return (
        compute_iou(box_a, box_b) > settings.duplicate_iou_threshold
        or containment_ratio(box_a, box_b) > settings.containment_threshold
    )


def remove_duplicate_detections(
    detections: list[Detection], settings: DetectionSettings
) -> list[Detection]:
    """Keep one detection per object, preferring classified and larger regions."""
    ranked = sorted(
        detections,
        key=lambda detection: (detection.label != UNKNOWN, detection.features.shape.area),
        reverse=True,
    )
    kept: list[Detection] = []
    for detection in ranked:
        if not any(is_duplicate(detection.bbox, other.bbox, settings) for other in kept):
            kept.append(detection)
    return kept


def sort_reading_order(detections: list[Detection]) -> list[Detection]:
    """Sort detections in rows from top to bottom, then left to right."""
    if not detections:
        return []

    def center_y(detection: Detection) -> float:
        return detection.bbox[1] + detection.bbox[3] / 2

    row_tolerance = statistics.median(detection.bbox[3] for detection in detections) / 2
    rows: list[list[Detection]] = []
    for detection in sorted(detections, key=center_y):
        if rows and center_y(detection) - center_y(rows[-1][0]) <= row_tolerance:
            rows[-1].append(detection)
        else:
            rows.append([detection])
    return [detection for row in rows for detection in sorted(row, key=lambda d: d.bbox[0])]


def build_detection(
    contour: np.ndarray,
    preprocessed: PreprocessedImage,
    segmentation: SegmentationResult,
    settings: Settings,
    original_size: tuple[int, int],
) -> Detection:
    """Extract features from one contour and classify it."""
    features = extract_features(contour, preprocessed.hsv, segmentation)
    classification = classify_region(features, settings.classifier)
    bbox = scale_box(
        features.shape.bbox, preprocessed.scale_x, preprocessed.scale_y, *original_size
    )
    return Detection(
        object_id=0,
        label=classification.label,
        confidence=classification.confidence,
        bbox=bbox,
        contour=contour,
        features=features,
        classification=classification,
    )


def detect_objects(image: np.ndarray, settings: Settings = SETTINGS) -> DetectionResult:
    """Run the full pipeline on a BGR image. The input image is not modified."""
    start = time.perf_counter()
    preprocessed = preprocess_image(image, settings.preprocessing)
    segmentation = segment_fruits(preprocessed.hsv, settings.segmentation)
    contours = extract_object_contours(segmentation.fruit_mask, settings.contours)

    original_size = (image.shape[1], image.shape[0])
    candidates = [
        build_detection(contour, preprocessed, segmentation, settings, original_size)
        for contour in contours
    ]
    unique = remove_duplicate_detections(candidates, settings.detection)
    detections = [
        replace(detection, object_id=index)
        for index, detection in enumerate(sort_reading_order(unique), start=1)
    ]
    processed_height, processed_width = preprocessed.hsv.shape[:2]
    return DetectionResult(
        detections=detections,
        original_size=original_size,
        processed_size=(processed_width, processed_height),
        segmentation=segmentation,
        processing_time_ms=(time.perf_counter() - start) * 1000.0,
    )
