"""Configurable parameters for the classical apple/orange detector.

Edit the default values below to calibrate the detector for your own images.
OpenCV HSV value ranges: Hue 0-179, Saturation 0-255, Value 0-255.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "input"
OUTPUT_DIR = PROJECT_ROOT / "output"


@dataclass(frozen=True)
class HSVRange:
    """Inclusive HSV range.

    If the lower hue is greater than the upper hue, the range wraps around the
    end of the hue circle (179 -> 0). This is how red is expressed.
    """

    name: str
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]

    @property
    def wraps_hue(self) -> bool:
        return self.lower[0] > self.upper[0]


@dataclass(frozen=True)
class LoadingSettings:
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png")
    max_file_size_mb: float = 10.0
    min_image_dimension: int = 32  # Smallest accepted width or height in pixels.


@dataclass(frozen=True)
class PreprocessingSettings:
    max_dimension: int = 800  # Longest side after resizing; smaller images are not upscaled.
    blur_kernel_size: int = 5  # Gaussian kernel size (positive, odd). 1 disables blurring.


@dataclass(frozen=True)
class SegmentationSettings:
    # Apples can be red, yellow or green. Red wraps around hue 0.
    apple_ranges: tuple[HSVRange, ...] = (
        HSVRange("red", lower=(165, 90, 40), upper=(8, 255, 255)),
        HSVRange("yellow", lower=(23, 90, 70), upper=(34, 255, 255)),
        HSVRange("green", lower=(35, 60, 40), upper=(85, 255, 255)),
    )
    # Oranges are bright and strongly saturated. The high S and V minimums keep
    # wooden tables, brass, nuts and russet apples (similar hue) out of this mask.
    orange_ranges: tuple[HSVRange, ...] = (
        HSVRange("orange", lower=(9, 160, 120), upper=(22, 255, 255)),
    )
    morph_kernel_size: int = 5  # Elliptical structuring element size.
    open_iterations: int = 1  # Removes small noise.
    close_iterations: int = 2  # Fills small gaps and holes.
    fill_holes: bool = True  # Fills enclosed holes such as specular highlights.


@dataclass(frozen=True)
class ContourSettings:
    # Area limits are fractions of the processed image area.
    min_area_ratio: float = 0.002
    max_area_ratio: float = 0.25
    min_area_pixels: int = 150  # Absolute lower bound for very small images.
    # Touching fruits are separated around distance-transform peaks ("seed circles").
    split_touching: bool = True
    min_peak_ratio: float = 0.4  # Ignore peaks weaker than this share of the blob's strongest peak.
    peak_window_ratio: float = 0.5  # Local-maximum search radius as a share of the strongest peak.
    neck_ratio: float = 0.8  # Split only where the blob narrows below this share of the radius.
    max_radius_factor: float = 1.3  # Trim pixels beyond this multiple of the seed radius.
    smoothing_ratio: float = 0.25  # Per-object opening size as a share of its radius (0 = off).


@dataclass(frozen=True)
class ClassifierSettings:
    # Shape gate: regions outside these limits are reported as Unknown.
    min_circularity: float = 0.55
    min_aspect_ratio: float = 0.6
    max_aspect_ratio: float = 1.67
    min_solidity: float = 0.85
    # Minimum fraction of region pixels inside any apple or orange colour range.
    min_color_coverage: float = 0.4
    # Score weights. Colour is the main cue; shape only nudges the decision.
    color_weight: float = 0.85
    shape_weight: float = 0.15
    # Typical contour circularity. Oranges are usually rounder than apples.
    apple_circularity: float = 0.80
    orange_circularity: float = 0.90
    # Minimum winning score; weaker evidence is reported as Unknown.
    min_confidence: float = 0.6


@dataclass(frozen=True)
class DetectionSettings:
    duplicate_iou_threshold: float = 0.5  # Boxes overlapping more than this are duplicates.
    containment_threshold: float = 0.85  # Share of a smaller box inside a larger one.


@dataclass(frozen=True)
class VisualizationSettings:
    # Colours are BGR.
    apple_color: tuple[int, int, int] = (60, 40, 220)
    orange_color: tuple[int, int, int] = (0, 140, 255)
    unknown_color: tuple[int, int, int] = (150, 150, 150)
    jpeg_quality: int = 90


@dataclass(frozen=True)
class WebSettings:
    host: str = "127.0.0.1"
    port: int = 5000
    debug: bool = False


@dataclass(frozen=True)
class Settings:
    loading: LoadingSettings = field(default_factory=LoadingSettings)
    preprocessing: PreprocessingSettings = field(default_factory=PreprocessingSettings)
    segmentation: SegmentationSettings = field(default_factory=SegmentationSettings)
    contours: ContourSettings = field(default_factory=ContourSettings)
    classifier: ClassifierSettings = field(default_factory=ClassifierSettings)
    detection: DetectionSettings = field(default_factory=DetectionSettings)
    visualization: VisualizationSettings = field(default_factory=VisualizationSettings)
    web: WebSettings = field(default_factory=WebSettings)


SETTINGS = Settings()
