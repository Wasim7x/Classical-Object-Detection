import pytest

from config.settings import ClassifierSettings
from src.classifier import classify_region, compute_class_scores, roundness_score
from src.feature_extraction import ColorFeatures, RegionFeatures, ShapeFeatures
from src.labels import APPLE, ORANGE, UNKNOWN

SETTINGS = ClassifierSettings()


def make_features(
    apple: float = 0.0,
    orange: float = 0.0,
    circularity: float = 0.86,
    aspect_ratio: float = 1.0,
    solidity: float = 0.98,
) -> RegionFeatures:
    families = {"red": apple, "orange": orange}
    dominant = max(families, key=families.get) if max(families.values()) > 0 else None
    return RegionFeatures(
        shape=ShapeFeatures(
            bbox=(0, 0, 100, 100),
            area=7800.0,
            perimeter=330.0,
            aspect_ratio=aspect_ratio,
            circularity=circularity,
            solidity=solidity,
            extent=0.78,
        ),
        color=ColorFeatures(
            mean_hue=0.0,
            mean_saturation=200.0,
            mean_value=180.0,
            family_fractions=families,
            class_fractions={APPLE: apple, ORANGE: orange},
            dominant_color=dominant,
        ),
    )


def test_red_round_region_is_apple():
    result = classify_region(make_features(apple=0.95), SETTINGS)
    assert result.label == APPLE
    assert 0.6 <= result.confidence <= 1.0
    assert "red" in result.reason


def test_orange_region_is_orange():
    result = classify_region(make_features(orange=0.95, circularity=0.9), SETTINGS)
    assert result.label == ORANGE


def test_too_little_fruit_colour_is_unknown():
    result = classify_region(make_features(apple=0.2), SETTINGS)
    assert result.label == UNKNOWN
    assert result.confidence is None
    assert "fruit colour" in result.reason


@pytest.mark.parametrize(
    ("shape_overrides", "reason"),
    [
        ({"circularity": 0.3}, "round"),
        ({"aspect_ratio": 2.5}, "aspect ratio"),
        ({"solidity": 0.6}, "solidity"),
    ],
)
def test_non_fruit_shapes_are_unknown(shape_overrides, reason):
    result = classify_region(make_features(apple=0.95, **shape_overrides), SETTINGS)
    assert result.label == UNKNOWN
    assert reason in result.reason


def test_mixed_colour_evidence_is_unknown():
    result = classify_region(make_features(apple=0.45, orange=0.45, circularity=0.85), SETTINGS)
    assert result.label == UNKNOWN
    assert "ambiguous" in result.reason


def test_scores_are_between_zero_and_one():
    for apple, orange in [(1.0, 0.0), (0.0, 1.0), (0.5, 0.5)]:
        features = make_features(apple=apple, orange=orange)
        scores = compute_class_scores(features.color, features.shape, SETTINGS)
        assert all(0.0 <= value <= 1.0 for value in scores.values())
        assert sum(scores.values()) == pytest.approx(1.0)


def test_roundness_score_is_clamped():
    assert roundness_score(0.5, SETTINGS) == 0.0
    assert roundness_score(0.99, SETTINGS) == 1.0
    assert 0.0 < roundness_score(0.85, SETTINGS) < 1.0
