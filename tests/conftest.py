"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from tests.helpers import GREEN_APPLE, ORANGE, RED_APPLE, draw_scene


@pytest.fixture
def fruit_scene() -> np.ndarray:
    """Two red apples, one green apple and two oranges, none touching."""
    return draw_scene(
        [
            ((90, 120), 55, RED_APPLE),
            ((260, 120), 55, ORANGE),
            ((430, 120), 55, GREEN_APPLE),
            ((170, 330), 60, ORANGE),
            ((400, 330), 58, RED_APPLE),
        ]
    )
