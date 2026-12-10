"""Generate the synthetic sample image and its exact ground-truth boxes.

The scene is procedurally rendered, not photographed: five apples and five
oranges with shading, specular highlights, stems, peel texture, cast shadows,
a leaf and touching fruits. Because the renderer knows where every fruit is,
the ground-truth boxes are exact (visible fruit body; stems and leaves are not
included).

Usage (from the project root):
    python tools/generate_sample_image.py
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

INPUT_DIR = Path(__file__).resolve().parent.parent / "input"
IMAGE_NAME = "sample_image.jpg"
GROUND_TRUTH_NAME = "sample_ground_truth.json"
WIDTH, HEIGHT = 1200, 800
SEED = 7
LIGHT = np.array([-0.45, -0.55, 0.70]) / np.linalg.norm([-0.45, -0.55, 0.70])

# Albedo colours (BGR, 0-1) per fruit variant: (main colour, secondary colour).
VARIANT_COLORS = {
    "red": ((0.10, 0.08, 0.74), (0.12, 0.05, 0.46)),
    "dark_red": ((0.14, 0.06, 0.55), (0.10, 0.04, 0.36)),
    "blush": ((0.12, 0.10, 0.76), (0.22, 0.68, 0.82)),
    "green": ((0.20, 0.72, 0.45), (0.22, 0.78, 0.62)),
    "orange": ((0.10, 0.56, 0.98), (0.06, 0.49, 0.95)),
    "deep_orange": ((0.06, 0.47, 0.96), (0.05, 0.41, 0.91)),
}


@dataclass(frozen=True)
class Fruit:
    kind: str  # "apple" or "orange"
    variant: str
    center: tuple[float, float]
    radius: float
    has_leaf: bool = False


# Drawing order is back to front. Some fruits touch to exercise the splitting step.
SCENE = (
    Fruit("apple", "red", (165, 235), 86, has_leaf=True),
    Fruit("orange", "orange", (370, 245), 92),
    Fruit("apple", "green", (580, 225), 80),
    Fruit("orange", "orange", (790, 240), 90),
    Fruit("apple", "dark_red", (960, 248), 84),
    Fruit("orange", "deep_orange", (190, 545), 88),
    Fruit("apple", "blush", (360, 540), 85),
    Fruit("orange", "orange", (600, 550), 86),
    Fruit("orange", "deep_orange", (765, 535), 84),
    Fruit("apple", "red", (1000, 550), 88),
)


def smooth_noise(shape: tuple[int, int], sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Gaussian-blurred noise normalised to zero mean and unit deviation."""
    noise = cv2.GaussianBlur(rng.normal(0.0, 1.0, shape).astype(np.float32), (0, 0), sigma)
    return (noise - noise.mean()) / (noise.std() + 1e-6)


def render_background(rng: np.random.Generator) -> np.ndarray:
    """Light, low-saturation tablecloth with a soft gradient and weave texture."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    base = np.array([0.80, 0.84, 0.87], dtype=np.float32)
    gradient = 1.02 - 0.10 * (ys / HEIGHT)
    vignette = 1.0 - 0.10 * (((xs - WIDTH / 2) / WIDTH) ** 2 + ((ys - HEIGHT / 2) / HEIGHT) ** 2)
    weave = 0.012 * np.sin(xs * 0.9) * np.sin(ys * 0.9)
    texture = 0.015 * smooth_noise((HEIGHT, WIDTH), 3.0, rng)
    brightness = (gradient * vignette + weave + texture)[..., None]
    return np.clip(base * brightness, 0.0, 1.0)


def apply_shadows(canvas: np.ndarray) -> None:
    """Darken the table below and right of each fruit (light comes from top-left)."""
    shadow = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    for fruit in SCENE:
        cx, cy = fruit.center
        center = (round(cx + 0.22 * fruit.radius), round(cy + 0.40 * fruit.radius))
        axes = (round(1.02 * fruit.radius), round(0.80 * fruit.radius))
        cv2.ellipse(shadow, center, axes, 0, 0, 360, 1.0, cv2.FILLED)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 18)
    canvas *= (1.0 - 0.45 * shadow)[..., None]


def outline_radius(fruit: Fruit, theta: np.ndarray, phase: float) -> np.ndarray:
    """Radius of the fruit outline at polar angle ``theta`` (image y axis points down)."""
    r = fruit.radius
    if fruit.kind == "orange":
        return r * (
            1.0 + 0.025 * np.cos(2.0 * (theta - phase)) + 0.008 * np.sin(3.0 * theta + phase)
        )
    phi = np.angle(np.exp(1j * (theta + math.pi / 2)))  # 0 at the top, +-pi at the bottom.
    shape = 1.0 - 0.04 * np.cos(2.0 * phi) + 0.05 * np.cos(phi)
    stem_dip = 0.10 * np.exp(-((phi / 0.28) ** 2))
    base_dip = 0.03 * np.exp(-(((np.abs(phi) - math.pi) / 0.30) ** 2))
    return r * (shape - stem_dip - base_dip)


def fruit_albedo(
    fruit: Fruit, nx: np.ndarray, ny: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Surface colour (before lighting) for every pixel of the fruit's window."""
    main, secondary = (np.array(color, dtype=np.float32) for color in VARIANT_COLORS[fruit.variant])
    if fruit.kind == "orange":
        mix = np.clip(0.5 + 0.25 * smooth_noise(nx.shape, 6.0, rng), 0.0, 1.0)
    else:
        longitude = np.arcsin(np.clip(nx / np.sqrt(np.maximum(1.0 - ny**2, 1e-6)), -1.0, 1.0))
        phase = rng.uniform(0, 2 * math.pi)
        streaks = (
            0.5 + 0.3 * np.sin(longitude * 9.0 + phase) + 0.2 * np.sin(longitude * 23.0 + 2 * phase)
        )
        mix = np.clip(streaks + 0.15 * smooth_noise(nx.shape, 4.0, rng), 0.0, 1.0) * 0.6
        if fruit.variant in ("blush", "green"):
            lower_half = np.clip((ny + 0.15) * 1.4, 0.0, 1.0) ** 1.5
            patches = np.clip(0.65 + 0.25 * smooth_noise(nx.shape, 12.0, rng), 0.0, 1.0)
            mix = np.maximum(mix * 0.5, lower_half * patches)
    return main * (1.0 - mix[..., None]) + secondary * mix[..., None]


def render_fruit(
    canvas: np.ndarray, owner: np.ndarray, index: int, fruit: Fruit, rng: np.random.Generator
) -> None:
    """Render one shaded fruit body and record which pixels it covers."""
    cx, cy = fruit.center
    half = int(fruit.radius * 1.25)
    x0, y0 = max(0, int(cx) - half), max(0, int(cy) - half)
    x1, y1 = min(WIDTH, int(cx) + half), min(HEIGHT, int(cy) + half)
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = xs + 0.5 - cx, ys + 0.5 - cy
    rho = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)
    radius = outline_radius(fruit, theta, rng.uniform(0, math.pi))
    alpha = np.clip(radius - rho + 0.5, 0.0, 1.0)

    t = np.clip(rho / radius, 0.0, 0.999)
    direction_x, direction_y = dx / np.maximum(rho, 1e-6), dy / np.maximum(rho, 1e-6)
    nx, ny, nz = direction_x * t, direction_y * t, np.sqrt(1.0 - t**2)
    lambert = np.clip(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0.0, 1.0)
    shade = (0.55 + 0.45 * lambert) * (0.88 + 0.12 * nz)

    albedo = fruit_albedo(fruit, nx, ny, rng)
    if fruit.kind == "orange":
        dimples = smooth_noise(nx.shape, 1.2, rng)
        albedo = albedo * (1.0 + 0.045 * dimples)[..., None]
        shininess, strength = 10.0, 0.22 * (1.0 + 0.6 * dimples)
    else:
        cavity = np.exp(-((dx**2 + (dy + 0.82 * fruit.radius) ** 2) / (0.14 * fruit.radius) ** 2))
        shade = shade * (1.0 - 0.35 * cavity)
        shininess, strength = 30.0, 0.55
    n_dot_l = nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2]
    reflect_z = 2.0 * n_dot_l * nz - LIGHT[2]
    specular = strength * np.clip(reflect_z, 0.0, 1.0) ** shininess

    color = np.clip(albedo * shade[..., None] + specular[..., None], 0.0, 1.0)
    window = canvas[y0:y1, x0:x1]
    window[:] = window * (1.0 - alpha[..., None]) + color * alpha[..., None]
    owner[y0:y1, x0:x1][alpha > 0.5] = index


def draw_details(canvas: np.ndarray, fruit: Fruit) -> None:
    """Draw apple stems and leaves, and the calyx spot on oranges."""
    cx, cy = fruit.center
    r = fruit.radius
    if fruit.kind == "orange":
        calyx = (round(cx + 0.12 * r), round(cy - 0.20 * r))
        cv2.circle(
            canvas, calyx, max(2, round(0.06 * r)), (0.10, 0.28, 0.33), cv2.FILLED, cv2.LINE_AA
        )
        return
    stem_base = (round(cx), round(cy - 0.80 * r))
    stem_tip = (round(cx + 0.10 * r), round(cy - 1.12 * r))
    cv2.line(canvas, stem_base, stem_tip, (0.06, 0.14, 0.24), max(3, round(0.07 * r)), cv2.LINE_AA)
    if fruit.has_leaf:
        leaf_center = (round(cx + 0.38 * r), round(cy - 1.12 * r))
        axes = (round(0.32 * r), round(0.13 * r))
        cv2.ellipse(
            canvas, leaf_center, axes, -18, 0, 360, (0.15, 0.55, 0.25), cv2.FILLED, cv2.LINE_AA
        )
        cv2.ellipse(
            canvas, leaf_center, (axes[0], 1), -18, 0, 360, (0.12, 0.42, 0.20), 1, cv2.LINE_AA
        )


def bounding_box(owner: np.ndarray, index: int) -> list[int]:
    """Exact visible bounding box ``[x, y, width, height]`` of one fruit."""
    ys, xs = np.nonzero(owner == index)
    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max() - xs.min() + 1),
        int(ys.max() - ys.min() + 1),
    ]


def render_scene() -> tuple[np.ndarray, list[dict]]:
    """Render the full scene and return the 8-bit image and ground-truth objects."""
    rng = np.random.default_rng(SEED)
    canvas = render_background(rng)
    apply_shadows(canvas)
    owner = np.full((HEIGHT, WIDTH), -1, dtype=np.int32)
    for index, fruit in enumerate(SCENE):
        render_fruit(canvas, owner, index, fruit, rng)
    for fruit in SCENE:
        draw_details(canvas, fruit)
    canvas = cv2.GaussianBlur(canvas, (0, 0), 0.7)
    canvas += rng.normal(0.0, 0.012, canvas.shape).astype(np.float32)
    image = (np.clip(canvas, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    objects = [
        {"label": fruit.kind, "variant": fruit.variant, "bbox": bounding_box(owner, index)}
        for index, fruit in enumerate(SCENE)
    ]
    return image, objects


def main() -> None:
    image, objects = render_scene()
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    success, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not success:
        raise RuntimeError("Could not encode the sample image.")
    (INPUT_DIR / IMAGE_NAME).write_bytes(buffer.tobytes())
    ground_truth = {
        "image": IMAGE_NAME,
        "source": (
            f"Synthetic scene rendered by tools/generate_sample_image.py (seed {SEED}). "
            "Boxes are the exact visible extent of each fruit body; stems and leaves are excluded."
        ),
        "objects": objects,
    }
    (INPUT_DIR / GROUND_TRUTH_NAME).write_text(
        json.dumps(ground_truth, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {INPUT_DIR / IMAGE_NAME} and {INPUT_DIR / GROUND_TRUTH_NAME}")


if __name__ == "__main__":
    main()
