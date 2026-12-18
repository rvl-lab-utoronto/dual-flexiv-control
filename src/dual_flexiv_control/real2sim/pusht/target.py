"""Measure the red table marking from reset images, without rollout outcomes."""

from collections import defaultdict

import cv2
import numpy as np
from scipy import ndimage, optimize

from . import geometry, render


def red_contrast(image):
    b, g, r = cv2.split(image.astype(np.float32))
    # A red line reduces green/blue between two neighboring white patches.
    # Compare both sides to suppress step edges at checkerboard boundaries.
    opponent = (b + g - r) / 255
    ridge = np.zeros_like(r)
    for axis in (0, 1):
        for offset in (3, 5):
            side = np.minimum(np.roll(opponent, offset, axis), np.roll(opponent, -offset, axis))
            ridge = np.maximum(ridge, side - opponent)
    return np.minimum(ridge, 0.9)


def outline_pose(images, table_to_pixel):
    """Fit a rigid T on the table plane, at roughly 1 mm contour spacing."""
    if not images or any(im is None or im.shape != (360, 640, 3) for im in images):
        raise ValueError("Expected 640 by 360 high-right reset views")
    heat = np.mean([red_contrast(im) for im in images], axis=0)
    edges = zip(render.OUTLINE, np.roll(render.OUTLINE, -1, axis=0), strict=True)
    points = np.vstack(
        [np.linspace(a, b, round(np.linalg.norm(a - b) * 1000), endpoint=False) for a, b in edges]
    )

    def coords(p):
        return geometry.project(table_to_pixel, render.world(p, points)).T[::-1] / 2

    def objective(p, surface):
        return -ndimage.map_coordinates(surface, coords(p), order=1).mean().item()

    bounds = [(0.42, 0.56), (-0.08, 0.06), (-0.18, 0.18)]
    blurred = cv2.GaussianBlur(heat, (0, 0), 1.4)
    start = min(
        ([x, y, 0.0] for x in np.arange(0.43, 0.56, 0.005) for y in np.arange(-0.07, 0.055, 0.005)),
        key=lambda p: objective(p, blurred),
    )
    for sigma in (1.5, 0.7):
        surface = cv2.GaussianBlur(heat, (0, 0), sigma)
        result = optimize.minimize(
            objective,
            start,
            args=(surface,),
            method="Nelder-Mead",
            bounds=bounds,
            options={
                "xatol": 1e-5,
                "fatol": 1e-7,
                "initial_simplex": np.vstack(
                    [start, np.array(start) + np.diag([0.004, 0.004, 0.035])]
                ),
            },
        )
        start = result.x
    contrast = -objective(start, surface)
    if contrast < 0.04:
        raise ValueError("No reliable red outline in reset images")
    return start, contrast


def assign(root, entries, calibration):
    # The red mark and the visible top of the object are at different heights.
    table = geometry.calibrate(dict(calibration, top_z_m=0.0))
    h = np.linalg.inv(table["pixel_to_xy"])
    groups = defaultdict(list)
    for e in entries:
        groups[e["id"].split("/")[0], e["condition"]].append(e)
    for group in groups.values():
        # Tablecloth shifts can occur within a set. Pool consecutive reset
        # views to reveal sides hidden by the object or by the operator.
        group.sort(key=lambda e: (e["at"], e["id"]))
        for i in range(0, len(group), 5):
            batch = group[i : i + 5]
            images = []
            for e in batch:
                with np.load(root / "observations" / e["file"]) as z:
                    images.append(cv2.imdecode(z["first"], cv2.IMREAD_COLOR))
            pose, contrast = outline_pose(images, h)
            for e in batch:
                e["goal"] = pose.tolist()
                e["goal_source"] = "reset_outline"
                e["goal_contrast"] = contrast
