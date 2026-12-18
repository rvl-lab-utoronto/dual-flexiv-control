"""Register visible loose wood on the calibrated table for a simulation reset."""

import cv2
import numpy as np

from ..camera_geometry import cameras_from


def _separate(center, axes, half, placed, max_shift=.002):
    """Snap a slightly overlapping fit to contact, or reject the ambiguous fit."""
    for other, frame in placed:
        # Minimum translation along one of the four rectangle normals.
        normals = np.vstack((axes, frame))
        distances = normals @ (center - other)
        radii = (abs(normals @ axes.T) + abs(normals @ frame.T)) @ half
        overlap = radii - abs(distances)
        index = overlap.argmin()
        if overlap[index] <= 0:
            continue
        if overlap[index] > max_shift:
            return None
        shifted = center + np.copysign(overlap[index] + .0001, distances[index]) * normals[index]
        # A correction against one neighbor must not introduce a new overlap.
        return _separate(shifted, axes, half, placed, max_shift=0)
    return center


def detect_blocks(parameters, rgb, depth=None):
    """Estimate visible flat blocks as [u, v, center height, long-axis yaw] in m/rad.

    Uses the rectified static left image. Positive height starts at the tabletop.
    Optional aligned optical depth in metres must support a single-block top face.
    The light-wood mask assumes a dark table. Expect gaps at stacks, clipped faces,
    shadows and occlusions. Provide measured poses explicitly for those cases.
    """
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError("expected uint8 RGB with shape (H,W,3)")
    if depth is not None:
        depth = np.asarray(depth)
        if depth.shape != rgb.shape[:2]:
            raise ValueError("expected aligned depth with shape (H,W)")
    length, width, height = parameters.get("block_size_m", (.15, .05, .03))
    half = np.array([length, width]) / 2
    table = parameters["table"]
    extents = np.asarray(table["size"]) / 2
    plane = np.array(table["pose"], dtype=float)
    plane[:3, 3] += plane[:3, 2] * (extents[2] + height)
    camera = cameras_from(parameters)["static"]
    pose = np.linalg.solve(camera.pose(), plane)
    # A pixel on the expected top face maps to [u, v, 1] / optical_depth.
    inverse = np.linalg.inv(camera.intrinsics(rgb) @ pose[:3, [0, 1, 3]])

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.1), 30, 60)
    mask = (gray > 140) & (cv2.dilate(edges, np.ones((3, 3), np.uint8)) == 0)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x + w == gray.shape[1] or y + h == gray.shape[0]:
            continue
        face = cv2.perspectiveTransform(contour.astype(np.float32), inverse)
        center, (a, b), angle = cv2.minAreaRect(face)
        # Mask erosion trims several millimetres around the top face.
        if not (.91 * length <= max(a, b) <= 1.04 * length and .8 * width <= min(a, b) <= 1.08 * width):
            continue
        fill = cv2.contourArea(face) / (a * b)
        if fill < .85:
            continue
        if depth is not None:
            inside = np.zeros((h, w), np.uint8)
            cv2.drawContours(inside, [contour], 0, 1, -1, offset=(-x, -y))
            rows, cols = np.nonzero(inside)
            rows, cols = rows + y, cols + x
            scale = inverse[2] @ np.stack([cols, rows, np.ones_like(cols)])
            if np.any(scale <= 0) or np.mean(abs(depth[rows, cols] - 1 / scale) < .012) < .5:
                continue
        yaw = np.deg2rad((angle + (90 if b > a else 0) + 90) % 180 - 90)
        candidates.append((fill, center, yaw))

    placed, blocks = [], []
    for _, center, yaw in sorted(candidates, reverse=True):
        c, s = np.cos(yaw), np.sin(yaw)
        axes = np.array([[c, s], [-s, c]])
        center = _separate(np.array(center), axes, half, placed)
        if center is not None and np.all(abs(center) + half @ abs(axes) <= extents[:2]):
            placed.append((center, axes))
            blocks.append([*center, height / 2, yaw])
    return np.asarray(blocks, float).reshape(-1, 4)
