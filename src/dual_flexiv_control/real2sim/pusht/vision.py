"""Independent camera labels. No robot motion, policy result or dynamics used."""

import math

import numpy as np
from numba import njit

from .geometry import BACK, project


@njit(cache=True)
def _overlap(points, x, y, angle):
    # Smooth the edge over roughly one sample pitch. Use distance to the union,
    # so a point near the bar/stem seam cannot be counted twice.
    c, s = math.cos(angle), math.sin(angle)
    score = 0.0
    for u, v, weight in points:
        a = (u - x) * c + (v - y) * s - BACK
        b = abs((v - y) * c - (u - x) * s)
        distance = max(-a, min(max(a - 0.05, b - 0.10), max(a - 0.20, b - 0.025)))
        score += weight * max(0.0, min(1.0, 0.5 - distance / 0.012))
    return score


@njit(cache=True)
def _refine(points, x, y, angle):
    score = _overlap(points, x, y, angle)
    for delta in (0.012, 0.006, 0.003, 0.0015, 0.00075):
        for _ in range(3):
            before = score
            for dx, dy, da in ((delta, 0.0, 0.0), (0.0, delta, 0.0), (0.0, 0.0, delta * 11)):
                for sign in (1, -1):
                    xx, yy, aa = x + sign * dx, y + sign * dy, angle + sign * da
                    candidate = _overlap(points, xx, yy, aa)
                    if candidate > score:
                        x, y, angle, score = xx, yy, aa, candidate
                        break
            if score == before:
                break
    return x, y, angle, score


@njit(cache=True)
def _seed(points, area):
    # The T has a positive real third central complex moment along the stem.
    # Rotation multiplies it by exp(3 i theta), leaving three possible headings.
    x = y = 0.0
    for u, v, w in points:
        x += u * w
        y += v * w
    x, y = x / area, y / area
    moment = 0j
    for u, v, w in points:
        moment += w * complex(u - x, v - y) ** 3
    a = math.atan2(moment.imag, moment.real) / 3
    best = -1.0
    angle = 0.0
    for j in range(3):
        trial = a + j * 2 * math.pi / 3
        score = _overlap(points, x, y, trial)
        if score > best:
            best, angle = score, trial
    return _refine(points, x, y, angle)


@njit(cache=True, nogil=True)
def _track(points, edges):
    result = np.zeros((len(edges) - 1, 4))
    x = y = angle = 0.0
    last = -100
    for i in range(len(result)):
        sample = points[edges[i] : edges[i + 1]]
        area = sample[:, 2].sum()
        if not 0.50 < area < 1.55:
            continue
        score = 0.0
        if i - last <= 6:
            x1, y1, a1, score = _refine(sample, x, y, angle)
        if score < min(0.80, area * 0.85):
            x2, y2, a2, new = _seed(sample, area)
            if new > score:
                x1, y1, a1, score = x2, y2, a2, new
        # Require coverage of the real shape AND purity of the observed mask.
        confidence = min(score, score / area)
        if confidence >= 0.58:
            x, y, angle = x1, y1, a1
            last = i
            result[i, 0], result[i, 1], result[i, 2] = x, y, angle
            result[i, 3] = confidence
    return result


def track(pixels, lengths, transform, pitch=6):
    """Ragged samples on a regular grid. Weight by the homography's local area element."""
    edges = np.cumsum(np.r_[0, lengths], dtype=np.int64)
    if np.any(lengths < 0) or edges[-1] != len(pixels):
        raise ValueError("inconsistent T cloud lengths")
    transform = np.array(transform)
    depth = pixels @ transform[2, :2] + transform[2, 2]
    weight = abs(np.linalg.det(transform) / depth**3) * pitch**2 / (0.05**2 * 7)
    points = np.column_stack((project(transform, pixels), weight))
    result = _track(points, edges)
    # Large single-frame blobs can resemble a T under colored lighting.
    # Require a plausible table location. No dependence on robot motion.
    x, y = result[:, 0], result[:, 1]
    result[(x < 0.10) | (x > 0.90) | (abs(y) > 0.53), 3] = 0.0
    return result
