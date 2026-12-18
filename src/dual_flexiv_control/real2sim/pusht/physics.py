"""Quasistatic planar pushing with an ellipsoidal limit surface."""

import math

import numpy as np
from numba import njit

from .geometry import BOXES


@njit(cache=True)
def _contact(x, y):
    """Signed distance to nearest box, and unit normal into it."""
    best, nx, ny = np.inf, 0.0, 0.0
    for lo, hi, half in BOXES:
        dx, dy = max(lo - x, x - hi), abs(y) - half
        ax = 1.0 if x < (lo + hi) / 2 else -1.0
        ay = 1.0 if y < 0 else -1.0
        if dx > 0 and dy > 0:
            d = math.hypot(dx, dy)
            ax, ay = ax * dx / d, ay * dy / d
        elif dx >= dy:
            d, ay = dx, 0.0
        else:
            d, ax = dy, 0.0
        if d < best:
            best, nx, ny = d, ax, ay
    return best, nx, ny


@njit(cache=True)
def _step(x, y, a, u, v, du, dv, radius, mu, rho, offset):
    # At most 1 mm of pusher travel per substep. Only approaching motion
    # generates an impulse. Never eject a T to resolve an initial overlap.
    n = max(1, math.ceil(math.hypot(du, dv) / 0.001))
    du, dv = du / n, dv / n
    for _ in range(n):
        u += du
        v += dv
        c, s = math.cos(a), math.sin(a)
        px, py = c * (u - x) + s * (v - y), c * (v - y) - s * (u - x)
        d, nx, ny = _contact(px, py)
        if d >= radius:
            continue
        ux, uy = c * du + s * dv, c * dv - s * du
        normal = min(radius - d, nx * ux + ny * uy)
        if normal <= 0:
            continue
        tangent = nx * uy - ny * ux
        # Lever arms of unit normal and tangential forces about the
        # center of friction, allowed to shift along the stem.
        rn = (px - offset) * ny - py * nx
        rt = (px - offset) * nx + py * ny + d
        # Contact mobility J diag(1,1,rho^-2) J^T. Solve stick,
        # then clip the force ratio to the Coulomb cone for sliding.
        aa, bb, cc = rho * rho + rn * rn, rn * rt, rho * rho + rt * rt
        ratio = (aa * tangent - bb * normal) / max(1e-12, cc * normal - bb * tangent)
        ratio = min(mu, max(-mu, ratio))
        fn = normal * rho * rho / max(0.1 * rho * rho, aa + bb * ratio)
        omega = fn * (rn + ratio * rt) / (rho * rho)
        dx, dy = fn * (nx - ratio * ny), fn * (ny + ratio * nx) - omega * offset
        x += c * dx - s * dy
        y += s * dx + c * dy
        a += omega
    return x, y, a


@njit(cache=True, nogil=True)
def _rollout(initial, tip, params):
    result = np.empty((len(tip), 3))
    result[0] = initial
    x, y, a = initial
    for i in range(1, len(tip)):
        u, v = tip[i - 1]
        x, y, a = _step(
            x, y, a, u, v, tip[i, 0] - u, tip[i, 1] - v, params[0], params[1], params[2], params[3]
        )
        result[i, 0], result[i, 1], result[i, 2] = x, y, a
    return result


def rollout(initial, tip, parameters):
    """One initial (x,y,yaw), then a prescribed N x 2 tool path. SI units."""
    initial, tip, params = [np.asarray(a, dtype=float) for a in (initial, tip, parameters)]
    if (
        initial.shape != (3,)
        or tip.ndim != 2
        or tip.shape[1] != 2
        or len(tip) < 1
        or params.shape != (4,)
    ):
        raise ValueError("invalid pose, pusher path or contact parameters")
    if not all(np.all(np.isfinite(a)) for a in (initial, tip, params)):
        raise ValueError("non-finite simulation input")
    if params[0] <= 0 or params[1] < 0 or params[2] <= 0:
        raise ValueError("invalid contact parameters")
    return _rollout(initial, tip, params)


def errors(predicted, actual):
    """Translation, shortest yaw difference, and RMS material-point displacement."""
    diff = predicted - actual
    xy = np.linalg.norm(diff[..., :2], axis=-1)
    yaw = np.abs((diff[..., 2] + np.pi) % (2 * np.pi) - np.pi)
    # Mean squared radius from the parallel-axis theorem on the seven squares.
    r2 = 0.05**2 * (1 / 6 + (5 + 14) / 7 - (6 / 7) ** 2)
    return xy, yaw, np.hypot(xy, 2 * np.sqrt(r2) * np.sin(yaw / 2))
