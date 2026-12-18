"""Franka commanded-position integration with the Jeju Push-T tool lock."""

import math

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

HOME = np.array(
    [
        0.3264628814,
        0.2122614265,
        0.1980172920,
        -1.9617634148,
        -0.0140509784,
        2.1889087074,
        1.2978889370,
    ]
)
LIMITS = np.array(
    [
        [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
        [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
    ]
)
LOCK = (
    Rotation.from_quat(
        [-0.0173324635, 0.9998198657, 0.0076769668, 0.0009413476], scalar_first=True
    ).as_matrix()
    @ Rotation.from_euler("z", math.pi / 4).as_matrix()
)
OFFSETS = np.array(
    [
        (0, 0, 0.333),
        (0, 0, 0),
        (0, -0.316, 0),
        (0.0825, 0, 0),
        (-0.0825, 0.384, 0),
        (0, 0, 0),
        (0.088, 0, 0),
    ]
)
ROLL = np.array([0, -1, 1, 1, -1, 1, 1])


@njit(cache=True)
def forward(q):
    p = np.zeros(3)
    r = np.eye(3)
    jac = np.empty((6, 7))
    for j in range(7):
        c, s = math.cos(q[j]), math.sin(q[j])
        k = ROLL[j]
        for i in range(3):
            x, y, z = r[i]
            p[i] += x * OFFSETS[j, 0] + y * OFFSETS[j, 1] + z * OFFSETS[j, 2]
            if k:
                y, z = k * z, -k * y
            r[i, 0], r[i, 1], r[i, 2] = c * x + s * y, c * y - s * x, z
            jac[i, j] = p[i]
            jac[i + 3, j] = z
    # panda_py includes 103 mm beyond the flange, the observation FK uses 103.4.
    p += 0.2100 * r[:, 2]
    for j in range(7):
        x, y, z = p - jac[:3, j]
        a, b, c = jac[3:, j]
        jac[0, j], jac[1, j], jac[2, j] = b * z - c * y, c * x - a * z, a * y - b * x
    return p, r, jac


@njit(cache=True)
def project(raw, posture=True, home=HOME):
    """Newton projection, retaining the predicted tool-end XY and redundant arm motion."""
    q = raw.copy()
    goal = np.zeros(3)
    for i in range(10):
        p, r, j = forward(q)
        if i == 0:
            goal = p + (0.235 if posture else 0.0) * (r[:, 2] - LOCK[:, 2])
            goal[2] = 0.265
        e = np.empty(6)
        e[:3] = goal - p
        dr = LOCK @ r.T
        e[3:] = 0.5 * np.array(
            [dr[2, 1] - dr[1, 2], dr[0, 2] - dr[2, 0], dr[1, 0] - dr[0, 1]]
        )
        if i > 0 and e @ e < 1e-12:
            return q, True
        bias = np.zeros(7)
        if i == 0 and posture:
            bias = (1 - math.exp(-2 / 15)) * (home - q)
        inv = np.linalg.solve(j @ j.T + np.eye(6) * 1e-8, e - j @ bias)
        step = bias + j.T @ inv
        scale = max(1.0, np.max(np.abs(step)) * (30 if posture and i == 0 else 6))
        q = np.maximum(LIMITS[0], np.minimum(LIMITS[1], q + step / scale))
    return raw, False


@njit(cache=True)
def integrate(anchor, actions, posture=True, home=HOME):
    targets = np.empty((len(actions), 7))
    q = anchor.copy()
    for i in range(len(actions)):
        for scale in (1.0, 0.5, 0.25):
            target, ok = project(q + actions[i, :7] * (scale / 15), posture, home)
            if ok:
                q = target
                break
        else:
            targets[i:] = q
            break
        targets[i] = q
    return targets


def wrist_motion(q, frames):
    """Last two tool velocities (m/s), with no lookahead at the start of a trial."""
    from .. import geometry

    xy = geometry.forward(np.asarray(q), 0.25)[:, :2]
    vel = np.diff(xy, axis=0, prepend=xy[:1]) * 15
    return np.float32(
        np.column_stack((vel[frames], vel[np.maximum(np.asarray(frames) - 1, 0)]))
    )
