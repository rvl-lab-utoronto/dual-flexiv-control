"""Pure estimation utilities for gravity-based Flexiv base-pose calibration.

The hardware-facing script lives in ``scripts/flexiv_base_pose_calibrate.py``.
Keeping the numerical core here makes the frame convention and robust fit
testable without a robot or an RDK installation.

Only base *tilt* is observable from gravity.  The fitted vector is gravity
expressed in the robot base frame.  A gravity-aligned world-to-base rotation is
then constructed using a caller-supplied yaw; translation is also supplied by
the caller because neither can be inferred from joint torque or TCP wrench.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

STANDARD_GRAVITY_M_S2 = 9.80665


@dataclass(frozen=True)
class GravityFit:
    """Result of ``y_i = G_i gravity + channel_bias`` robust regression."""

    gravity: np.ndarray
    channel_bias: np.ndarray
    residuals: np.ndarray
    rms: float
    max_abs: float
    condition_number: float
    rank: int
    iterations: int


@dataclass(frozen=True)
class ObservableBasePose:
    """Gravity-observable base pose in a level world frame.

    ``rotation_world_from_base`` maps base-frame vectors into the level world
    frame.  Quaternion ordering is stated explicitly in both returned forms.
    """

    translation_world_m: np.ndarray
    rotation_world_from_base: np.ndarray
    quaternion_wxyz: np.ndarray
    quaternion_xyzw: np.ndarray
    roll_rad: float
    pitch_rad: float
    yaw_rad: float


def _validated_maps_and_observations(
    maps: np.ndarray, observations: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    maps = np.asarray(maps, dtype=np.float64)
    observations = np.asarray(observations, dtype=np.float64)
    if maps.ndim != 3 or maps.shape[2] != 3:
        raise ValueError("maps must have shape (poses, channels, 3)")
    if observations.shape != maps.shape[:2]:
        raise ValueError("observations must have shape (poses, channels)")
    if maps.shape[0] < 2:
        raise ValueError("at least two poses are required")
    if not np.all(np.isfinite(maps)) or not np.all(np.isfinite(observations)):
        raise ValueError("maps and observations must be finite")
    return maps, observations


def fit_gravity_vector(
    maps: np.ndarray,
    observations: np.ndarray,
    *,
    channel_scales: np.ndarray | None = None,
    huber_delta: float = 1.5,
    max_iterations: int = 30,
) -> GravityFit:
    """Fit a 3-D gravity vector plus one constant bias per output channel.

    ``maps[p]`` maps a gravity vector in ``m/s^2`` to the expected measurement
    at pose ``p``.  For joint torque these maps are obtained from three Flexiv
    ``Model`` objects constructed with unit X/Y/Z gravity.  For TCP wrench they
    are the corresponding joint maps projected through ``J.T``.

    A constant per-channel intercept absorbs torque-sensor/FT zero offsets.  An
    iteratively reweighted Huber fit limits the influence of an accidentally
    touched pose without silently discarding it.
    """
    maps, observations = _validated_maps_and_observations(maps, observations)
    n_poses, n_channels, _ = maps.shape
    if channel_scales is None:
        scales = np.ones(n_channels, dtype=np.float64)
    else:
        scales = np.asarray(channel_scales, dtype=np.float64).reshape(-1)
        if scales.shape != (n_channels,):
            raise ValueError(f"channel_scales must contain {n_channels} values")
        if not np.all(np.isfinite(scales)) or np.any(scales <= 0.0):
            raise ValueError("channel_scales must be finite and positive")
    if not math.isfinite(huber_delta) or huber_delta <= 0.0:
        raise ValueError("huber_delta must be finite and positive")

    # Coefficients remain in physical units.  Dividing each complete equation
    # by its channel scale balances force [N] and moment [Nm] in wrench fits.
    rows = n_poses * n_channels
    design = np.zeros((rows, 3 + n_channels), dtype=np.float64)
    target = np.zeros(rows, dtype=np.float64)
    for pose_idx in range(n_poses):
        for channel_idx in range(n_channels):
            row = pose_idx * n_channels + channel_idx
            scale = scales[channel_idx]
            design[row, :3] = maps[pose_idx, channel_idx] / scale
            design[row, 3 + channel_idx] = 1.0 / scale
            target[row] = observations[pose_idx, channel_idx] / scale

    solution, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank < design.shape[1]:
        raise ValueError(
            "gravity fit is rank deficient; collect more varied calibration poses"
        )

    iterations = 0
    for iterations in range(1, max_iterations + 1):
        residual = target - design @ solution
        centered = residual - np.median(residual)
        robust_sigma = 1.4826 * float(np.median(np.abs(centered)))
        if robust_sigma < 1e-12:
            robust_sigma = max(float(np.sqrt(np.mean(residual**2))), 1e-12)
        cutoff = huber_delta * robust_sigma
        abs_residual = np.abs(residual)
        weights = np.ones_like(abs_residual)
        outlier = abs_residual > cutoff
        weights[outlier] = cutoff / abs_residual[outlier]
        root_weight = np.sqrt(weights)
        next_solution, _, rank, _ = np.linalg.lstsq(
            design * root_weight[:, None], target * root_weight, rcond=None
        )
        if rank < design.shape[1]:
            raise ValueError("weighted gravity fit became rank deficient")
        if np.linalg.norm(next_solution - solution) <= 1e-10 * (
            1.0 + np.linalg.norm(solution)
        ):
            solution = next_solution
            break
        solution = next_solution

    residuals = observations - (
        np.einsum("pci,i->pc", maps, solution[:3]) + solution[3:][None, :]
    )

    # Condition only the gravity-observable portion, after eliminating constant
    # channel biases by centering each channel over poses.
    centered_maps = maps - np.mean(maps, axis=0, keepdims=True)
    centered_maps = centered_maps / scales[None, :, None]
    singular_values = np.linalg.svd(centered_maps.reshape(-1, 3), compute_uv=False)
    condition = (
        float(singular_values[0] / singular_values[-1])
        if singular_values[-1] > 1e-12
        else math.inf
    )
    return GravityFit(
        gravity=solution[:3].copy(),
        channel_bias=solution[3:].copy(),
        residuals=residuals,
        rms=float(np.sqrt(np.mean(residuals**2))),
        max_abs=float(np.max(np.abs(residuals))),
        condition_number=condition,
        rank=int(rank),
        iterations=iterations,
    )


def angle_between_vectors_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Return the unsigned angle between two non-zero vectors in degrees."""
    a = np.asarray(a, dtype=np.float64).reshape(3)
    b = np.asarray(b, dtype=np.float64).reshape(3)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        raise ValueError("cannot compare a zero-length vector")
    cosine = float(np.dot(a, b) / (na * nb))
    return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))


def gravity_to_base_pose(
    gravity_in_base: np.ndarray,
    *,
    yaw_rad: float = 0.0,
    translation_world_m: np.ndarray | None = None,
) -> ObservableBasePose:
    """Construct a level-world base pose from gravity expressed in base axes.

    The returned ZYX Euler rotation satisfies
    ``R_world_from_base @ gravity_in_base == [0, 0, -|g|]``.  Yaw and
    translation are caller-provided because gravity cannot observe them.
    """
    gravity = np.asarray(gravity_in_base, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(gravity))
    if not np.all(np.isfinite(gravity)) or norm < 1e-9:
        raise ValueError("gravity vector must be finite and non-zero")
    if not math.isfinite(yaw_rad):
        raise ValueError("yaw must be finite")
    translation = (
        np.zeros(3, dtype=np.float64)
        if translation_world_m is None
        else np.asarray(translation_world_m, dtype=np.float64).reshape(3)
    )
    if not np.all(np.isfinite(translation)):
        raise ValueError("translation must be finite")

    gx, gy, gz = gravity / norm
    # For R = Rz(yaw) Ry(pitch) Rx(roll), yaw drops out of R.T @ world_down.
    pitch = math.atan2(float(gx), math.hypot(float(gy), float(gz)))
    roll = math.atan2(float(-gy), float(-gz))

    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    rotation = np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )

    half_r, half_p, half_y = roll / 2.0, pitch / 2.0, yaw_rad / 2.0
    cr2, sr2 = math.cos(half_r), math.sin(half_r)
    cp2, sp2 = math.cos(half_p), math.sin(half_p)
    cy2, sy2 = math.cos(half_y), math.sin(half_y)
    quaternion_wxyz = np.array(
        [
            cr2 * cp2 * cy2 + sr2 * sp2 * sy2,
            sr2 * cp2 * cy2 - cr2 * sp2 * sy2,
            cr2 * sp2 * cy2 + sr2 * cp2 * sy2,
            cr2 * cp2 * sy2 - sr2 * sp2 * cy2,
        ],
        dtype=np.float64,
    )
    quaternion_xyzw = quaternion_wxyz[[1, 2, 3, 0]]
    return ObservableBasePose(
        translation_world_m=translation.copy(),
        rotation_world_from_base=rotation,
        quaternion_wxyz=quaternion_wxyz,
        quaternion_xyzw=quaternion_xyzw,
        roll_rad=roll,
        pitch_rad=pitch,
        yaw_rad=float(yaw_rad),
    )


DEFAULT_RELATIVE_OFFSETS_DEG = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 18, -12, 0, 0, 0, 0],
        [0, -18, 12, 0, 0, 0, 0],
        [14, 0, 18, -14, 0, 0, 0],
        [-14, 0, -18, 14, 0, 0, 0],
        [0, 12, 0, 18, -16, 0, 0],
        [0, -12, 0, -18, 16, 0, 0],
        [10, 8, -10, 0, 14, 18, -18],
        [-10, -8, 10, 0, -14, -18, 18],
    ],
    dtype=np.float64,
)


def generate_relative_calibration_poses(
    start_q_rad: np.ndarray,
    q_min_rad: np.ndarray,
    q_max_rad: np.ndarray,
    *,
    margin_rad: float = math.radians(2.0),
    offsets_deg: np.ndarray = DEFAULT_RELATIVE_OFFSETS_DEG,
    minimum_scale: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate conservative calibration postures around the measured start pose.

    Each relative offset is uniformly reduced when needed to remain inside live
    RDK joint limits (minus ``margin_rad``).  The per-pose scale factors are
    returned so the hardware script can make any reduction visible to the user.
    """
    start = np.asarray(start_q_rad, dtype=np.float64).reshape(-1)
    lower = np.asarray(q_min_rad, dtype=np.float64).reshape(-1)
    upper = np.asarray(q_max_rad, dtype=np.float64).reshape(-1)
    offsets = np.radians(np.asarray(offsets_deg, dtype=np.float64))
    if start.shape != lower.shape or start.shape != upper.shape:
        raise ValueError("start pose and joint limits must have identical shapes")
    if offsets.ndim != 2 or offsets.shape[1] != start.size:
        raise ValueError("offsets must have one column per joint")
    if not all(np.all(np.isfinite(value)) for value in (start, lower, upper, offsets)):
        raise ValueError("poses, limits, and offsets must be finite")
    if not math.isfinite(margin_rad) or margin_rad < 0.0:
        raise ValueError("joint-limit margin must be finite and non-negative")
    safe_lower, safe_upper = lower + margin_rad, upper - margin_rad
    if np.any(safe_lower >= safe_upper):
        raise ValueError("joint-limit margin leaves no valid range")
    if np.any(start < safe_lower) or np.any(start > safe_upper):
        raise ValueError(
            "starting pose is inside the requested joint-limit margin; move the arm "
            "away from its limits before calibration"
        )

    poses: list[np.ndarray] = []
    scales: list[float] = []
    for offset in offsets:
        scale = 1.0
        positive = offset > 0.0
        negative = offset < 0.0
        if np.any(positive):
            scale = min(
                scale,
                float(np.min((safe_upper[positive] - start[positive]) / offset[positive])),
            )
        if np.any(negative):
            scale = min(
                scale,
                float(np.min((safe_lower[negative] - start[negative]) / offset[negative])),
            )
        scale = max(0.0, min(1.0, scale))
        if np.any(offset != 0.0) and scale < minimum_scale:
            continue
        poses.append(start + scale * offset)
        scales.append(scale)
    if len(poses) < 6:
        raise ValueError(
            "joint limits leave fewer than six usable postures; provide a safe pose file"
        )
    return np.vstack(poses), np.asarray(scales, dtype=np.float64)
