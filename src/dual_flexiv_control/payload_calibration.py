"""Pure estimation utilities for tool-payload calibration from the wrist F/T sensor.

The hardware-facing script lives in ``scripts/flexiv_payload_calibrate.py``.

With the arm static and nothing touching the tool, the raw wrist force/torque
reading at posture ``p`` (flange frame, RDK ``ft_sensor_raw``) is

    force_p  = R_p.T @ weight + force_offset
    moment_p = center_of_mass x (R_p.T @ weight) + moment_offset

where ``R_p`` rotates flange-frame vectors into the RDK world frame, ``weight``
is the payload's weight vector in that world frame, and the two offsets are the
sensor's zero error, constant in its own frame.  Tilting the tool through varied
orientations separates the weight (which stays put in the world) from the
offsets (which turn with the sensor).

Nothing here assumes which way is down: the weight vector is fitted freely, so
its direction is a by-product that can be compared with the gravity direction
the controller compensates for.  Inertia is not observable from static postures.

Both fits reuse :func:`fit_gravity_vector`, whose model ``y = G x + offset`` is
exactly this one with ``G = R_p.T`` (force) and ``G = -skew(R_p.T @ weight)``
(moment).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .base_pose_calibration import STANDARD_GRAVITY_M_S2
from .base_pose_calibration import GravityFit
from .base_pose_calibration import fit_gravity_vector
from .base_pose_calibration import generate_relative_calibration_poses


#: Wrist-only posture offsets (joints 5-7) around the starting configuration.
#: Joints 1-4 stay put, so the tool tilts and rolls while the arm body does not
#: sweep through the cell.  Degrees.
DEFAULT_WRIST_OFFSETS_DEG = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 35, 0],
        [0, 0, 0, 0, 0, -35, 0],
        [0, 0, 0, 0, 45, 30, 0],
        [0, 0, 0, 0, -45, 30, 0],
        [0, 0, 0, 0, 45, -30, 0],
        [0, 0, 0, 0, -45, -30, 0],
        [0, 0, 0, 0, 0, 0, 70],
        [0, 0, 0, 0, 0, 0, -70],
        [0, 0, 0, 0, 30, 35, 50],
        [0, 0, 0, 0, -30, -35, -50],
        [0, 0, 0, 0, 0, 35, -60],
        [0, 0, 0, 0, 0, -35, 60],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class PayloadFit:
    """Payload and sensor-offset estimate from static raw F/T readings."""

    mass_kg: float
    weight_world_n: np.ndarray
    gravity_direction_world: np.ndarray
    center_of_mass_flange_m: np.ndarray
    force_offset_n: np.ndarray
    moment_offset_nm: np.ndarray
    force_residuals_n: np.ndarray
    moment_residuals_nm: np.ndarray
    force_rms_n: float
    moment_rms_nm: float
    force_condition: float
    moment_condition: float
    tilt_span_deg: float


@dataclass(frozen=True)
class PayloadUncertainty:
    """Leave-one-posture-out (jackknife) standard errors of a payload fit."""

    mass_kg: float
    center_of_mass_flange_m: np.ndarray
    gravity_direction_deg: float


def quaternion_wxyz_to_rotation(quaternion: np.ndarray) -> np.ndarray:
    """Rotation matrix of a ``[w, x, y, z]`` quaternion (normalised here)."""
    q = np.asarray(quaternion, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if not np.all(np.isfinite(q)) or norm < 1e-9:
        raise ValueError("quaternion must be finite and non-zero")
    w, x, y, z = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def _validated(
    rotations_world_from_flange: np.ndarray, wrenches_flange: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    rotations = np.asarray(rotations_world_from_flange, dtype=np.float64)
    wrenches = np.asarray(wrenches_flange, dtype=np.float64)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
        raise ValueError("rotations must have shape (postures, 3, 3)")
    if wrenches.shape != (rotations.shape[0], 6):
        raise ValueError("wrenches must have shape (postures, 6)")
    if rotations.shape[0] < 4:
        raise ValueError("at least four postures are required")
    if not np.all(np.isfinite(rotations)) or not np.all(np.isfinite(wrenches)):
        raise ValueError("rotations and wrenches must be finite")
    if not np.allclose(
        np.einsum("pij,pkj->pik", rotations, rotations), np.eye(3), atol=1e-6
    ):
        raise ValueError("rotations must be orthonormal")
    return rotations, wrenches


def tilt_span_deg(directions: np.ndarray) -> float:
    """Largest angle between any two of the given direction vectors, degrees."""
    unit = np.asarray(directions, dtype=np.float64)
    unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
    cosines = np.clip(unit @ unit.T, -1.0, 1.0)
    return math.degrees(math.acos(float(np.min(cosines))))


def fit_weight_vector(
    rotations_world_from_flange: np.ndarray, forces_flange: np.ndarray
) -> GravityFit:
    """Fit ``force_p = R_p.T @ weight + offset``; ``.gravity`` is the weight [N].

    Also used on ``raw - external`` force to recover the weight the controller
    is currently compensating for.
    """
    rotations = np.asarray(rotations_world_from_flange, dtype=np.float64)
    return fit_gravity_vector(
        np.transpose(rotations, (0, 2, 1)), np.asarray(forces_flange, dtype=np.float64)
    )


def fit_payload(
    rotations_world_from_flange: np.ndarray,
    wrenches_flange: np.ndarray,
    *,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
) -> PayloadFit:
    """Estimate payload mass, centre of mass and the sensor's zero offsets.

    ``rotations_world_from_flange[p]`` and ``wrenches_flange[p]`` (``[fx, fy,
    fz, mx, my, mz]``, flange frame) are one static, contact-free posture each.
    Raises ``ValueError`` when the postures cannot separate weight from offset.
    """
    rotations, wrenches = _validated(rotations_world_from_flange, wrenches_flange)
    if not math.isfinite(gravity_m_s2) or gravity_m_s2 <= 0.0:
        raise ValueError("gravity magnitude must be finite and positive")

    force_fit = fit_weight_vector(rotations, wrenches[:, :3])
    weight = force_fit.gravity
    weight_norm = float(np.linalg.norm(weight))
    if weight_norm < 1e-6:
        raise ValueError("fitted payload weight is zero; is anything mounted?")

    # Gravity force on the payload at each posture, in the flange frame.
    weight_flange = np.einsum("pji,j->pi", rotations, weight)
    # c x w == -skew(w) @ c, so the moment model is linear in the centre of mass.
    moment_maps = np.stack([-_skew(w) for w in weight_flange])
    moment_fit = fit_gravity_vector(moment_maps, wrenches[:, 3:])

    return PayloadFit(
        mass_kg=weight_norm / gravity_m_s2,
        weight_world_n=weight.copy(),
        gravity_direction_world=weight / weight_norm,
        center_of_mass_flange_m=moment_fit.gravity.copy(),
        force_offset_n=force_fit.channel_bias.copy(),
        moment_offset_nm=moment_fit.channel_bias.copy(),
        force_residuals_n=force_fit.residuals,
        moment_residuals_nm=moment_fit.residuals,
        force_rms_n=force_fit.rms,
        moment_rms_nm=moment_fit.rms,
        force_condition=force_fit.condition_number,
        moment_condition=moment_fit.condition_number,
        tilt_span_deg=tilt_span_deg(weight_flange),
    )


def payload_uncertainty(
    rotations_world_from_flange: np.ndarray,
    wrenches_flange: np.ndarray,
    *,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
) -> PayloadUncertainty:
    """Jackknife standard errors: refit with each posture left out in turn.

    This captures posture-to-posture disagreement (cable drag, a brushed tool,
    sensor hysteresis), which the within-posture noise does not show.
    """
    rotations, wrenches = _validated(rotations_world_from_flange, wrenches_flange)
    n = rotations.shape[0]
    if n < 5:
        raise ValueError("at least five postures are required for the jackknife")
    full = fit_payload(rotations, wrenches, gravity_m_s2=gravity_m_s2)
    masses, centers, angles = [], [], []
    for left_out in range(n):
        keep = np.arange(n) != left_out
        fit = fit_payload(rotations[keep], wrenches[keep], gravity_m_s2=gravity_m_s2)
        masses.append(fit.mass_kg)
        centers.append(fit.center_of_mass_flange_m)
        cosine = float(
            np.clip(fit.gravity_direction_world @ full.gravity_direction_world, -1.0, 1.0)
        )
        angles.append(math.degrees(math.acos(cosine)))
    scale = (n - 1) / n

    def standard_error(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        return np.sqrt(scale * np.sum((values - values.mean(axis=0)) ** 2, axis=0))

    return PayloadUncertainty(
        mass_kg=float(standard_error(masses)),
        center_of_mass_flange_m=standard_error(centers),
        # Angles are deviations from the full fit, so they are not re-centred.
        gravity_direction_deg=float(math.sqrt(scale * float(np.sum(np.square(angles))))),
    )


def generate_wrist_calibration_poses(
    start_q_rad: np.ndarray,
    q_min_rad: np.ndarray,
    q_max_rad: np.ndarray,
    *,
    margin_rad: float = math.radians(2.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Wrist-only postures around the start, scaled to stay inside joint limits."""
    start = np.asarray(start_q_rad, dtype=np.float64).reshape(-1)
    if start.size != DEFAULT_WRIST_OFFSETS_DEG.shape[1]:
        raise ValueError(
            f"default wrist postures need a {DEFAULT_WRIST_OFFSETS_DEG.shape[1]}-joint arm; "
            "provide a pose file"
        )
    return generate_relative_calibration_poses(
        start,
        q_min_rad,
        q_max_rad,
        margin_rad=margin_rad,
        offsets_deg=DEFAULT_WRIST_OFFSETS_DEG,
    )
