"""Hardware-free tests for Flexiv gravity/base-pose calibration math."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dual_flexiv_control.base_pose_calibration import STANDARD_GRAVITY_M_S2
from dual_flexiv_control.base_pose_calibration import angle_between_vectors_deg
from dual_flexiv_control.base_pose_calibration import fit_gravity_vector
from dual_flexiv_control.base_pose_calibration import generate_relative_calibration_poses
from dual_flexiv_control.base_pose_calibration import gravity_to_base_pose


def _rotation_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def test_robust_gravity_fit_recovers_vector_and_channel_bias():
    rng = np.random.default_rng(42)
    maps = rng.normal(size=(18, 7, 3))
    gravity = np.array([3.2, -1.7, -9.1])
    bias = np.linspace(-0.25, 0.25, 7)
    observations = np.einsum("pci,i->pc", maps, gravity) + bias
    observations += rng.normal(scale=0.002, size=observations.shape)
    observations[4, 2] += 4.0  # one contact-like outlier

    fit = fit_gravity_vector(maps, observations)

    assert fit.gravity == pytest.approx(gravity, abs=0.01)
    assert fit.channel_bias == pytest.approx(bias, abs=0.01)
    assert fit.condition_number < 3.0
    assert fit.rank == 10


@pytest.mark.parametrize(
    ("roll", "pitch", "yaw"),
    [(0.30, -0.40, 0.80), (-0.70, 0.20, -1.00), (0.0, math.pi / 4, 1.20)],
)
def test_gravity_to_base_pose_recovers_world_from_base_rotation(roll, pitch, yaw):
    expected_rotation = _rotation_from_rpy(roll, pitch, yaw)
    gravity_base = expected_rotation.T @ np.array([0.0, 0.0, -STANDARD_GRAVITY_M_S2])

    pose = gravity_to_base_pose(
        gravity_base,
        yaw_rad=yaw,
        translation_world_m=np.array([0.1, -0.2, 0.3]),
    )

    assert pose.roll_rad == pytest.approx(roll)
    assert pose.pitch_rad == pytest.approx(pitch)
    assert pose.yaw_rad == pytest.approx(yaw)
    assert pose.rotation_world_from_base == pytest.approx(expected_rotation)
    assert pose.rotation_world_from_base @ gravity_base == pytest.approx(
        [0.0, 0.0, -STANDARD_GRAVITY_M_S2], abs=1e-12
    )
    assert pose.quaternion_wxyz[[1, 2, 3, 0]] == pytest.approx(pose.quaternion_xyzw)


def test_relative_poses_scale_to_live_limits_and_keep_start():
    start = np.zeros(7)
    lower = np.full(7, -0.25)
    upper = np.full(7, 0.25)

    poses, scales = generate_relative_calibration_poses(
        start, lower, upper, margin_rad=0.01, minimum_scale=0.1
    )

    assert poses.shape[0] >= 6
    assert poses.shape[1] == 7
    assert poses[0] == pytest.approx(start)
    assert np.all(poses >= lower + 0.01)
    assert np.all(poses <= upper - 0.01)
    assert np.any(scales < 1.0)


def test_relative_pose_generation_rejects_start_inside_margin():
    with pytest.raises(ValueError, match="inside the requested joint-limit margin"):
        generate_relative_calibration_poses(
            np.array([0.95] * 7),
            np.full(7, -1.0),
            np.full(7, 1.0),
            margin_rad=0.1,
        )


def test_angle_between_vectors():
    assert angle_between_vectors_deg([1, 0, 0], [0, 1, 0]) == pytest.approx(90.0)
    assert angle_between_vectors_deg([1, 0, 0], [2, 0, 0]) == pytest.approx(0.0)
