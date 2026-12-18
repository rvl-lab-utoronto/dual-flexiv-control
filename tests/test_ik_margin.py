"""The optional soft joint-limit task uses the same bounded Pink IK solve."""

import numpy as np
import pytest

pytest.importorskip("pinocchio")

from dual_flexiv_control.tools.kinematics import (
    POSTURE_COST,
    ArmKinematics,
    KinematicsError,
)

HOME = np.array([0.6748, -0.3434, -0.3390, 1.9240, 0.0985, 0.6357, -1.0757])
BUFFER = np.deg2rad(10)


@pytest.fixture(scope="module")
def arm():
    return ArmKinematics()


@pytest.mark.parametrize("value", [-0.1, np.inf, np.nan, None])
def test_rejects_invalid_buffer(arm, value):
    with pytest.raises(KinematicsError, match="limit_buffer_rad"):
        arm.ik(arm.fk(HOME), HOME, limit_buffer_rad=value)


def test_buffer_ignores_seed_distance_box_and_interior_joints(arm):
    target = arm.fk(HOME)
    target[2, 3] += 0.005
    kw = {"posture_cost": POSTURE_COST, "max_joint_delta": 0.05}
    original = arm.ik(target, HOME, **kw)
    # Every joint is close to a seed bound but far from a physical stop.
    for radius in (0, BUFFER):
        result = arm.ik(target, HOME, limit_buffer_rad=radius, **kw)
        np.testing.assert_array_equal(result.q, original.q)
        assert result.evaluations == original.evaluations


@pytest.mark.parametrize("side", [-1, 1])
def test_small_cartesian_step_near_either_stop(arm, side):
    seed = HOME.copy()
    seed[2] = arm.lower[2] + 0.015 if side < 0 else arm.upper[2] - 0.015
    pose = arm.fk(seed)
    at_rest = arm.ik(pose, seed, limit_buffer_rad=BUFFER)
    np.testing.assert_array_equal(at_rest.q, seed)
    assert at_rest.evaluations == 0
    pose[2, 3] += 0.005
    plain = arm.ik(pose, seed, max_joint_delta=0.03)
    result = arm.ik(pose, seed, max_joint_delta=0.03, limit_buffer_rad=BUFFER)
    assert side * (plain.q[2] - result.q[2]) > 0.001
    assert np.all((arm.lower <= result.q) & (result.q <= arm.upper))
    assert np.max(np.abs(result.q - seed)) < 0.02
    assert result.position_error_m <= 1e-4 and result.orientation_error_rad <= 1e-3
    with pytest.raises(KinematicsError, match="did not reach"):
        arm.ik(pose, seed, max_joint_delta=0.0001, limit_buffer_rad=BUFFER)


@pytest.mark.parametrize("posture_cost", [0, POSTURE_COST])
def test_jenga_placement_prefers_more_margin_at_the_same_tool_pose(arm, posture_cost):
    # Recorded episode 15 placement approach with both J3 and J5 close to their upper stops.
    seed = np.array([0.90290, -0.87913, 2.90157, -1.69071, 2.70398, 0.39562, 0.83973])
    goal = np.array([1.06523, -1.47679, 2.95844, -1.14134, 2.89191, 0.35093, -0.41812])
    tool = np.eye(4)
    tool[2, 3] = 0.12
    target = arm.fk(goal, tool=tool)
    kw = {"tool": tool, "max_joint_delta": 3.0, "posture_cost": posture_cost}
    plain = arm.ik(target, seed, **kw)
    result = arm.ik(target, seed, limit_buffer_rad=BUFFER, **kw)
    old_margin = np.minimum(plain.q - arm.lower, arm.upper - plain.q).min()
    margin = np.minimum(result.q - arm.lower, arm.upper - result.q).min()
    # A reachable pose may still require some joints inside the soft buffer.
    assert old_margin + np.deg2rad(0.3) < margin < BUFFER
    np.testing.assert_allclose(arm.fk(result.q, tool=tool), target, atol=1e-4)
