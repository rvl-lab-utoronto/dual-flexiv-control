"""Single-arm joint planning with a flange Jacobian constraint on the calibrated rig."""

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest
from test_jenga_stack_policy import CALIBRATION

from dual_flexiv_control.tools.kinematics import ArmKinematics, RobotKinematics
from dual_flexiv_control.tools.planning import PlanningError, RobotPlanning

HOME = np.array([0., 0., 0., np.pi / 2, 0., 0., 0.])
START = np.array([0., 0., 0., np.pi / 2, 0., 2.25, 0.])
MIN_SIGMA = 0.02


@pytest.fixture(scope="module")
def planning():
    robot = SimpleNamespace(
        sides=("left", "right"), q=lambda side: HOME, results={},
        parameters={**CALIBRATION, "wrist_cameras": {"wrist_left": {}, "wrist_right": {}}},
    )
    return RobotPlanning(RobotKinematics(robot, ArmKinematics()))


def test_collision_clear_segment_near_singularity_gets_a_checked_detour(planning):
    # The wrist passes near a singularity at J6 = 1.84 rad. Both endpoints are clear.
    direct = planning.joint_path("right", HOME, start=START, obstacles=[])
    np.testing.assert_array_equal(direct.waypoints, [START, HOME])
    resolution = 0.015
    options = {"start": START, "obstacles": [], "min_singular_value": MIN_SIGMA, "resolution_rad": resolution}
    with pytest.raises(PlanningError, match="direct joint segment is near a singularity") as failure:
        planning.joint_path("right", HOME, allow_detour=False, **options)
    assert failure.value.details["singular_value"] < MIN_SIGMA
    assert HOME[5] < failure.value.details["q"][5] < START[5]

    plan = planning.joint_path("right", HOME, timeout_s=15, **options)
    assert len(plan.waypoints) > 2
    np.testing.assert_array_equal(plan.waypoints[[0, -1]], [START, HOME])
    assert plan.coverage["min_singular_value"] == MIN_SIGMA
    assert plan.coverage["singularity_resolution_rad"] == resolution
    world = planning._world("right", obstacles=[])
    for a, b in pairwise(plan.waypoints):
        assert world.motion_clear(a, b)
        count = int(np.ceil(np.max(np.abs(b - a)) / resolution))
        for q in np.linspace(a, b, count + 1):
            assert np.linalg.svd(world.model.jacobian(q), compute_uv=False)[-1] >= MIN_SIGMA


@pytest.mark.parametrize("where", ["start", "goal"])
def test_singular_endpoint_cannot_be_detoured_around(planning, where):
    start, goal = (np.zeros(7), HOME) if where == "start" else (HOME, np.zeros(7))
    with pytest.raises(PlanningError, match=f"{where} configuration is near a singularity") as error:
        planning.joint_path("right", goal, start=start, obstacles=[], min_singular_value=MIN_SIGMA)
    assert error.value.details["singular_value"] < MIN_SIGMA
    assert error.value.details["q"] == [0.] * 7


def test_rig_checks_the_whole_motion_between_jacobian_samples(planning):
    start, goal = HOME.copy(), HOME.copy()
    start[0], goal[0] = -0.5, 0.5
    post = {"pose": planning.kinematics.fk("right", HOME), "size": [0.04] * 3}
    with pytest.raises(PlanningError, match="direct joint segment is in collision") as failure:
        planning.joint_path("right", goal, start=start, obstacles=[post], allow_detour=False,
                            resolution_rad=2.0, min_singular_value=MIN_SIGMA)
    assert 0 < failure.value.details["path_fraction"] < 1


def test_nonfinite_jacobian_fails_closed(planning, monkeypatch):
    monkeypatch.setattr(planning.kinematics.model, "jacobian", lambda q: np.full((6, 7), np.nan))
    with pytest.raises(PlanningError, match="finite .* flange Jacobian"):
        planning.joint_path("right", HOME, obstacles=[], min_singular_value=MIN_SIGMA)


@pytest.mark.parametrize("threshold", [0, -1, np.nan, np.inf])
def test_invalid_threshold(planning, threshold):
    with pytest.raises(PlanningError, match="min_singular_value must be finite and positive"):
        planning.joint_path("right", HOME, obstacles=[], min_singular_value=threshold)


def test_unchecked_interpolation_cannot_silently_skip_the_constraint(planning):
    with pytest.raises(PlanningError, match="requires check_collisions=True"):
        planning.joint_path("right", HOME, obstacles=[], check_collisions=False, min_singular_value=MIN_SIGMA)
