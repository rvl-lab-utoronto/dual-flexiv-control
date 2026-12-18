"""Timing and collision checks for single-arm Cartesian plans, offline."""

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest
from test_jenga_stack_policy import CALIBRATION

from dual_flexiv_control.tools.kinematics import ArmKinematics, RobotKinematics
from dual_flexiv_control.tools.mesh_collision import ArmCollisionWorld
from dual_flexiv_control.tools.planning import JointPlanner, PlanningError, RobotPlanning


def assert_limits(plan, rows, dt):
    np.testing.assert_array_equal(rows[[0, -1]], plan.waypoints[[0, -1]])
    speed = np.diff(rows, axis=0) / dt
    accel = np.diff(speed, axis=0, prepend=0., append=0.) / dt
    assert np.all(np.abs(speed) <= plan.velocity_limits + 1e-7)
    assert np.all(np.abs(accel) <= plan.acceleration_limits + 1e-7)


def test_parking_move_flows_through_ik_points_in_original_scene(monkeypatch):
    # A 20 cm parking move which used to stop 40 times along the way.
    home = np.array([0., 0., 0., np.pi / 2, 0., 0., 0.])
    q = {"left": home.copy(), "right": np.array([1.04161179, -1.45447326, -0.42346999,
                                                  1.71678925, -0.11143269, 0.96707195, 0.28617674])}
    robot = SimpleNamespace(sides=list(q), q=q.get, results={}, parameters={
        **CALIBRATION, "wrist_cameras": {"wrist_left": {}, "wrist_right": {}}})
    model = ArmKinematics()
    planner = RobotPlanning(RobotKinematics(robot, model))
    start = model.fk(q["right"])
    goal = start.copy()
    goal[:3, 3] += [-0.000389, -0.12097413, 0.16206514]
    box = {"name": "box", "pose": np.eye(4), "size": [0.04] * 3}
    box["pose"][0, 3] = 3
    plan = planner.cartesian_path("right", goal, obstacles=[box], max_velocity=.15, max_acceleration=.3)

    # A subsequent query changes both the caller's inputs and the cached mesh rig.
    q["left"][0] += .1
    box["pose"][:] = start
    assert not planner.clear("right", q["right"], obstacles=[box])[0]
    checked = []
    motion_clear = ArmCollisionWorld.motion_clear

    def check(world, a, b):
        np.testing.assert_array_equal(world.rig.q[world.rig.q_index["left"]], home)
        assert world.coverage["task_boxes"] == 1
        checked.append((a, b))
        return motion_clear(world, a, b)

    monkeypatch.setattr(ArmCollisionWorld, "motion_clear", check)
    rows = plan.sample(.01)
    assert len(plan.waypoints) == 42
    assert len(rows) < 450
    assert_limits(plan, rows, .01)
    speed = np.max(np.abs(np.diff(rows, axis=0)), axis=1) / .01
    assert speed[len(rows) // 4:3 * len(rows) // 4].min() > .05
    np.testing.assert_array_equal(checked, list(pairwise(rows)))


class ToyArm:
    dof = 2
    velocity = np.ones(2)

    def validate_q(self, q, *, bounded):
        return np.asarray(q)

    def fk(self, q, *, tool):
        return np.eye(4)

    def ik(self, pose, seed, *, tool):
        x = pose[0, 3]
        return SimpleNamespace(q=np.array([x, x**2]))


class CornerWorld:
    coverage = {"self_collision": True}
    last_collision = "obstacle"
    last_collision_details = {"name": "obstacle"}

    def __init__(self, **kwargs):
        self.closed = self.rejected = False

    def valid(self, q):
        assert not self.closed
        x, y = q
        # The curve dips below the original segment leading to (.5, .25).
        if .2 < x < .3 and y < .5 * x - .01:
            self.rejected = True
            return False
        return True

    def close(self):
        self.closed = True


def corner_plan(scene):
    goal = np.eye(4)
    goal[0, 3] = 1.
    return JointPlanner(ToyArm()).cartesian(np.zeros(2), goal, obstacles=[], scene=scene,
                                           translation_step_m=.5, resolution_rad=.02)


def test_curve_hitting_obstacle_falls_back_to_checked_segments():
    worlds = []

    def make(**kwargs):
        worlds.append(CornerWorld(**kwargs))
        return worlds[-1]

    plan = corner_plan(make)
    assert worlds[0].closed and not worlds[0].rejected
    rows = plan.sample(.01)
    assert worlds[1].closed and worlds[1].rejected
    assert_limits(plan, rows, .01)
    assert np.any(np.all(rows == [.5, .25], axis=1))
    x, y = rows.T
    np.testing.assert_allclose(y, np.maximum(.5 * x, 1.5 * x - .5), atol=1e-12)


def test_blocked_inter_command_motion_also_rejects_fallback():
    class Blocked(CornerWorld):
        def motion_clear(self, a, b):
            return False

    plan = corner_plan(Blocked)
    with pytest.raises(PlanningError, match="obstacle") as error:
        plan.sample(.01)
    assert error.value.details == Blocked.last_collision_details


def test_tiny_reversal_survives_segment_fallback():
    plan = corner_plan(CornerWorld)
    plan.waypoints[:] = [[0, 0], [1e-7, 0], [0, 0]]
    rows = plan.sample(.01)
    np.testing.assert_array_equal(rows, plan.waypoints)
    assert_limits(plan, rows, .01)
