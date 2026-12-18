"""Offline pose selection, pruning and joint-path reserve checks."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test_jenga_stack_policy import CALIBRATION

from dual_flexiv_control.tools.kinematics import (
    ArmKinematics,
    KinematicsError,
    RobotKinematics,
)
from dual_flexiv_control.tools.planning import (
    JointPlan,
    PlanningError,
    RobotPlanning,
    flange_sigma_min,
)


def joints(x=0., y=0.):
    return np.array([x, y, 0., 0., 0., 0., 0.])


@pytest.fixture
def rig():
    """Control the IK solutions and swept queries independently of joint planning."""
    robot = SimpleNamespace(sides=("right",), q=lambda _: joints(), results={})
    model = ArmKinematics()
    model.jacobian = lambda q: np.eye(6, 7)
    model.ik = Mock()
    planning = RobotPlanning(RobotKinematics(robot, model))
    scene = SimpleNamespace(
        valid=lambda q: True, motion_clear=Mock(return_value=True), close=lambda: None,
        coverage={"self_collision": True}, last_collision="box", last_collision_details={},
    )
    planning._world = Mock(return_value=scene)
    return planning, model, scene


@pytest.mark.parametrize("sign", [-1, 1])
def test_path_cost_is_additive_and_penalizes_either_stop(rig, sign):
    planning, model, _ = rig
    stop = model.lower[0] if sign < 0 else model.upper[0]
    path = [joints(stop - sign * .05, y) for y in (0., .2, -.1)]
    score = planning.path_cost
    assert score([path[0], path[0]]) == 0.
    assert score([joints(), joints(y=.2)]) == pytest.approx(.2)
    # Half the buffer remaining doubles the travel cost (1 + 4 * .5**2).
    first = score(path[:2], limit_buffer_rad=.1)
    second = score(path[1:], limit_buffer_rad=.1)
    assert first == pytest.approx(.4)
    assert second == pytest.approx(.6)
    assert score(path, limit_buffer_rad=.1) == pytest.approx(first + second)


def test_path_cost_detects_interior_weakness_and_changes_pose_ranking(rig):
    planning, model, scene = rig
    model.jacobian = lambda q: np.eye(6, 7) * (.025 if .01 < q[0] < .19 else 1.)
    weak, clear = joints(.2), joints(y=.22)
    assert planning.path_cost([joints(), weak]) > planning.path_cost([joints(), clear])
    model.ik.side_effect = [SimpleNamespace(q=weak), SimpleNamespace(q=clear)]
    plan = planning.pose_path("right", np.eye(4), obstacles=[], max_attempts=2)
    np.testing.assert_array_equal(plan.waypoints[-1], clear)
    assert plan.coverage["path_cost"] == pytest.approx(.22)
    scene.motion_clear.assert_called_once()


@pytest.mark.parametrize("path", [[], np.zeros((1, 14)), [joints(), joints(np.nan)]])
def test_path_cost_rejects_invalid_waypoints(rig, path):
    with pytest.raises(PlanningError, match="finite single-arm"):
        rig[0].path_cost(path)


def test_easy_pose_stops_after_local_ik_and_forwards_soft_buffer(rig):
    planning, model, _ = rig
    model.ik.return_value = SimpleNamespace(q=joints(.2))
    plan = planning.pose_path("right", np.eye(4), obstacles=[], limit_buffer_rad=.12)
    model.ik.assert_called_once()
    np.testing.assert_array_equal(model.ik.call_args.args[1], joints())
    assert model.ik.call_args.kwargs["limit_buffer_rad"] == .12
    assert plan.coverage["ik_attempts"] == 1


def test_pose_skips_failed_duplicate_and_out_of_budget_candidates(rig):
    planning, model, scene = rig
    model.ik.side_effect = [
        KinematicsError("no convergence"), SimpleNamespace(q=joints(model.upper[0] - .01)),
        SimpleNamespace(q=joints(.5)), SimpleNamespace(q=joints(.2)),
    ]
    plan = planning.pose_path("right", np.eye(4), obstacles=[], seeds=[joints(), joints(.35)],
                              max_cost=.5, max_attempts=4)
    np.testing.assert_array_equal(model.ik.call_args_list[1].args[1], joints(.35))
    assert plan.coverage["ik_attempts"] == 4
    np.testing.assert_array_equal(plan.waypoints[-1], joints(.2))
    scene.motion_clear.assert_called_once()


def test_pose_rejects_goal_in_hard_reserve_before_sweeping(rig):
    planning, model, _ = rig
    model.ik.return_value = SimpleNamespace(q=joints(model.upper[0] - .06))
    with pytest.raises(PlanningError, match="joint limit margin"):
        planning.pose_path("right", np.eye(4), obstacles=[], joint_margin_rad=.08, max_attempts=1)
    planning._world.assert_not_called()


def test_pose_rejects_singular_start_before_spending_ik(rig):
    planning, model, _ = rig
    model.jacobian = lambda q: np.zeros((6, 7))
    with pytest.raises(PlanningError, match="start configuration.*singularity"):
        planning.pose_path("right", np.eye(4), obstacles=[])
    model.ik.assert_not_called()


def test_distance_bound_rejects_even_equal_cost_before_ranking_or_sweeping(rig):
    planning, model, _ = rig
    planning.path_cost = Mock(side_effect=AssertionError("cannot improve the incumbent"))
    model.ik.return_value = SimpleNamespace(q=joints(.5))
    with pytest.raises(PlanningError, match="within budget"):
        planning.pose_path("right", np.eye(4), obstacles=[], max_cost=.5, max_attempts=1)
    planning._world.assert_not_called()


@pytest.mark.parametrize("detours", [True, False])
def test_penalized_direct_cost_is_pruned_before_sweeping(rig, detours):
    planning, model, _ = rig
    model.ik.return_value = SimpleNamespace(q=joints(.2))
    model.jacobian = lambda q: np.eye(6, 7) * .025
    with pytest.raises(PlanningError, match="within budget"):
        planning.pose_path("right", np.eye(4), obstacles=[], max_cost=.23, max_attempts=1,
                           allow_detour=detours)
    planning._world.assert_not_called()


def test_pose_does_not_consume_extra_seed_after_budget(rig):
    planning, model, _ = rig
    model.ik.side_effect = KinematicsError("no convergence")

    def seeds():
        yield joints(.1)
        raise AssertionError("seed requested after attempts exhausted")

    with pytest.raises(PlanningError, match="after 2 IK attempts"):
        planning.pose_path("right", np.eye(4), obstacles=[], seeds=seeds(), max_attempts=2)
    assert model.ik.call_count == 2


def test_blocked_pose_tries_another_direct_goal_before_a_detour(rig):
    planning, model, scene = rig
    planning.planner._detour = Mock(side_effect=AssertionError("direct alternative available"))
    scene.motion_clear.side_effect = [False, True]
    model.ik.side_effect = [SimpleNamespace(q=joints(x)) for x in (.2, .201, .4)]
    plan = planning.pose_path("right", np.eye(4), obstacles=[], max_attempts=3)
    np.testing.assert_array_equal(plan.waypoints[-1], joints(.4))
    assert scene.motion_clear.call_count == 2
    assert "planning_failure" not in planning.kinematics.robot.results


def test_cost_ceiling_also_applies_to_actual_detour(rig):
    planning, model, scene = rig
    model.ik.return_value = SimpleNamespace(q=joints(.2))
    scene.motion_clear.return_value = False
    planning.planner._detour = Mock(return_value=[joints(), joints(y=.4), joints(.2)])
    with pytest.raises(PlanningError, match="within budget"):
        planning.pose_path("right", np.eye(4), obstacles=[], max_cost=.5, max_attempts=1)
    planning.planner._detour.assert_called_once()


@pytest.mark.parametrize("sign", [-1, 1])
def test_joint_reserve_allows_retreat_and_rechecks_timed_commands(rig, monkeypatch, sign):
    planning, model, _ = rig
    stop = model.lower[0] if sign < 0 else model.upper[0]
    start = joints(stop - sign * .04)
    options = {"start": start, "obstacles": [], "joint_margin_rad": .1}
    with pytest.raises(PlanningError, match="goal configuration.*margin"):
        planning.joint_path("right", joints(stop - sign * .09), **options)
    goal = joints(stop - sign * .1)
    plan = planning.joint_path("right", goal, **options)
    assert plan.coverage["joint_margin_rad"] == .1
    rows = plan.sample(.05)
    assert np.all(sign * rows[:, 0] <= sign * start[0])
    monkeypatch.setattr(JointPlan, "_sample_segments", lambda self, dt: np.array([start, joints(stop), goal]))
    with pytest.raises(PlanningError, match="sampled path.*margin"):
        plan.sample(.05)


def test_joint_reserve_constrains_detour_vertices_and_both_edge_directions(rig):
    planning, model, scene = rig
    scene.motion_clear.side_effect = lambda a, b: bool(a[1] or b[1])

    def detour(start, goal, valid, edge, *args):
        bad = joints(model.upper[0] - .01, .1)
        via = joints(.1, .1)
        assert not valid(bad)
        assert not edge(start, bad) and not edge(bad, goal)
        assert valid(via) and edge(start, via) and edge(via, goal)
        return [start, via, goal]

    planning.planner._detour = detour
    plan = planning.joint_path("right", joints(.2), obstacles=[], joint_margin_rad=.1)
    assert len(plan.waypoints) == 3
    assert scene.motion_clear.call_count == 3


@pytest.mark.parametrize("margin", [-.1, np.nan, np.inf, 3.])
def test_joint_reserve_rejects_invalid_or_impossible_values(rig, margin):
    with pytest.raises(PlanningError, match="joint_margin_rad"):
        rig[0].joint_path("right", joints(.2), obstacles=[], joint_margin_rad=margin)


def test_joint_reserve_cannot_be_bypassed_with_unchecked_interpolation(rig):
    with pytest.raises(PlanningError, match="requires check_collisions=True"):
        rig[0].joint_path("right", joints(.2), obstacles=[], joint_margin_rad=.1, check_collisions=False)


def test_recorded_pose_can_be_reached_without_the_singular_joint_segment():
    # Rounded episode 12 configurations, replayed on the calibrated mesh scene.
    start = np.array([.897602, -1.179612, -.148810, 1.523360, -.445528, .497999, -.375631])
    goal = np.array([.385202, -2.011237, -.608689, -1.091233, -.215459, -.999883, 1.945998])
    left = np.array([.021898, .005563, .012269, 1.566626, -.001218, .000243, -.024817])
    tool = np.array([[0., -1., 0., 0.], [1., 0., 0., 0.], [0., 0., 1., .19], [0., 0., 0., 1.]])
    robot = SimpleNamespace(
        sides=("left", "right"), q={"left": left, "right": start}.get, results={},
        parameters={**CALIBRATION, "wrist_cameras": {"wrist_left": {}, "wrist_right": {}}},
    )
    model = ArmKinematics()
    planning = RobotPlanning(RobotKinematics(robot, model))
    target = model.fk(goal, tool=tool)
    with pytest.raises(PlanningError, match="direct joint segment is near a singularity"):
        planning.joint_path("right", goal, obstacles=[], allow_detour=False, min_singular_value=.02)
    plan = planning.pose_path("right", target, tool=tool, obstacles=[], allow_detour=False, timeout_s=15.)
    rows = plan.sample(.05)
    np.testing.assert_allclose(model.fk(rows[-1], tool=tool), target, atol=1e-4)
    assert min(flange_sigma_min(model, q) for q in rows) >= .02
    assert np.min(np.minimum(rows - model.lower, model.upper - rows)) >= np.deg2rad(2)
    assert plan.coverage["path_cost"] < planning.path_cost([start, goal])
