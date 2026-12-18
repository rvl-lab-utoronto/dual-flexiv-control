"""Offline joint planning with both Rizon models, the wrist meshes and a calibrated table."""

from itertools import pairwise

import numpy as np
import pytest
from test_jenga_stack_policy import CALIBRATION

from dual_flexiv_control.layout import DFCStateActionLayout
from dual_flexiv_control.policy.code import Robot, compile_program
from dual_flexiv_control.tools.mesh_collision import rig_for_scene
from dual_flexiv_control.tools.planning import BimanualPlan, PlanningError

HOME = np.array([0.0, 0.0, 0.0, np.pi / 2, 0.0, 0.0, 0.0])


@pytest.fixture
def robot():
    layout = DFCStateActionLayout.bimanual_qpos()
    slices = {s: layout.state_slice(s, "q") for s in layout.sides}
    r = Robot(layout, slices, {}, 100)
    r.parameters = {**CALIBRATION, "wrist_cameras": {"wrist_left": {}, "wrist_right": {}}}
    r._observe({"observation.state": np.tile(HOME, 2)})
    return r


def crossing(angle):
    # At 1.3 rad the left wrist camera meets right link 5. Both arms
    # are clear before and after the crossing.
    rest = [-0.9, 0.0, 0.7, 0.0, 0.0, 0.0]
    return {"left": np.array([-angle, *rest]), "right": np.array([angle, *rest])}


def test_one_clock_for_unequal_travel_and_independent_grippers(robot):
    goals = {"right": HOME.copy(), "left": HOME.copy()}
    goals["right"][0], goals["left"][0] = 0.24, -0.06
    plan = robot.planning.bimanual_path(goals, max_velocity=0.2, max_acceleration=0.4)
    assert isinstance(plan, BimanualPlan)
    assert plan.waypoints.shape == (2, 14)
    assert {"table", "pedestal", "static camera"} <= set(plan.coverage["static"])
    assert plan.coverage["moving_arms"] == ["left", "right"]
    samples = plan.sample(robot.dt)
    np.testing.assert_array_equal(samples[0], np.tile(HOME, 2))
    np.testing.assert_array_equal(samples[-1], np.r_[goals["left"], goals["right"]])
    np.testing.assert_allclose(samples[:, 0], -samples[:, 7] / 4, atol=1e-10)
    assert np.all(np.diff(samples[:, 7]) > 0)
    assert np.max(np.abs(np.diff(samples, axis=0))) / robot.dt <= 0.20001
    assert np.max(np.abs(np.diff(samples, n=2, axis=0))) / robot.dt**2 <= 0.40001

    rows = np.array(list(plan.actions(robot, gripper={"left": 0.8, "right": 0.2})))
    assert rows.shape == (len(samples), 16)
    np.testing.assert_allclose(rows[:, :7], samples[:, :7])
    np.testing.assert_allclose(rows[:, 8:15], samples[:, 7:])
    assert np.all(rows[:, 7] == 0.8) and np.all(rows[:, 15] == 0.2)


def test_direct_crossing_refused_then_rrt_finds_a_checked_detour(robot):
    start, goals = crossing(1.0), crossing(1.55)
    with pytest.raises(PlanningError, match="direct joint segment") as failure:
        robot.planning.bimanual_path(goals, start=start, allow_detour=False)
    details = failure.value.details
    assert 0 < details["path_fraction"] < 1
    assert {name.split(".")[0] for name in details["bodies"]} == {"left", "right"}
    assert set(details["q"]) == {"left", "right"}
    assert robot.results["planning_failure"]["details"] == details

    plan = robot.planning.bimanual_path(goals, start=start, timeout_s=10)
    assert "planning_failure" not in robot.results
    assert len(plan.waypoints) > 2
    samples = plan.sample(robot.dt)
    np.testing.assert_array_equal(samples[0], np.r_[start["left"], start["right"]])
    np.testing.assert_array_equal(samples[-1], np.r_[goals["left"], goals["right"]])
    # Check every returned edge independently with a fresh two-arm mesh scene.
    rig = rig_for_scene(robot.kinematics.model, robot.planning._scene(), sides=robot.sides,
                        clearance_m=0.005, floor_m=robot.planning.floor_m)
    points = [{"left": q[:7], "right": q[7:]} for q in plan.waypoints]
    for a, b in pairwise(points):
        assert rig.motion_clear(a, b), rig.last_collision
    # TOPP-RA must retain the checked corners, even when a corner falls between ticks.
    for corner in plan.waypoints:
        assert np.any(np.all(samples == corner, axis=1))


def test_single_arm_detours_still_search_seven_joints(robot):
    start, goal = HOME.copy(), HOME.copy()
    start[0], goal[0] = -0.5, 0.5
    post = {"pose": robot.kinematics.fk("right", HOME), "size": [0.04] * 3}
    plan = robot.planning.joint_path("right", goal, start=start, obstacles=[post])
    assert len(plan.waypoints) > 2 and plan.waypoints.shape[1] == 7
    np.testing.assert_array_equal(plan.waypoints[[0, -1]], [start, goal])


@pytest.mark.parametrize("where", ["start", "goal"])
def test_colliding_endpoints_are_refused(robot, where):
    a, b = crossing(1.3), crossing(1.0)
    if where == "goal":
        a, b = b, a
    with pytest.raises(PlanningError, match=f"{where} configuration is in collision"):
        robot.planning.bimanual_path(b, start=a)


@pytest.mark.parametrize(("side", "frame"), [("right", "left"), ("left", "right"), ("left", "mount")])
def test_task_boxes_are_shared_across_frames_and_scoped_to_the_call(robot, side, frame):
    pose = robot.base_pose(side) @ robot.kinematics.fk(side)
    if frame != "mount":
        pose = np.linalg.inv(robot.base_pose(frame)) @ pose
    box = {"pose": pose, "size": [0.04] * 3, "name": "post"}
    goals = {"left": HOME, "right": HOME}
    with pytest.raises(PlanningError, match="post") as failure:
        robot.planning.bimanual_path(goals, obstacles=[box], obstacle_frame=frame)
    assert any(name.startswith(side + ".") for name in failure.value.details["bodies"])
    assert robot.planning.clear("left", HOME)[0]
    plan = robot.planning.bimanual_path(goals)
    assert plan.coverage["task_boxes"] == 0
    assert len(list(plan.actions(robot))) == 1


@pytest.mark.parametrize(("changes", "message"), [
    ({"goals": {"right": HOME}}, "goals"),
    ({"start": {"left": HOME, "right": HOME, "other": HOME}}, "start"),
    ({"goals": {"left": [np.nan] * 7, "right": HOME}}, "finite"),
    ({"start": {"left": HOME, "right": [100] * 7}}, "joint limits"),
    ({"goals": {"left": HOME, "right": [0] * 6}}, "right"),
    ({"obstacle_frame": "camera"}, "obstacle_frame"),
    ({"obstacles": [{"size": [0, 1, 1], "pose": np.eye(4)}]}, "positive"),
    ({"max_velocity": 0}, "max_velocity"),
    ({"timeout_s": 1e-12}, "timed out"),
])
def test_invalid_inputs_and_timeout_are_reported(robot, changes, message):
    params = {"goals": {"left": HOME, "right": HOME}, **changes}
    with pytest.raises(PlanningError, match=message):
        robot.planning.bimanual_path(**params)
    assert message in robot.results["planning_failure"]["error"]


def test_requires_two_driven_sides_and_complete_gripper_targets(robot):
    goals = {"left": HOME, "right": HOME}
    plan = robot.planning.bimanual_path(goals)
    with pytest.raises(PlanningError, match="both driven arms"):
        next(plan.actions(robot.arm("left")))
    for invalid in ({"right": 0.1}, 1.1, np.nan):
        with pytest.raises(PlanningError, match="gripper"):
            next(plan.actions(robot, gripper=invalid))
    robot.sides = ("left",)
    for start in (None, goals):
        with pytest.raises(PlanningError, match="both driven arms"):
            robot.planning.bimanual_path(goals, start=start)


def test_restricted_skill_yields_both_arms_together(robot):
    run = compile_program("""
def run(robot):
    left, right = robot.q("left"), robot.q("right")
    left[0], right[0] = -0.03, 0.05
    plan = robot.planning.bimanual_path({"left": left, "right": right})
    yield from skills.follow_bimanual(robot, plan, gripper={"left": 1, "right": 0})
""")
    rows = np.asarray(list(run(robot)))
    assert rows.shape[1] == 16 and len(rows) > 2
    assert np.all(np.diff(rows[:, 0]) < 0) and np.all(np.diff(rows[:, 8]) > 0)
    assert np.all(rows[:, 7] == 1) and np.all(rows[:, 15] == 0)
