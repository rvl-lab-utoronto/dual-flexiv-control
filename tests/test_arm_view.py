"""Robot.arm(side): one-arm skills inside a two-arm program; Robot.base_pose."""
import numpy as np
import pytest

from dual_flexiv_control.layout import DFCStateActionLayout
from dual_flexiv_control.policy.code import CodePolicyError, Robot
from dual_flexiv_control.session import compose_config


@pytest.fixture()
def robot():
    cfg = compose_config(["rig=bimanual"])
    layout = DFCStateActionLayout.from_arms(cfg.arms, ["q"], ["left", "right"])
    slices = {side: layout.state_slice(side, "q") for side in ("left", "right")}
    home = {"left": np.full(7, 0.1), "right": np.full(7, -0.1)}
    r = Robot(layout, slices, home, 100.0)
    state = np.zeros(layout.state_slice("right", "q").stop)
    state[slices["left"]] = np.arange(7) * 0.01
    state[slices["right"]] = -np.arange(7) * 0.02
    r._observe({"observation.state": state.astype(np.float32)})
    r.layout = layout
    return r


def unpack(robot, row):
    layout = robot.layout
    return {side: (row[layout.primary_slice(side)], float(row[layout.gripper_index(side)]))
            for side in ("left", "right")}


def test_view_commands_its_arm_and_holds_the_other(robot):
    view = robot.arm("right")
    assert view.sides == ("right",)
    target = np.full(7, 0.3)
    got = unpack(robot, view.action({"right": target}, 0.7))
    np.testing.assert_allclose(got["right"][0], target)
    assert got["right"][1] == pytest.approx(0.7)
    np.testing.assert_allclose(got["left"][0], robot.q("left"), atol=1e-6)   # held where measured
    assert got["left"][1] == 0.0


def test_pinned_gripper_wins_whatever_the_skill_asks(robot):
    view = robot.arm("left", gripper={"left": 1.0})
    for asked in (0.0, 0.5, {"left": 0.0}):
        assert unpack(robot, view.action({"left": np.zeros(7)}, asked))["left"][1] == 1.0
    rows = list(view.hold(0.03, gripper=0.0)) + list(view.hold_home(0.03))
    assert rows and all(unpack(robot, row)["left"][1] == 1.0 for row in rows)
    np.testing.assert_allclose(unpack(robot, rows[-1])["left"][0], robot.home("left"))
    # the other arm keeps its open gripper and its pose
    right = robot.arm("right", hold={"left": np.full(7, 0.2)}, gripper={"left": 1.0})
    got = unpack(robot, right.action({"right": np.zeros(7)}, 0.0))
    assert got["left"][1] == 1.0
    np.testing.assert_allclose(got["left"][0], 0.2)


def test_view_reads_through_to_the_robot(robot):
    view = robot.arm("left")
    np.testing.assert_allclose(view.q("right"), robot.q("right"))
    assert view.dt == robot.dt and view.kinematics is robot.kinematics
    view.results["x"] = 1
    assert robot.results["x"] == 1


def test_bad_views_are_refused(robot):
    with pytest.raises(CodePolicyError):
        robot.arm("middle")
    with pytest.raises(CodePolicyError):
        robot.arm("left", hold={"left": np.zeros(7)})
    with pytest.raises(CodePolicyError):
        robot.arm("left", hold={"right": np.zeros(3)})
    with pytest.raises(CodePolicyError):
        robot.arm("left", gripper={"left": 2.0})
    with pytest.raises(CodePolicyError):
        robot.arm("left").action({"right": np.zeros(7)})


def test_base_pose_maps_between_the_arms(robot):
    left, right = robot.base_pose("left"), robot.base_pose("right")
    assert left[0, 3] == pytest.approx(-right[0, 3]) and abs(right[0, 3]) > 0.1
    point_right = np.array([0.1, 0.2, 0.3, 1.0])
    in_left = np.linalg.inv(left) @ right @ point_right
    np.testing.assert_allclose(right @ point_right, left @ in_left)
    with pytest.raises(CodePolicyError):
        robot.base_pose("middle")


def test_grip_force_cap_and_measured_grip_force(robot):
    assert robot.grip_force_limits == {} and robot.grip_force("right") is None
    robot.arm("right").set_grip_force("right", 30)  # a view sets it on the robot
    assert robot.grip_force_limits == {"right": 30.0}
    robot.set_grip_force("right", None)
    assert robot.grip_force_limits == {"right": None}
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(CodePolicyError, match="positive number of newtons"):
            robot.set_grip_force("right", bad)
    with pytest.raises(CodePolicyError, match="unknown side"):
        robot.set_grip_force("middle", 10)
    state = np.zeros(robot.layout.state_slice("right", "q").stop, dtype=np.float32)
    robot._observe({"observation.state": state, "observation.gripper.right": 0.02,
                    "observation.gripper_force.right": 48.5})
    assert robot.grip_force("right") == pytest.approx(48.5)
    assert robot.gripper_width("right") == pytest.approx(0.02)
