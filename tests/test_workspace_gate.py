"""The stream gateway's workspace gate: the control service's own collision check.

A streaming policy proposes targets; these tests pin that what the arm may do
is decided here, outside the program, whatever the program planned with.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from dual_flexiv_control.configs import StreamPolicyCfg
from dual_flexiv_control.policy import PolicyUnavailable
from dual_flexiv_control.policy.stream_gateway import StreamGateway
from dual_flexiv_control.policy.workspace_gate import TargetRefusal, WorkspaceGate
from dual_flexiv_control.policy.workspace_gate import WorkspaceGateError
from dual_flexiv_control.policy.workspace_gate import load_scene
from dual_flexiv_control.streams.ring import Samples
from dual_flexiv_control.tools.kinematics import ArmKinematics

from test_stream_policy import HOME, _samples, gw, rollout  # noqa: F401 - fixtures

SWUNG = HOME + np.array([1.0, 0, 0, 0, 0, 0, 0])
PAST = HOME + np.array([2.0, 0, 0, 0, 0, 0, 0])


def _box(center, size):
    pose = np.eye(4)
    pose[:3, 3] = center
    return {"pose": pose.tolist(), "size": [float(size)] * 3}


def _scene_file(tmp_path, **extra):
    """A calibration whose table (a real object, unlike a keep-out) sits where the flange is at SWUNG."""
    flange = ArmKinematics().link_poses(SWUNG)["flange"][:3, 3]
    scene = {"side": "right", "T_base_camera": _box([2, 2, 2], 1)["pose"], "table": _box(flange, 0.2),
             "obstacles": [], "tool_boxes": [], **extra}
    path = tmp_path / "calibration.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(scene), encoding="utf-8")
    return path


@pytest.fixture
def gate(tmp_path):
    made = WorkspaceGate(["right"], load_scene(_scene_file(tmp_path)))
    yield made
    made.close()


def test_a_clear_target_passes_and_the_table_blocks_with_a_plain_reason(gate):
    assert gate.check({"right": HOME}) is None
    reason = gate.check({"right": SWUNG})
    assert isinstance(reason, TargetRefusal)
    assert reason.startswith("right: workspace gate:") and "the table" in reason
    assert "at the target" in reason
    assert gate.coverage["right"]["self_collision"]


def test_the_motion_to_a_sparse_target_is_checked_too(gate):
    """A target on the far side of the table is clear itself; the way there is not."""
    assert gate.check({"right": PAST}) is None
    reason = gate.check({"right": PAST}, {"right": HOME})
    assert isinstance(reason, TargetRefusal)
    assert "the table" in reason and "on the way to the target" in reason


def test_keep_out_volumes_in_the_calibration_are_not_used(tmp_path):
    """User rule (2026-12-10): no keep-out boxes; only real geometry is checked."""
    flange = ArmKinematics().link_poses(HOME)["flange"][:3, 3]
    gate = WorkspaceGate(["right"], load_scene(_scene_file(tmp_path, obstacles=[_box(flange, 0.3)])))
    assert gate.check({"right": HOME}) is None
    assert gate.coverage["right"]["keep_out_volumes"] == 0


def test_the_mount_and_joint_limits_are_enforced_without_any_calibration_entry(gate):
    assert {"pedestal", "static camera", "table"} <= set(gate.coverage["right"]["static"])
    assert "joint limits" in gate.check({"right": HOME + np.array([0, 0, 0, 0, 0, 0, 9.0])})


def _tool_reach():
    """How far along the flange z axis the gripper (any finger width) reaches."""
    from dual_flexiv_control.tools import mesh_collision

    parts = mesh_collision.tool_parts(mesh_collision.load_library(), mesh_collision.Tool())
    return max(float(v[:, 2].max()) for _, hulls in parts for v in hulls)


def _table_at_fingertips(tmp_path, gap):
    flange = ArmKinematics().link_poses(HOME)["flange"]
    reach = _tool_reach()
    table = flange.copy()
    table[:3, 3] = (flange @ np.array([0, 0, reach + gap + 0.05, 1.0]))[:3]
    return _scene_file(tmp_path, table={"pose": table.tolist(), "size": [0.3, 0.3, 0.1]})


@pytest.mark.parametrize("gap, refused", [(-.010, True), (.0019, True), (.0021, False), (.004, False), (.006, False)])
def test_the_gripper_meshes_keep_the_clearance_to_the_table(tmp_path, gap, refused):
    gate = WorkspaceGate(["right"], load_scene(_table_at_fingertips(tmp_path, gap)))
    reason = gate.check({"right": HOME})
    assert (reason is not None) == refused
    assert reason is None or ("gripper" in reason and "the table" in reason)
    if refused:
        assert gate.rig.last_collision_details["clearance_m"] == .002
        if gap > 0:
            assert "at least 2 mm" in reason


def test_fingertip_clearance_for_motion_between_two_clear_endpoints(tmp_path):
    gate = WorkspaceGate(["right"], load_scene(_table_at_fingertips(tmp_path, .0019)))
    swing = np.array([.3, 0, 0, 0, 0, 0, 0])
    start, goal = {"right": HOME - swing}, {"right": HOME + swing}
    assert gate.check(start) is None and gate.check(goal) is None
    reason = gate.check(goal, start)
    assert "finger tip" in reason and "table" in reason and "on the way" in reason
    assert gate.rig.last_collision_details["clearance_m"] == .002
    # A wrist roll holds the tips 2.1 mm from the table throughout.
    gate = WorkspaceGate(["right"], load_scene(_table_at_fingertips(tmp_path, .0021)))
    roll = np.array([0, 0, 0, 0, 0, 0, .06])
    assert gate.check({"right": HOME + roll}, {"right": HOME - roll}) is None


@pytest.mark.parametrize("bad", [0., -.002, np.nan, np.inf, .11])
def test_invalid_fingertip_clearance(bad):
    with pytest.raises(ValueError, match="workspace_fingertip_table_clearance_m"):
        StreamPolicyCfg(workspace_fingertip_table_clearance_m=bad)


@pytest.mark.parametrize("tip_clearance, refused", [(.002, False), (.005, True)])
def test_stream_gate_uses_and_records_both_host_clearances(
        rollout, tmp_path, tip_clearance, refused):  # noqa: F811
    run = rollout.make(control=("right",), workspace_fingertip_table_clearance_m=tip_clearance)
    rollout.threads.clear()  # This check only builds a gate, without starting the eval loop.
    run.policy.session = replace(run.policy.session, workspace_file=str(_table_at_fingertips(tmp_path, .004)))
    gate = run.policy._workspace_gate(["right"])
    gate.observe = lambda side: HOME
    assert (gate.check({"right": HOME}) is not None) == refused
    assert gate.coverage["right"]["clearance_m"] == .005
    assert gate.coverage["right"]["fingertip_table_clearance_m"] == tip_clearance


def test_calibrated_planner_keeps_five_mm_even_when_the_gate_accepts_four(tmp_path):
    """The planner keeps its own table floor and separate task-box tolerance."""
    from types import SimpleNamespace

    from dual_flexiv_control.tools.kinematics import RobotKinematics
    from dual_flexiv_control.tools.planning import PlanningError, RobotPlanning

    model = ArmKinematics()
    flange = model.fk(HOME)
    table = flange.copy()
    table[:3, 3] += flange[:3, 2] * (_tool_reach() + .004 + .05)
    path = _scene_file(tmp_path, table={"pose": table.tolist(), "size": [.3, .3, .1]})
    robot = SimpleNamespace(sides=("right",), results={}, workspace_file=str(path))
    planner = RobotPlanning(RobotKinematics(robot, model))
    gate = WorkspaceGate(["right"], load_scene(path))
    above = flange.copy()
    above[:3, 3] -= .003 * flange[:3, 2]
    start = model.ik(above, HOME).q
    assert gate.check({"right": start}) is None
    assert gate.check({"right": HOME}) is None
    assert planner.clear("right", start, clearance_m=.002)[0]
    assert not planner.clear("right", start, clearance_m=.009)[0]
    with pytest.raises(PlanningError, match="table") as failure:
        planner.cartesian_path("right", flange, start=start, obstacles=[], clearance_m=.002)
    assert failure.value.details["clearance_m"] == gate.clearance_m
    with pytest.raises(PlanningError, match="table"):
        planner.joint_path("right", HOME, start=start, obstacles=[], clearance_m=.002)
    # The same geometry as an explicit task obstacle keeps the caller's tolerance.
    box = table.copy()
    box[:3, 3] -= .003 * flange[:3, 2]
    boxes = [{"pose": box, "size": [.3, .3, .1]}]
    assert planner.clear("right", start, obstacles=boxes, clearance_m=.002)[0]
    assert not planner.clear("right", start, obstacles=boxes, clearance_m=.005)[0]
    gate.close()


def test_the_gripper_comes_from_its_meshes_not_calibration_boxes(tmp_path):
    flange = ArmKinematics().link_poses(HOME)["flange"]
    table = flange.copy()
    table[:3, 3] = (flange @ np.array([0, 0, _tool_reach() - 0.01 + 0.05, 1.0]))[:3]
    scene = load_scene(_scene_file(tmp_path, table={"pose": table.tolist(), "size": [0.3, 0.3, 0.1]}))
    assert WorkspaceGate(["right"], scene, gripper_sides=[]).check({"right": HOME}) is None
    assert "gripper" in WorkspaceGate(["right"], scene).check({"right": HOME})


def test_the_other_arm_is_checked_where_it_is_measured(tmp_path):
    scene = load_scene(_scene_file(tmp_path))
    gate = WorkspaceGate(["right"], scene, rig_sides=["left", "right"])
    assert "no live joint positions for the left arm" in gate.check({"right": HOME})
    model = ArmKinematics()
    rng = np.random.default_rng(3)
    clear = hit = None
    for q in rng.uniform(model.lower, model.upper, (3000, 7)):
        gate.observe = lambda side, q=q: q
        reason = gate.check({"right": HOME})
        if reason is None and clear is None:
            clear = q
        elif reason and "the left arm's" in reason and hit is None:
            hit = q
        if clear is not None and hit is not None:
            break
    assert clear is not None and hit is not None
    gate.observe = lambda side: hit
    assert "the left arm's" in gate.check({"right": HOME})
    gate.observe = lambda side: clear
    assert gate.check({"right": HOME}) is None
    assert gate.coverage["right"]["other_arms"] == ["left"]


def test_replacing_calibration_invalidates_even_a_hold(gate):
    assert gate.check({"right": HOME}) is None
    gate.scene_path.write_text("{}")
    assert "workspace geometry changed" in gate.check({"right": HOME}, {"right": HOME})


def test_live_controller_limits_are_enforced_before_clipping(tmp_path):
    limits = np.r_[HOME - 0.05, HOME + 0.05]
    gate = WorkspaceGate(["right"], load_scene(_scene_file(tmp_path)), joint_limits={"right": limits})
    try:
        assert gate.check({"right": HOME}) is None
        assert "controller and URDF soft bounds" in gate.check({"right": HOME + 0.08})
        target = HOME.copy()
        target[[0, 6]] = [-0.05, 0.05]
        assert gate.check({"right": target}) is None
        target[[0, 6]] = [-0.050005, 0.050005]
        reason = gate.check({"right": target})
        assert reason.startswith("right: outside the joint limits")
        assert "joint 1 = -0.050005000 rad < lower -0.050000000 rad" in reason
        assert "joint 7 = 0.050005000 rad > upper 0.050000000 rad" in reason
    finally:
        gate.close()


def test_hardware_checks_the_move_from_where_the_arm_is_to_the_task_home(rollout, tmp_path):
    """The arm controller makes that move itself; no program target describes it."""
    run = rollout.make(control=("right",), initial_q={"right": PAST})
    run.policy.session = replace(run.policy.session, simulated=False,
                                 workspace_file=str(_scene_file(tmp_path)))
    run.brain.latest = lambda name: (
        Samples(data=np.r_[HOME - 3.0, HOME + 3.0].reshape(1, -1), t_ns=np.zeros(1, np.int64),
                seq=np.zeros(1, np.int64))
        if name.endswith("joint_limits") else _samples(run.brain.q["right"]))
    run.brain.q["right"] = HOME.copy()          # the table lies between here and PAST
    run.start()
    run.join()
    assert isinstance(run.error, PolicyUnavailable)
    assert "from where the arm is to the task home" in str(run.error)
    assert "the table" in str(run.error) and "on the way" in str(run.error)
    assert not run.brain.commands                # the home was never posted


def test_gateway_places_the_static_camera_where_the_calibration_puts_it(tmp_path):
    from dual_flexiv_control.tools import rig_model

    for x in (1.0, 1.25):
        camera = _box([x, 1, 1], 1)["pose"]
        gate = WorkspaceGate(["right"], load_scene(_scene_file(tmp_path, T_base_camera=camera)))
        objects = [g for g in gate.rig.geom_model.geometryObjects if g.name.startswith("static camera#")]
        assert objects
        expected = rig_model.base_in_mount("right") @ np.asarray(camera)
        for g in objects:
            np.testing.assert_allclose(g.placement.homogeneous, expected, atol=1e-9)


def test_an_unusable_calibration_is_an_error_not_a_missing_gate(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{\"side\": \"right\"}", encoding="utf-8")
    with pytest.raises(WorkspaceGateError, match="unusable"):
        load_scene(path)
    with pytest.raises(WorkspaceGateError, match="unusable"):
        load_scene(tmp_path / "absent.json")


class _Gate:
    """Refuses any target whose first right joint is beyond 0.5 rad."""

    def __init__(self):
        self.asked = []

    def check(self, q, previous=None):
        self.asked.append((q, previous))
        return "right: workspace gate: test volume" if q["right"][0] > 0.5 else None


def test_the_gateway_blocks_the_stream_at_the_first_refused_target(gw):  # noqa: F811
    """Later targets are not followed either, even clear ones: with the path
    refused part-way, a target further along it would be a jump through the
    obstacle."""
    gate = _Gate()
    gateway = gw.make(workspace_gate=gate, max_joint_vel=None)
    with gw.client.wait_for_episode(3.0) as episode:
        episode.command(q={"right": HOME + 0.01})
        _until(lambda: gateway.accepted == 1)
        episode.command(q={"right": HOME + 0.6})
        _until(lambda: gateway.blocked is not None)
        episode.command(q={"right": HOME + 0.02})
        _until(lambda: gateway.rejected == 2)
    assert gateway._hello["limits"]["workspace_gate"] is True
    assert gateway.accepted == 1 and gateway.blocked == "right: workspace gate: test volume"
    np.testing.assert_allclose(gateway.newest().q["right"], HOME + 0.01)
    np.testing.assert_allclose(gate.asked[1][1]["right"], HOME + 0.01)   # checked from the last accepted
    assert len(gate.asked) == 2                                          # nothing is asked once blocked


def test_latest_target_shortcut_is_checked_from_the_last_dispatched_target(gw):
    class NarrowPassage:
        def check(self, q, previous):
            if abs(q["right"][0] - previous["right"][0]) > 0.15:
                return "shortcut crosses the obstacle"

    gateway = gw.make(workspace_gate=NarrowPassage(), max_joint_vel=None, max_age_ms=1000)
    with gw.client.wait_for_episode(3.0) as episode:
        episode.command(q={"right": HOME + 0.1})
        episode.command(q={"right": HOME + 0.2})
        _until(lambda: gateway.accepted == 2)
        assert gateway.for_dispatch(-1, {"right": HOME}) is None
        assert gateway.blocked == "shortcut crosses the obstacle"


def _until(condition, timeout_s=3.0):
    import time

    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def test_the_rollout_ends_when_the_gate_refuses_and_the_arm_keeps_the_last_clear_target(
        rollout, tmp_path):  # noqa: F811
    run = rollout.make(num_timesteps=10_000, control=("right",), max_age_ms=1000)
    run.policy.session = replace(run.policy.session,
                                 workspace_file=str(_scene_file(tmp_path)))
    run.start()
    with rollout.client.wait_for_episode(5.0) as episode:
        episode.command(q={"right": HOME + 0.1})
        episode.command(q={"right": SWUNG})
        assert episode.wait(5.0)
        assert episode.end_reason == "stopped" and "workspace_gate" in episode.end_detail
    run.join()
    assert run.error is None
    assert run.loop.stop_reason.startswith("workspace_gate: right: workspace gate:")
    assert "the table" in run.loop.stop_reason
    np.testing.assert_allclose(run.brain.last_q("right"), HOME + 0.1)
    assert run.policy.server_metadata["stream"]["workspace_gate_blocked"]


def test_a_run_does_not_command_an_arm_when_its_gate_cannot_be_built(rollout, tmp_path):  # noqa: F811
    run = rollout.make(control=("right",))
    run.policy.session = replace(run.policy.session, workspace_file=str(tmp_path / "absent.json"))
    run.start()
    run.join()
    assert isinstance(run.error, PolicyUnavailable) and "workspace gate" in str(run.error)
    assert not run.brain.commands or all(
        np.allclose(sp[:7], run.brain.q[side]) for side, sp, _t in run.brain.commands)


@pytest.mark.parametrize("enabled, calibrated", [(False, True), (True, False)])
def test_hardware_requires_a_configured_gate_but_simulation_can_run_without(
        rollout, tmp_path, enabled, calibrated):
    run = rollout.make(control=("right",), workspace_gate=enabled)
    run.policy.session = replace(run.policy.session, simulated=False,
                                 workspace_file=str(_scene_file(tmp_path)) if calibrated else None)
    with pytest.raises(PolicyUnavailable, match="hardware streaming requires"):
        run.policy._workspace_gate(["right"])
    assert run.policy._workspace_gate([]) is None
    run.policy.session = replace(run.policy.session, simulated=True)
    assert run.policy._workspace_gate(["right"]) is None
    rollout.threads.clear()


def test_gateway_without_a_gate_is_unchanged():
    gateway = StreamGateway("/unused", sides=["right"], dof={"right": 7})
    assert gateway.workspace_gate is None and gateway.blocked is None


def test_ordered_recovery_rechecks_the_full_segment_from_the_last_hold(gate):
    """Reject a blocked endpoint, then a clear endpoint across the same obstacle."""
    import time
    from dual_flexiv_control.policy.lookahead import TargetWindow
    from dual_flexiv_control.policy.stream_gateway import SkillGateway

    gateway = SkillGateway("unused", skill="test", continuous=True, sides=["right"],
                           dof={"right": 7}, workspace_gate=gate, max_joint_vel=None,
                           clock=lambda: 1_000_000_000)
    gateway.lookahead = window = TargetWindow(gateway, {"right": HOME}, 100, 3)
    window.start()
    try:
        for epoch, target in enumerate([SWUNG, PAST, HOME]):
            gateway._on_target({"q": {"right": target.tolist()}, "t_ns": gateway._clock(),
                                "order": [epoch, 1]})
            deadline = time.monotonic() + 2
            while True:
                row = gateway.for_dispatch(-1, {"right": HOME})
                if row is not None or window.order[0] > epoch:
                    break
                assert not gateway.blocked and time.monotonic() < deadline
                time.sleep(.001)
            if epoch < 2:
                assert row is None and gateway.accepted == 0
                assert gateway.rejected == epoch + 1 and "table" in gateway.last_reject
                assert ("on the way" if epoch else "at the target") in gateway.last_reject
            else:
                np.testing.assert_array_equal(row.q["right"], HOME)
                window.posted(row)
        assert window.order == (2, 1) and gateway.blocked is None
    finally:
        gateway.close()
