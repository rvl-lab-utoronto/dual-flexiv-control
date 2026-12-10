"""The stream gateway's workspace gate: the control service's own collision check.

A streaming policy proposes targets; these tests pin that what the arm may do
is decided here, outside the program, whatever the program planned with.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from dual_flexiv_control.policy import PolicyUnavailable
from dual_flexiv_control.policy.stream_gateway import StreamGateway
from dual_flexiv_control.policy.workspace_gate import WorkspaceGate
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
    """A calibration whose one keep-out volume sits where the flange is at SWUNG."""
    flange = ArmKinematics().link_poses(SWUNG)["flange"][:3, 3]
    scene = {"side": "right", "T_base_camera": _box([2, 2, 2], 1)["pose"], "table": _box([0.5, 0.0, -1.0], 0.2),
             "obstacles": [_box(flange, 0.2)], "tool_boxes": [], **extra}
    path = tmp_path / "calibration.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(scene), encoding="utf-8")
    return path


@pytest.fixture
def gate(tmp_path):
    made = WorkspaceGate(["right"], load_scene(_scene_file(tmp_path)))
    yield made
    made.close()


def test_a_clear_target_passes_and_a_keep_out_volume_blocks_with_a_plain_reason(gate):
    assert gate.check({"right": HOME}) is None
    reason = gate.check({"right": SWUNG})
    assert reason.startswith("right: workspace gate:") and "keep-out volume 1" in reason
    assert "at the target" in reason
    assert gate.coverage["right"]["self_collision"]


def test_the_line_to_a_sparse_target_is_checked_too(gate):
    """A target on the far side of a keep-out volume is clear itself; the way there is not."""
    assert gate.check({"right": PAST}) is None
    reason = gate.check({"right": PAST}, {"right": HOME})
    assert "keep-out volume 1" in reason and "on the way to the target" in reason


def test_the_mount_and_joint_limits_are_enforced_without_any_calibration_entry(tmp_path):
    scene = load_scene(_scene_file(tmp_path, obstacles=[]))
    gate = WorkspaceGate(["right"], scene)
    try:
        assert gate.coverage["right"]["static_bodies"] > 1       # the table and the mount's boxes
        assert "joint limits" in gate.check({"right": HOME + np.array([0, 0, 0, 0, 0, 0, 9.0])})
    finally:
        gate.close()


def test_the_gripper_boxes_of_the_calibration_are_checked(tmp_path):
    """A box on the flange reaching 0.4 m out touches a volume the bare arm clears."""
    flange = ArmKinematics().link_poses(HOME)
    tip = (flange["flange"] @ np.array([0, 0, 0.35, 1.0]))[:3]
    tool = {"pose": _box([0, 0, 0.2], 1)["pose"], "size": [0.05, 0.05, 0.4]}
    bare = WorkspaceGate(["right"], load_scene(_scene_file(tmp_path / "bare", obstacles=[_box(tip, 0.05)])))
    held = WorkspaceGate(["right"], load_scene(
        _scene_file(tmp_path, obstacles=[_box(tip, 0.05)], tool_boxes=[tool])))
    try:
        assert bare.check({"right": HOME}) is None
        assert "the gripper or wrist camera" in held.check({"right": HOME})
    finally:
        bare.close()
        held.close()


@pytest.mark.parametrize("role", ["finger_sweep", "wrist_mount", None])
@pytest.mark.parametrize("gap, refused", [(-0.010, True), (0.004, True), (0.006, False)])
def test_all_tool_boxes_use_one_table_and_clearance(tmp_path, role, gap, refused):
    flange = ArmKinematics().link_poses(HOME)["flange"]
    tool = {"pose": _box([0, 0, 0.1], 1)["pose"], "size": [0.05, 0.05, 0.2], "role": role}
    tip = (flange @ np.array([0, 0, 0.2, 1.0]))[:3]
    table = flange.copy()
    table[:3, [0, 2]] *= -1
    table[:3, 3] = tip + flange[:3, 2] * (0.05 + gap)
    scene = load_scene(_scene_file(tmp_path, obstacles=[], tool_boxes=[tool],
                                   table={"pose": table.tolist(), "size": [0.3, 0.3, 0.1]}))
    gate = WorkspaceGate(["right"], scene)
    try:
        reason = gate.check({"right": HOME})
        assert (reason is not None) == refused
        assert reason is None or "the gripper or wrist camera and the table" in reason
    finally:
        gate.close()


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
    finally:
        gate.close()


def test_hardware_refuses_a_missing_tool_model(rollout, tmp_path):
    run = rollout.make(control=("right",))
    run.policy.session = replace(run.policy.session, simulated=False, mounted_tool_sides=("right",),
                                 workspace_file=str(_scene_file(tmp_path)))
    limits = {"right": np.r_[HOME - 0.1, HOME + 0.1]}
    with pytest.raises(PolicyUnavailable, match="no collision boxes"):
        run.policy._workspace_gate(["right"], limits)
    rollout.threads.clear()


def test_hardware_checks_the_move_from_where_the_arm_is_to_the_task_home(rollout, tmp_path):
    """The arm controller makes that move itself; no program target describes it."""
    run = rollout.make(control=("right",), initial_q={"right": PAST})
    run.policy.session = replace(run.policy.session, simulated=False,
                                 workspace_file=str(_scene_file(tmp_path)))
    run.brain.latest = lambda name: (
        Samples(data=np.r_[HOME - 3.0, HOME + 3.0].reshape(1, -1), t_ns=np.zeros(1, np.int64),
                seq=np.zeros(1, np.int64))
        if name.endswith("joint_limits") else _samples(run.brain.q["right"]))
    run.brain.q["right"] = HOME.copy()          # the keep-out volume lies between here and PAST
    run.start()
    run.join()
    assert isinstance(run.error, PolicyUnavailable)
    assert "from where the arm is to the task home" in str(run.error)
    assert "keep-out volume 1" in str(run.error) and "on the way" in str(run.error)
    assert not run.brain.commands                # the home was never posted


def test_gateway_places_the_camera_where_the_viewer_draws_its_collision_envelope(tmp_path):
    from dual_flexiv_control.tools import rig_model

    poses = []
    for x in (1.0, 1.25):
        camera = _box([x, 1, 1], 1)["pose"]
        scene = load_scene(_scene_file(tmp_path, T_base_camera=camera))
        viewer_boxes = rig_model.calibrated_mount_boxes(("right", camera))
        gate = WorkspaceGate(["right"], scene)
        try:
            world = gate._worlds["right"]
            gate_boxes = {spec["name"]: spec for spec in world._obstacle_specs.values()}
            for name, _, pose, size in viewer_boxes:
                np.testing.assert_allclose(rig_model.base_in_mount("right") @ gate_boxes[name]["pose"],
                                           pose, atol=1e-9)
                np.testing.assert_allclose(gate_boxes[name]["size"], size)
            poses.append(np.asarray(gate_boxes["static_camera"]["pose"])[:3, 3])
        finally:
            gate.close()
    np.testing.assert_allclose(poses[1] - poses[0], [0.25, 0, 0], atol=1e-9)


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
    assert "keep-out volume 1" in run.loop.stop_reason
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
