"""Per-arm Go home: daemon validation, calibrated planning and execution, and the dashboard request."""

from __future__ import annotations

import json
import multiprocessing as mp
import queue
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dual_flexiv_control import session as session_mod
from dual_flexiv_control.configs import ControlCfg, ControlCoeffsCfg, JointImpedanceCfg
from dual_flexiv_control.interfaces.flexiv import home
from dual_flexiv_control.interfaces.flexiv.home import HomeCommand
from dual_flexiv_control.interfaces.flexiv.interface import FlexivInterface
from dual_flexiv_control.interfaces.flexiv.source import FakeFlexivSource, FlexivSource, SafetyHalt
from dual_flexiv_control.session import SessionDaemon
from dual_flexiv_control.tools.kinematics import KinematicsError
from dual_flexiv_control.tools.planning import PlanningError

HOME = [0.0, -0.7, 0.0, 1.5, 0.0, 0.6, 0.0]
UPPER = np.array([2.7925, 2.2689, 2.9670, 2.6878, 2.9670, 4.5378, 2.9670567513])
LOWER = np.array([-2.7925, -2.2689, -2.9670, -1.8675, -2.9670, -1.3963, -2.9670567513])


def _daemon(monkeypatch, *, start_qpos=None, run=None, down=(), in_control=()):
    daemon = SessionDaemon.__new__(SessionDaemon)
    daemon.config = SimpleNamespace(arms={
        "left": SimpleNamespace(name="Lefty", dof=7, control_enabled=True, control=ControlCfg(kind="qpos")),
        "right": SimpleNamespace(name="Righty", dof=7, control_enabled=True, control=ControlCfg(kind="qpos")),
    })
    daemon.overrides = []
    daemon.run, daemon.pending = run, None
    daemon.state = SimpleNamespace(message=None, workspace_file="rig.json", state="viewing")
    daemon.session_qs = {"left": queue.Queue(), "right": queue.Queue()}
    daemon._arms_still_in_control = lambda: list(in_control)
    daemon._down_sides = lambda: set(down)
    samples = {"left/q": np.array(HOME), "left/joint_limits": np.concatenate([LOWER, UPPER]),
               "right/q": np.array(HOME), "left/status": np.array([1., 0., 0., 1., 1.])}
    daemon._arm_sample = lambda name, **kwargs: samples.get(name)
    composed = SimpleNamespace(arms=daemon.config.arms, task=SimpleNamespace(
        eval=SimpleNamespace(coeffs=ControlCoeffsCfg()),
        collection=SimpleNamespace(start_qpos={"left": HOME} if start_qpos is None else start_qpos),
    ))
    monkeypatch.setattr(session_mod, "run_overrides", lambda *args: ["task=replug"])
    monkeypatch.setattr(session_mod, "compose_config", lambda overrides: composed)
    return daemon


def test_daemon_queues_the_task_home_for_an_idle_arm(monkeypatch):
    daemon = _daemon(monkeypatch)
    daemon._handle_move_home({"cmd": "move_home", "side": "left", "task": "replug"})
    command = daemon.session_qs["left"].get_nowait()
    assert isinstance(command, HomeCommand)
    assert command.q == tuple(HOME) and command.task == "replug"
    assert command.workspace_file == "rig.json" and command.other_sides == ("right",)
    assert daemon.state.state == "moving_home" and "Planning" in daemon.state.message
    with command.channel:
        for kind in ("start", "switch", "move_home", "zero_ft_sensors", "gripper", "reconnect_arm"):
            daemon._dispatch_command(kind, {})
            assert "Wait" in daemon.state.message
        assert all(q.empty() for q in daemon.session_qs.values())
        command.channel.send((False, "moving to home"))
        assert daemon._tend_home() and daemon.state.state == "moving_home"
        daemon._dispatch_command("stop", {})
        assert command.channel.recv() == "stop"
        command.channel.send((True, "left home stopped"))
        assert daemon._tend_home() and daemon.state.state == "viewing"
        assert daemon.state.message == "left home stopped" and daemon._home is None


def test_daemon_refuses_home_when_it_cannot_run(monkeypatch):
    cases = [
        ({"run": object()}, {"side": "left", "task": "replug"}, "during a run"),
        ({"down": {"left"}}, {"side": "left", "task": "replug"}, "is down"),
        ({"in_control": {"left"}}, {"side": "left", "task": "replug"}, "winding down"),
        ({"in_control": {"right"}}, {"side": "left", "task": "replug"}, "winding down"),
        ({"down": {"right"}}, {"side": "left", "task": "replug"}, "is down"),
        ({}, {"side": "left", "task": ""}, "select a task"),
        ({}, {"side": "middle", "task": "replug"}, "unknown arm side"),
        ({}, {"side": "right", "task": "replug"}, "no collection.start_qpos.right"),
        ({"start_qpos": {"left": HOME[:6]}}, {"side": "left", "task": "replug"}, "7 finite"),
    ]
    for kwargs, cmd, expected in cases:
        daemon = _daemon(monkeypatch, **kwargs)
        daemon._handle_move_home({"cmd": "move_home", **cmd})
        assert expected in daemon.state.message, (cmd, daemon.state.message)
        assert all(q.empty() for q in daemon.session_qs.values())


def test_right_home_queues_long_j7_turn(monkeypatch):
    target = [*HOME[:6], -1.07569933]
    daemon = _daemon(monkeypatch, start_qpos={"right": target})
    samples = {"right/q": np.array([*HOME[:6], 2.252087]),
               "right/joint_limits": np.concatenate([LOWER, UPPER]),
               "left/q": np.array(HOME), "right/status": np.array([1., 0., 0., 1., 1.])}
    daemon._arm_sample = lambda name, **kwargs: samples.get(name)
    daemon._handle_move_home({"cmd": "move_home", "side": "right", "task": "jenga_reset"})
    command = daemon.session_qs["right"].get_nowait()
    with daemon._home, command.channel:
        assert command.q == tuple(target)


@pytest.mark.parametrize("source_type", [FlexivSource, FakeFlexivSource])
@pytest.mark.parametrize(("start_j7", "goal_j7", "reason"), [
    (2.252087, -1.07569933, "joint 7"),
    (2.96, 2.97, "joint 7"),
    (0., 0.06, "L-inf joint error"),
])
def test_planned_command_rejected_before_send(monkeypatch, source_type, start_j7, goal_j7, reason):
    src = source_type("test")
    start = np.array([*HOME[:6], start_j7])
    _node(monkeypatch, src, start)
    with pytest.raises(SafetyHalt, match=reason):
        src.send_control(ControlCfg(kind="qpos"), ControlCoeffsCfg(),
                         {"q_d": [*HOME[:6], goal_j7]}, SimpleNamespace(q=start),
                         0.01, planned=True, tolerance=0.05)
    if isinstance(src, FlexivSource):
        src._robot.SendJointPosition.assert_not_called()
    else:
        np.testing.assert_array_equal(src._tracked_q, start)


def test_home_rejects_out_of_bounds_or_missing_positions(monkeypatch):
    target = [*HOME[:6], 3.0]
    daemon = _daemon(monkeypatch, start_qpos={"right": target})
    samples = {"right/q": np.array([*HOME[:6], 2.9660367966]),
               "right/joint_limits": np.concatenate([LOWER, UPPER])}
    daemon._arm_sample = lambda name, **kwargs: samples.get(name)
    cmd = {"cmd": "move_home", "side": "right", "task": "jenga_reset"}
    daemon._handle_move_home(cmd)
    assert "right home refused" in daemon.state.message
    assert "joint 7" in daemon.state.message and "2.9670568" in daemon.state.message
    assert daemon.session_qs["right"].empty()
    del samples["right/q"]
    daemon._handle_move_home(cmd)
    assert "unavailable" in daemon.state.message and daemon.session_qs["right"].empty()


@pytest.fixture
def workspace(tmp_path):
    from test_jenga_stack_policy import CALIBRATION

    path = tmp_path / "rig.json"
    path.write_text(json.dumps({**CALIBRATION, "wrist_cameras": {"wrist_left": {}, "wrist_right": {}}}))
    return str(path)


REST = np.array([0., 0., 0., np.pi / 2, 0., 0., 0.])


def _command(workspace, goal=REST, *, others=()):
    parent, worker = mp.Pipe()
    return parent, HomeCommand(
        q=tuple(goal), task="test", workspace_file=workspace, other_sides=others,
        control=ControlCfg(kind="qpos", mode="NRT_JOINT_IMPEDANCE",
                           joint_impedance=JointImpedanceCfg(K_q_fraction=0.4, Z_q=[0.8] * 7)),
        coeffs=ControlCoeffsCfg(), channel=worker, issued=time.monotonic(),
    )


def test_home_uses_controller_and_urdf_bounds_and_retreats_from_a_stop(workspace):
    # Controller tighter at J1, URDF tighter at J3. J7 starts near its live stop.
    bounds = np.concatenate([LOWER, UPPER])
    bounds[7], bounds[9] = 1.1, 3.2
    start = REST.copy()
    start[-1] = UPPER[-1] - 0.001
    goal = REST.copy()
    goal[-1] = -1.07569933
    parent, command = _command(workspace, goal)
    with parent, command.channel:
        rows, model = home.plan_home("right", command, {"right": start}, bounds, 0.01)
        np.testing.assert_array_equal(rows[[0, -1]], [start, goal])
        assert np.all(np.diff(rows[:, -1]) <= 0)
        assert model.upper[0] == pytest.approx(1.1)
        assert model.upper[2] == pytest.approx(2.9671)
        assert model.upper[-1] == UPPER[-1]
        assert np.all(rows >= model.lower) and np.all(rows <= model.upper)
        with pytest.raises(PlanningError, match="joint limit margin at joint 1"):
            home.plan_home("right", replace(command, q=(1.099, *REST[1:])), {"right": REST}, bounds, 0.01)
        with pytest.raises(KinematicsError, match="URDF joint limits"):
            home.plan_home("right", replace(command, q=(0., 0., 3.1, *REST[3:])), {"right": REST}, bounds, 0.01)
        with pytest.raises(PlanningError, match="measured start"):
            home.plan_home("right", command, {"right": np.array([1.15, *REST[1:]])}, bounds, 0.01)


def _node(monkeypatch, source, start):
    # Run a complete worker command without real time delays or a robot connection.
    monkeypatch.setattr(home.RateLimiter, "sleep", lambda self: None)
    source._joint_q_min, source._joint_q_max = LOWER.copy(), UPPER.copy()
    source.enter_control = Mock()
    source.ensure_tool = Mock()
    source._bootstrap_movej = Mock(side_effect=AssertionError("home must never call MoveJ"))
    source.stop = Mock()
    if isinstance(source, FakeFlexivSource):
        source._ctrl, source._tracked_q = True, start.copy()
    else:
        robot = source._robot = Mock()
        robot.fault.return_value = False
        robot.info.return_value.K_q_nom = [10.] * 7
        robot.states.return_value = SimpleNamespace(q=start.tolist(), dq=np.zeros(7))
        robot.SendJointPosition.side_effect = lambda q, *_: setattr(robot.states.return_value, "q", q)
    source.send_control = Mock(wraps=source.send_control)
    node = FlexivInterface.__new__(FlexivInterface)
    node.name, node.side, node._source = "flexiv:right", "right", source
    node._writers = {}
    node.runtime_dir, node.run_id = "/tmp", "test"
    node.arm = SimpleNamespace(tool_name="gripper_tool", rate_hz=100.)
    def telemetry(t_ns):
        rs = source.read()
        rs.timestamp = (0, t_ns)
        return rs

    node._write_telemetry = telemetry
    return node


@pytest.mark.parametrize("source_type", [FlexivSource, FakeFlexivSource])
def test_worker_streams_every_planned_sample_and_always_stops(monkeypatch, workspace, source_type):
    start = REST.copy()
    # A straight move passes the J6 singularity. Following only the last
    # waypoint would miss the planner's motion of other joints.
    start[5] = 2.25
    src = source_type("test")
    node = _node(monkeypatch, src, start)
    parent, command = _command(workspace)
    original = home.plan_home
    recorded = []

    def capture(*args):
        result = original(*args)
        recorded.extend(result[0])
        return result

    monkeypatch.setattr(home, "plan_home", capture)
    node._run_home_command(threading.Event(), command)
    with parent:
        assert parent.recv()[0] is False
        assert parent.recv() == (True, "right home reached")
    sent = np.array([call.args[2]["q_d"] for call in src.send_control.call_args_list])
    assert np.max(np.abs(sent[:, :5])) > 0.01
    np.testing.assert_array_equal(sent, recorded)
    np.testing.assert_array_equal(sent[-1], REST)
    if isinstance(src, FlexivSource):
        np.testing.assert_allclose([call.args[0] for call in src._robot.SendJointPosition.call_args_list],
                                   sent, atol=1e-12)
        src._robot.ExecutePrimitive.assert_not_called()
    src._bootstrap_movej.assert_not_called()
    src.ensure_tool.assert_called_once_with("gripper_tool")
    src.stop.assert_called_once()
    assert not node._control_active


@pytest.mark.parametrize(("problem", "message"), [
    ("singular", "singularity"), ("changed", "changed during planning"),
    ("outside", "joint 7"), ("scene", "No such file"), ("peer", "joint positions unavailable"),
    ("expired", "expired"), ("stop", "stopped"), ("limits", "changed during planning"),
    ("stale", "stale robot states"), ("fault", "robot fault before home"),
    ("moving", "arm must be stationary"), ("search", "joint planning timed out"),
])
def test_worker_rechecks_before_motion_and_never_falls_back(monkeypatch, workspace, problem, message):
    src = FlexivSource("test")
    start = REST.copy()
    start[0] += 0.03
    goal = REST.copy()
    if problem == "search":
        from dual_flexiv_control.tools.planning import JointPlanner
        start[5] = 2.25
        monkeypatch.setattr(JointPlanner, "_detour", Mock(side_effect=PlanningError("joint planning timed out")))
    if problem == "singular":
        start[:] = 0
    if problem == "outside":
        goal[-1] = 3.0
    node = _node(monkeypatch, src, start)
    parent, command = _command(workspace, goal)
    if problem == "changed":
        first = True

        def telemetry(t_ns):
            nonlocal first
            q = start if first else REST
            first = False
            return SimpleNamespace(q=q, timestamp=(0, t_ns), dq=np.zeros(7))

        node._write_telemetry = telemetry
    if problem == "stale":
        node._write_telemetry = lambda _: SimpleNamespace(q=start, timestamp=(1, 2))
    if problem == "fault":
        src._robot.fault.return_value = True
    if problem == "moving":
        src._robot.states.return_value.dq[0] = 0.1
    if problem == "limits":
        limits = src.joint_limits()
        src.joint_limits = Mock(side_effect=[limits, limits + 0.001])
    if problem == "scene":
        command = replace(command, workspace_file=workspace + ".missing")
    if problem == "peer":
        command = replace(command, other_sides=("left",))
    if problem == "stop":
        parent.send("stop")
    if problem == "expired":
        command = replace(command, issued=command.issued - 10)
    node._run_home_command(threading.Event(), command)
    with parent:
        done, result = parent.recv()
        assert done and message in result
    src._robot.SwitchMode.assert_not_called()
    src.send_control.assert_not_called()
    src._bootstrap_movej.assert_not_called()
    src.stop.assert_called_once()
    assert not node._control_active


@pytest.mark.parametrize(("drift", "message"), [
    (0.01, "changed while entering control"), (0.02, "outside joint limits"),
])
def test_rechecks_after_switch_before_first_target(monkeypatch, workspace, drift, message):
    start = REST.copy()
    start[0] = UPPER[0] - 0.015
    goal = start.copy()
    goal[0] -= 0.03
    src = FlexivSource("test")
    node = _node(monkeypatch, src, start)
    parent, command = _command(workspace, goal)

    def drift_on_switch(_):
        src._robot.states.return_value.q[0] += drift

    src._robot.SwitchMode.side_effect = drift_on_switch
    node._run_home_command(threading.Event(), command)
    with parent:
        assert parent.recv()[0] is False
        done, result = parent.recv()
        assert done and message in result
    src.send_control.assert_not_called()
    src.stop.assert_called_once()


@pytest.mark.parametrize("event", ["stop", "peer", "stale", "tracking", "fault"])
def test_abort_while_streaming_stops_before_another_target(monkeypatch, workspace, event):
    start = REST.copy()
    start[0] = 0.04
    src = FlexivSource("test")
    node = _node(monkeypatch, src, start)
    parent, command = _command(workspace, others=("left",))
    peer = Mock()
    peer_q = REST.copy()
    age = 0
    peer.latest.side_effect = lambda: SimpleNamespace(
        n=1, newest_t_ns=time.monotonic_ns() - age, newest=peer_q.copy(),
    )
    monkeypatch.setattr(home.StreamReader, "attach", lambda entry: peer)
    monkeypatch.setattr(session_mod.StreamRegistry, "get", lambda self, name: name)

    def interrupt(q, *_):
        nonlocal age
        if event == "stop":
            parent.send("stop")
        if event == "peer":
            peer_q[2] += 0.05
        if event == "stale":
            age = 1_000_000_000
        if event == "tracking":
            src._robot.states.return_value.q[1] += 0.2
        if event == "fault":
            src._robot.fault.return_value = True

    src._robot.SendJointPosition.side_effect = interrupt
    node._run_home_command(threading.Event(), command)
    with parent:
        assert parent.recv()[0] is False
        done, result = parent.recv()
        assert done and ("stopped" if event == "stop" else "failed") in result
    src._robot.SendJointPosition.assert_called_once()
    src.stop.assert_called_once()
    peer.close.assert_called_once()
    assert not node._control_active


def test_dashboard_sends_one_move_home_command():
    from dual_flexiv_control.dashboard.session import SessionManager

    manager = SessionManager.__new__(SessionManager)
    sent = []
    manager.send = lambda cmd: sent.append(cmd) or True
    assert manager.move_home("left", "replug")
    assert sent == [{"cmd": "move_home", "side": "left", "task": "replug"}]


@pytest.mark.slow
def test_real_session_queues_and_two_simulated_arms(tmp_path, workspace):
    """Exercise the process boundary, both telemetry streams and a timed move."""
    overrides = ["rig=bimanual", "runtime.sim=true", f"runtime.runtime_dir={tmp_path}",
                 f"depth.static.calibration_file={workspace}"]
    cfg = session_mod.compose_config(overrides)
    assert cfg.runtime.sim
    daemon = SessionDaemon(cfg, overrides)
    # Only the two simulated arm processes are needed once the session has
    # resolved the calibration file.
    cfg.cameras, cfg.depth, cfg.factr.servers = {}, {}, {}
    try:
        daemon.start_hardware()
        deadline = time.monotonic() + 25
        while True:
            # Choose a well-conditioned, bent-elbow phase of the idle wave.
            start = daemon._arm_sample("right/q", max_age_s=0.25)
            if (start is not None and start[3] > 0.40
                    and daemon._arm_sample("left/q", max_age_s=0.25) is not None):
                break
            assert time.monotonic() < deadline
            time.sleep(0.02)
        daemon._dispatch_command("move_home", {"side": "right", "task": "default"})
        assert daemon.state.state == "moving_home", daemon.state.message
        deadline = time.monotonic() + 30
        while daemon.state.state == "moving_home":
            assert time.monotonic() < deadline, daemon.state.message
            daemon._tend_home()
            time.sleep(0.02)
        assert daemon.state.state == "viewing" and daemon.state.message == "right home reached"
        assert daemon.run is None and daemon.state.run_seq == 0 and not daemon._sim_home.is_set()
    finally:
        daemon._teardown()


def _trailing(src, fraction):
    """The arm closes this fraction of the gap to its target each tick, as a soft joint impedance does."""
    state = src._robot.states.return_value
    leads = []

    def follow(q, *_):
        measured = np.asarray(state.q, dtype=float)
        leads.append(float(np.max(np.abs(np.asarray(q) - measured))))
        moved = measured + fraction * (np.asarray(q) - measured)
        state.dq = (moved - measured) * 100.          # _node runs the arm at 100 Hz
        state.q = moved.tolist()

    src._robot.SendJointPosition.side_effect = follow
    return leads


@pytest.mark.parametrize("paced", [False, True])
def test_plan_waits_for_an_arm_that_trails_its_target(monkeypatch, workspace, paced):
    # 0.2 s behind a moving target, as measured on the rig: at the planned 0.3 rad/s that is 0.06 rad.
    start = REST.copy()
    start[1] = -0.6
    src = FlexivSource("test")
    node = _node(monkeypatch, src, start)
    leads = _trailing(src, 0.05)
    if not paced:
        monkeypatch.setattr(home, "_PACE_RAD", np.inf)       # every sample on its tick, as before
    parent, command = _command(workspace)
    node._run_home_command(threading.Event(), command)
    with parent:
        assert parent.recv()[0] is False
        done, result = parent.recv()
    if not paced:
        assert done and "L-inf joint error" in result        # what the rig reported
    else:
        assert (done, result) == (True, "right home reached")
        assert max(leads) <= home._PACE_RAD + 0.01 < home._TRACKING_RAD
        np.testing.assert_allclose(src._robot.states.return_value.q, REST, atol=home._SETTLE_RAD)
    src.stop.assert_called_once()


def test_an_arm_that_stops_following_ends_the_home(monkeypatch, workspace):
    start = REST.copy()
    start[1] = -0.6
    src = FlexivSource("test")
    node = _node(monkeypatch, src, start)
    leads = _trailing(src, 0.0)                              # held in place: it never moves
    monkeypatch.setattr(home, "_STALL_S", 0.2)
    parent, command = _command(workspace)
    node._run_home_command(threading.Event(), command)
    with parent:
        assert parent.recv()[0] is False
        done, result = parent.recv()
    assert done and "stopped following the planned home" in result
    assert max(leads) <= home._PACE_RAD + 0.01 < home._TRACKING_RAD
    src.stop.assert_called_once()
