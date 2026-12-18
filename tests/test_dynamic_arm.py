"""Exercise the Python arm, synthetic rig and native handoff with no hardware."""

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import subprocess
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock
import uuid

import numpy as np
import pytest

from dual_flexiv_control.configs import ArmCfg, ControlCfg, JointImpedanceCfg, RuntimeCfg
from dual_flexiv_control.configs import compliant_coeffs
from dual_flexiv_control.control import CommandKind, ControlCommand, control_specs
from dual_flexiv_control.control.dynamic import FORCE, JOINT, controller_specs, encode_request, validate_profile
from dual_flexiv_control.interfaces.flexiv.dynamic import ControllerStopped, DynamicArm
from dual_flexiv_control.interfaces.flexiv.interface import FlexivInterface
from dual_flexiv_control.interfaces.flexiv.native_rt import controller_args, require_dynamic_controller
from dual_flexiv_control.interfaces.flexiv.source import FakeFlexivSource, FlexivSource, SafetyHalt
from dual_flexiv_control.streams.registry import StreamRegistry
from dual_flexiv_control.streams.stream import StreamReader, StreamWriter


def _ctrl():
    return ControlCfg(
        kind="qpos", mode="NRT_JOINT_IMPEDANCE", send_fn="SendJointPosition",
        command={"q_d": 7, "dq_d": 7}, streamed=["q_d", "dq_d"],
        joint_impedance=JointImpedanceCfg(K_q_fraction=1.0, Z_q=[0.8] * 7),
    )


def _request(revision, mode, **kwargs):
    return encode_request(revision, validate_profile(dict(mode=mode, **kwargs)))


def test_synthetic_arm_attaches_and_acknowledges_actual_controller_streams(tmp_path):
    ctrl = _ctrl()
    arm = ArmCfg(serial="fake", control=ctrl, control_enabled=True, streams={})
    runtime = RuntimeCfg(sim=True, phase="eval", runtime_dir=str(tmp_path))
    run = uuid.uuid4().hex
    node = FlexivInterface("left", arm, runtime, run)
    node._source = FakeFlexivSource("fake")
    node._source.open()
    registry = StreamRegistry(tmp_path, run, sub="control")
    specs = {
        **controller_specs("left", arm.rate_hz),
        **control_specs("left", ctrl),
    }
    with ExitStack() as stack:
        writers = {}
        for key, spec in specs.items():
            writer = writers[key] = StreamWriter.create(spec, run, registry)
            stack.callback(writer.unlink)
            stack.callback(writer.close)
        response = StreamReader.attach(registry.get("cmd/left/controller_applied"))
        stack.callback(response.close)
        writers["setpoint"].write(np.zeros(14))
        stages = iter([
            None,
            _request(1, FORCE),
            _request(1, FORCE, wrench=[0, 0, 2, 0, 0, 0]),
            _request(2, JOINT, stiffness_scale=0.5),
        ])
        commands = []

        def tick(_):
            if node._source.last_command:
                commands.append(node._source.last_command)
            try:
                request = next(stages)
            except StopIteration:
                writers["command"].write(ControlCommand(CommandKind.STOP).encode(8))
            else:
                if request is not None:
                    writers["controller"].write(request)
            return node._source.read()

        node._write_telemetry = tick
        node._control_session(threading.Event(), compliant_coeffs(), phase="eval")
        assert [kind for kind, _ in commands] == ["qpos", "force", "force", "qpos"]
        rows = response.last(10)
        assert rows.data[:, 0].tolist() == [1, 1, 1, 2]
        assert rows.data[:, 24].tolist() == [0, 2, 0, 0]
        np.testing.assert_allclose(rows.data[0, 28:], [0.5, 0, 0.4, 1, 0, 0, 0])
        np.testing.assert_allclose(rows.data[-1, 2:9], 0.5)
        assert np.all(np.diff(rows.t_ns) > 0)


@pytest.fixture
def arm():
    pytest.importorskip("flexivrdk")
    ctrl = _ctrl()
    source = FlexivSource("stub")
    source._joint_q_min = np.full(7, -3.0)
    source._joint_q_max = np.full(7, 3.0)
    robot = source._robot = Mock()
    robot.info.return_value.K_x_nom = [2100] * 3 + [210] * 3
    robot.info.return_value.K_q_nom = [900] * 7
    robot.fault.return_value = False
    robot.states.return_value = SimpleNamespace(
        tcp_pose=[0, 0, 0, 1, 0, 0, 0], q=[0.01] * 7,
    )
    coeffs = compliant_coeffs()
    source._apply_coeffs(ctrl, coeffs)
    robot.reset_mock()
    requests, applied, setpoints = Mock(), Mock(), Mock()
    applied.rows = []
    applied.append.side_effect = lambda row, _: applied.rows.append(row.copy())
    setpoints.latest.return_value = SimpleNamespace(n=1, newest=np.ones(14), newest_t_ns=0)
    controller = DynamicArm(source, ctrl, coeffs, requests, applied, setpoints, Mock(return_value=False))

    def post(row):
        stamp = time.monotonic_ns()
        requests.latest.return_value = SimpleNamespace(n=1, newest=row, newest_t_ns=stamp)
        setpoints.latest.return_value.newest_t_ns = stamp
        return controller.send({"q_d": np.ones(7)}, source.read(), 0.005)

    return controller, robot, post


def test_arm_switches_tunes_and_holds_after_reentry(arm):
    c, robot, post = arm
    post(_request(1, JOINT, stiffness_scale=0.5))
    robot.SetJointImpedance.assert_called_once_with([150.0] * 7, [0.8] * 7)
    post(_request(2, JOINT, damping_ratio=0.6))
    robot.SetJointImpedance.assert_called_with([300.0] * 7, [0.6] * 7)
    robot.SwitchMode.assert_not_called()
    assert post(_request(3, FORCE)) is None
    robot.Stop.assert_called_once()
    robot.SetPassiveForceControl.assert_called_once_with(False)
    robot.SetForceControlAxis.assert_called_once_with([False, False, True] + [False] * 3, [0.02] * 3)
    assert robot.SendCartesianMotionForce.call_args.args[3:] == (0.02, 0.2, 0.2, 1.0)
    post(_request(3, FORCE, wrench=[0, 0, 1, 0, 0, 0]))
    robot.states.return_value.tcp_pose[0] = 0.01
    post(_request(4, FORCE, damping_ratio=0.5))
    assert c.applied.rows[-1][28] == 0  # no travel-budget reset
    assert c.applied.rows[-2][24] == 0  # previous load released before tuning
    robot.SetCartesianImpedance.assert_called_with([2000.0] * 3 + [200.0] * 3, [0.5] * 6)
    assert robot.SwitchMode.call_count == 1
    np.testing.assert_allclose(post(_request(5, JOINT)), 0.01)
    np.testing.assert_allclose(
        robot.SendJointPosition.call_args.args, [[0.01] * 7, [0.0] * 7, [1.5] * 7, [2.0] * 7]
    )
    assert robot.SwitchMode.call_count == 2
    robot.ExecutePrimitive.assert_not_called()
    np.testing.assert_allclose(c.applied.rows[-1][2:9], 300)


@pytest.mark.parametrize("bad", [
    _request(3, FORCE), _request(1, JOINT), _request(1, FORCE, damping_ratio=0.3),
    _request(2, FORCE, wrench=[0, 0, 1, 0, 0, 0]), np.full(28, np.nan),
])
def test_invalid_request_never_sent_or_acknowledged(arm, bad):
    c, robot, post = arm
    post(_request(1, FORCE))
    with pytest.raises(SafetyHalt):
        post(bad)
    assert robot.SendCartesianMotionForce.call_count == len(c.applied.rows) == 1


@pytest.mark.parametrize("change", ["travel", "rotation", "stale", "wrench"])
def test_force_motion_and_freshness_checks(arm, change):
    c, robot, post = arm
    post(_request(1, FORCE))
    if change == "travel":
        robot.states.return_value.tcp_pose[2] = 0.031
    elif change == "rotation":
        robot.states.return_value.tcp_pose[3:] = [0, 1, 0, 0]
    elif change == "stale":
        c.max_age_ns = -1
    else:
        c.coeffs.max_contact_wrench[2] = 0.5
    with pytest.raises(SafetyHalt):
        post(_request(1, FORCE, wrench=[0, 0, 1, 0, 0, 0]))
    assert len(c.applied.rows) == robot.SendCartesianMotionForce.call_count == 1


def test_stop_during_switch_has_no_ack_or_motion(arm):
    c, robot, post = arm
    c.stopped.return_value = True
    with pytest.raises(ControllerStopped):
        post(_request(1, FORCE))
    robot.SendCartesianMotionForce.assert_not_called()
    assert not c.applied.rows


def test_native_controller_dynamic_args_and_protocol(monkeypatch):
    arm = ArmCfg(serial="stub", control=_ctrl())
    args = controller_args(
        Path("/stub"), side="left", arm=arm, control=arm.control, coeffs=compliant_coeffs(),
        setpoint_shm="setpoint", command_shm="cmd", telemetry_shm=defaultdict(lambda: "signal"),
        gripper_shm=None, controller_shm="request", controller_applied_shm="applied",
    )
    params = dict(zip(args[1::2], args[2::2], strict=True))
    assert params["--controller-shm"] == "request"
    assert params["--controller-applied-shm"] == "applied"
    assert params["--max-contact-wrench"] == "40.0,40.0,40.0,12.0,12.0,12.0"
    probe = Mock(return_value=SimpleNamespace(stdout=b"dfc-dynamic-controller-v1\n"))
    monkeypatch.setattr(subprocess, "run", probe)
    require_dynamic_controller(Path("/stub"))
    assert probe.call_args.args == (["/stub", "--controller-protocol"],)
    probe.return_value.stdout = b"unknown"
    with pytest.raises(RuntimeError):
        require_dynamic_controller(Path("/stub"))
