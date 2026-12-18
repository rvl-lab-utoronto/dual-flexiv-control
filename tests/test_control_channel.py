"""Tests for the brain→arm control channel: specs, packing, mailbox, command cursor,
and an in-process brain→fake-arm setpoint round-trip."""

from __future__ import annotations

import numpy as np
import pytest
from hydra import compose
from hydra import initialize_config_module
from omegaconf import OmegaConf

from dual_flexiv_control.configs import ControlCoeffsCfg
from dual_flexiv_control.configs import register_configs
from dual_flexiv_control.control import COMMAND
from dual_flexiv_control.control import SETPOINT
from dual_flexiv_control.control import CommandCursor
from dual_flexiv_control.control import CommandKind
from dual_flexiv_control.control import ControlCommand
from dual_flexiv_control.control import control_channel_name
from dual_flexiv_control.control import control_specs
from dual_flexiv_control.control import gripper_channel_name
from dual_flexiv_control.control import gripper_spec
from dual_flexiv_control.control import pack_streamed
from dual_flexiv_control.control import setpoint_dim
from dual_flexiv_control.control import slice_streamed
from dual_flexiv_control.streams.registry import StreamRegistry
from dual_flexiv_control.streams.stream import StreamReader
from dual_flexiv_control.streams.stream import StreamWriter


def _ctrl(kind: str):
    register_configs()
    with initialize_config_module(config_module="dual_flexiv_control.conf", version_base=None):
        cfg = compose(config_name="config", overrides=[f"control@policy.control={kind}"])
    return OmegaConf.to_object(cfg).policy.control


@pytest.mark.parametrize(
    "kind,expected",
    [("qpos", 14), ("delta_qpos", 14), ("end_effector", 13), ("eef_vel", 6), ("force", 13)],
)
def test_setpoint_dim_per_kind(kind, expected):
    assert setpoint_dim(_ctrl(kind)) == expected


def test_pack_slice_round_trip():
    ctrl = _ctrl("qpos")
    q = np.arange(7.0)
    dq = np.arange(7.0) + 100
    v = pack_streamed(ctrl, {"q_d": q, "dq_d": dq})
    assert v.shape == (14,)
    fields = slice_streamed(ctrl, v)
    np.testing.assert_allclose(fields["q_d"], q)
    np.testing.assert_allclose(fields["dq_d"], dq)


@pytest.mark.parametrize(
    "kind,field,dim",
    [("qpos", "q_d", 7), ("delta_qpos", "delta_q_d", 7), ("end_effector", "pose_d", 7),
     ("eef_vel", "twist_d", 6), ("force", "wrench_d", 6)],
)
def test_action_field_and_dim_per_kind(kind, field, dim):
    from dual_flexiv_control.control import action_dim
    from dual_flexiv_control.control import action_field

    ctrl = _ctrl(kind)
    assert action_field(ctrl) == field
    assert action_dim(ctrl) == dim


@pytest.mark.parametrize("kind", ["qpos", "end_effector", "eef_vel"])
def test_pack_action_fills_primary_and_zeros_feedforward(kind):
    """A policy's primary field lands in the setpoint; feedforward fields are zeroed."""
    from dual_flexiv_control.control import action_dim
    from dual_flexiv_control.control import action_field
    from dual_flexiv_control.control import pack_action

    ctrl = _ctrl(kind)
    primary = np.arange(1.0, action_dim(ctrl) + 1.0)
    setpoint = pack_action(ctrl, primary)
    assert setpoint.shape == (setpoint_dim(ctrl),)
    fields = slice_streamed(ctrl, setpoint)
    np.testing.assert_allclose(fields[action_field(ctrl)], primary)
    for f, vec in fields.items():
        if f != action_field(ctrl):
            np.testing.assert_allclose(vec, 0.0)  # non-primary streamed fields zeroed


def test_pack_delta_qpos_carries_absolute_target_with_zero_velocity_feedforward():
    from dual_flexiv_control.control import action_hold_fields
    from dual_flexiv_control.control import pack_action

    ctrl = _ctrl("delta_qpos")
    q = np.arange(7.0)
    delta_q = np.arange(1.0, 8.0)
    assert action_hold_fields(ctrl) == ["q_d"]
    fields = slice_streamed(ctrl, pack_action(ctrl, delta_q, held={"q_d": q}))
    np.testing.assert_allclose(fields["q_d"], q)
    np.testing.assert_allclose(fields["dq_d"], 0.0)
    with pytest.raises(ValueError, match="measured value to hold"):
        pack_action(ctrl, delta_q)


def test_pack_action_force_holds_measured_pose():
    """force streams wrench_d (policy) + pose_d (held at the measured TCP pose)."""
    from dual_flexiv_control.control import action_hold_fields
    from dual_flexiv_control.control import pack_action

    ctrl = _ctrl("force")
    assert action_hold_fields(ctrl) == ["pose_d"]
    wrench = np.arange(1.0, 7.0)
    pose = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0])
    setpoint = pack_action(ctrl, wrench, held={"pose_d": pose})
    fields = slice_streamed(ctrl, setpoint)
    np.testing.assert_allclose(fields["wrench_d"], wrench)
    np.testing.assert_allclose(fields["pose_d"], pose)
    # without the measured hold it must refuse rather than command a zero pose
    with pytest.raises(ValueError):
        pack_action(ctrl, wrench)


@pytest.mark.parametrize(
    "kind,hk,signals",
    [("qpos", "q", []), ("delta_qpos", "q", ["q"]), ("end_effector", "eef", []),
     ("eef_vel", "eef", ["eef"]), ("force", None, [])],
)
def test_horizon_kind_and_signals_per_kind(kind, hk, signals):
    from dual_flexiv_control.control import horizon_kind
    from dual_flexiv_control.control import horizon_signals

    ctrl = _ctrl(kind)
    assert horizon_kind(ctrl) == hk
    assert horizon_signals(ctrl) == signals


def test_estimate_chunk_end_per_kind():
    """Absolute targets use the last action; relative paths use their measured base."""
    from dual_flexiv_control.control import estimate_chunk_end

    dt = 0.1
    q0 = np.arange(7.0)
    pose0 = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0])

    hk, v = estimate_chunk_end(_ctrl("qpos"), np.tile(np.arange(7.0), (4, 1)), dt)
    assert hk == "q"
    np.testing.assert_allclose(v, np.arange(7.0))

    delta_chunk = np.ones((5, 7))
    hk, v = estimate_chunk_end(_ctrl("delta_qpos"), delta_chunk, dt, {"q": q0})
    assert hk == "q"
    np.testing.assert_allclose(v, q0 + 5)  # q0 + Σ delta_q (no dt scaling)

    pose_chunk = np.tile(np.array([0.4, 0.5, 0.6, 1.0, 0.0, 0.0, 0.0]), (3, 1))
    hk, v = estimate_chunk_end(_ctrl("end_effector"), pose_chunk, dt)
    assert hk == "eef"
    np.testing.assert_allclose(v, [0.4, 0.5, 0.6])  # position part of the last pose_d

    twist_chunk = np.tile(np.array([1.0, 2.0, 3.0, 9.0, 9.0, 9.0]), (2, 1))
    hk, v = estimate_chunk_end(_ctrl("eef_vel"), twist_chunk, dt, {"eef": pose0})
    assert hk == "eef"
    np.testing.assert_allclose(v, pose0[:3] + np.array([1.0, 2.0, 3.0]) * 2 * dt)

    assert estimate_chunk_end(_ctrl("force"), np.ones((3, 6)), dt) is None


def test_estimate_chunk_trajectory_accumulates_every_delta_qpos_step():
    from dual_flexiv_control.control import estimate_chunk_trajectory

    q0 = np.arange(7.0)
    delta_q = np.vstack([
        np.ones(7),
        np.arange(7.0),
        -np.ones(7),
    ])
    kind, path = estimate_chunk_trajectory(
        _ctrl("delta_qpos"), delta_q, 0.1, {"q": q0}
    )

    assert kind == "q"
    assert path.shape == (3, 7)
    np.testing.assert_allclose(path, q0 + np.cumsum(delta_q, axis=0))

    q_targets = np.vstack([q0 + 1, q0 + 2])
    kind, absolute_path = estimate_chunk_trajectory(_ctrl("qpos"), q_targets, 0.1)
    assert kind == "q"
    np.testing.assert_allclose(absolute_path, q_targets)


def test_estimate_chunk_end_needs_measured_baseline_for_relative_kinds():
    """Without a measured baseline, relative horizons cannot be reconstructed."""
    from dual_flexiv_control.control import estimate_chunk_end

    assert estimate_chunk_end(_ctrl("delta_qpos"), np.ones((3, 7)), 0.1) is None
    assert estimate_chunk_end(_ctrl("eef_vel"), np.ones((3, 6)), 0.1, {}) is None


def test_normalize_gripper_passthrough_when_uncalibrated():
    from dual_flexiv_control.configs import JointConventionCfg
    from dual_flexiv_control.control import normalize_gripper

    conv = JointConventionCfg()  # gripper_open/closed default None
    assert normalize_gripper(0.73, conv) == pytest.approx(0.73)   # raw radians unchanged
    assert normalize_gripper(-1.5, conv) == pytest.approx(-1.5)


def test_normalize_gripper_maps_and_clips_to_unit_interval():
    from dual_flexiv_control.configs import JointConventionCfg
    from dual_flexiv_control.control import normalize_gripper

    conv = JointConventionCfg(gripper_open=0.2, gripper_closed=1.2)  # 1.0 rad span
    assert normalize_gripper(0.2, conv) == pytest.approx(0.0)     # open endpoint
    assert normalize_gripper(1.2, conv) == pytest.approx(1.0)     # closed endpoint
    assert normalize_gripper(0.7, conv) == pytest.approx(0.5)     # midpoint
    assert normalize_gripper(-1.0, conv) == pytest.approx(0.0)    # below open -> clip
    assert normalize_gripper(9.0, conv) == pytest.approx(1.0)     # above closed -> clip


def test_normalize_gripper_handles_reversed_endpoints():
    from dual_flexiv_control.configs import JointConventionCfg
    from dual_flexiv_control.control import normalize_gripper

    # closed reading below the open reading (sign-flipped leader) still maps correctly
    conv = JointConventionCfg(gripper_open=1.0, gripper_closed=0.0)
    assert normalize_gripper(1.0, conv) == pytest.approx(0.0)
    assert normalize_gripper(0.0, conv) == pytest.approx(1.0)
    assert normalize_gripper(0.5, conv) == pytest.approx(0.5)


def test_gripper_spec_dim_and_name():
    """The gripper mailbox is a latest-wins ``[target, force cap]``, named
    cmd/<side>/gripper, and is orthogonal to the joint control kind (adding it never
    widens the setpoint vector)."""
    ctrl = _ctrl("qpos")
    spec = gripper_spec("left", ctrl.channel)
    assert spec.name == gripper_channel_name("left") == "cmd/left/gripper"
    assert spec.dim == 2
    assert spec.capacity == ctrl.channel.setpoint_capacity
    assert setpoint_dim(ctrl) == 14  # gripper does NOT ride the joint setpoint vector


def test_gripper_mailbox_round_trip_drives_fake_gripper(tmp_path):
    """A normalized gripper target posted on the mailbox actuates the fake source."""
    from dual_flexiv_control.configs import GripperCfg
    from dual_flexiv_control.interfaces.flexiv import FakeFlexivSource

    ctrl = _ctrl("qpos")
    reg = StreamRegistry(tmp_path, "rid", sub="control")
    spec = gripper_spec("left", ctrl.channel)
    writer = StreamWriter.create(spec, "rid", reg)
    try:
        reader = StreamReader.attach(reg.get(spec.name))
        src = FakeFlexivSource("sim", dof=7)
        src.open()
        assert src.setup_gripper(GripperCfg(enabled=True, name="G")) is True

        writer.write(np.array([0.25, np.nan], dtype=np.float64))
        writer.write(np.array([0.80, 33.0], dtype=np.float64))  # latest-wins
        g = reader.latest()
        src.send_gripper(float(g.newest[0]), force_n=float(g.newest[1]))
        assert src.last_gripper == pytest.approx(0.80)
        assert src.last_gripper_force == pytest.approx(33.0)
        np.testing.assert_allclose(src.read_gripper_state(), [0.02, 0.0, 0.0])
        reader.close()
    finally:
        writer.close()
        writer.unlink()


def test_fake_source_reports_actual_mode_through_control_lifecycle():
    """The sim status mode mirrors the state machine like a real ``robot.mode()``:
    IDLE -> the control mode switched into by start_control -> IDLE on stop."""
    from types import SimpleNamespace

    from dual_flexiv_control.interfaces.flexiv import FakeFlexivSource
    from dual_flexiv_control.interfaces.flexiv.source import _rdk_mode_code

    src = FakeFlexivSource("sim", dof=7)
    src.open()
    assert src.read_status()[3] == 1.0  # IDLE

    # Every joint kind reports the one configured impedance mode.
    ctrl = _ctrl("qpos")
    rs = SimpleNamespace(q=np.zeros(7), tcp_pose=np.zeros(7))
    assert src.start_control(ctrl, None, {"q_d": np.zeros(7)}, rs) is True
    assert src.read_status()[3] == _rdk_mode_code(ctrl.mode) == 4.0
    src.stop()
    assert src.read_status()[3] == 1.0  # back to IDLE

    # Cartesian kind: always NRT_CARTESIAN_MOTION_FORCE, like the real source.
    ctrl = _ctrl("end_effector")
    assert src.start_control(ctrl, None, {"pose_d": np.zeros(7)}, rs) is True
    assert src.read_status()[3] == 10.0
    src.stop()
    assert src.read_status()[3] == 1.0


def test_delta_qpos_bootstrap_uses_absolute_target_from_shared_mailbox():
    from types import SimpleNamespace

    from dual_flexiv_control.interfaces.flexiv import FakeFlexivSource

    src = FakeFlexivSource("sim", dof=7)
    src.open()
    ctrl = _ctrl("delta_qpos")
    measured = np.linspace(-0.1, 0.1, 7)
    home = np.linspace(0.2, 0.8, 7)
    rs = SimpleNamespace(q=measured, tcp_pose=np.zeros(7))

    assert src.start_control(
        ctrl,
        None,
        {"q_d": home, "dq_d": np.zeros(7)},
        rs,
    )
    np.testing.assert_allclose(src.read().q, home, atol=2e-4)


def test_fake_source_gripper_setup_declines_when_disabled_or_unnamed():
    from dual_flexiv_control.configs import GripperCfg
    from dual_flexiv_control.interfaces.flexiv import FakeFlexivSource

    src = FakeFlexivSource("sim", dof=7)
    assert src.setup_gripper(GripperCfg(enabled=False, name="G")) is False
    assert src.setup_gripper(GripperCfg(enabled=True, name="")) is False
    assert src.gripper_ready is False
    src.send_gripper(0.5)  # not ready -> ignored
    assert src.last_gripper is None


def test_flexiv_source_setup_gripper_does_not_home_until_explicitly_requested():
    """Setup maps/clamps without homing; an explicit home reuses the handle."""
    pytest.importorskip("flexivrdk")
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    import flexivrdk

    from dual_flexiv_control.configs import GripperCfg
    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    params = SimpleNamespace(
        min_width=0.01, max_width=0.11, min_vel=0.02, max_vel=0.15,
        min_force=5.0, max_force=40.0, name="G",
    )
    handle = MagicMock()
    handle.params.return_value = params
    src = FlexivSource("sim", dof=7)
    src._robot = MagicMock()
    with patch.object(flexivrdk, "Gripper", return_value=handle) as GripperCls:
        ok = src.setup_gripper(GripperCfg(enabled=True, name="G", velocity=999.0, force=1.0))
        assert ok is True
        assert src.setup_gripper(GripperCfg(enabled=True, name="G")) is True  # idempotent
        handle.Init.assert_not_called()
        assert src.setup_gripper(GripperCfg(enabled=True, name="G"), home=True) is True
    GripperCls.assert_called_once_with(src._robot)
    handle.Enable.assert_called_once_with("G")
    handle.Init.assert_called_once()
    assert (src._gripper_open_w, src._gripper_closed_w) == (0.11, 0.01)  # open=max, closed=min
    assert src._gripper_vel == pytest.approx(0.15)  # clamped down to max_vel
    assert src._gripper_force == pytest.approx(5.0)  # clamped up to min_force


def _tool_params():
    from types import SimpleNamespace

    return SimpleNamespace(
        mass=0.9,
        CoM=[0.0, 0.0, 0.08],
        inertia=[0.01, 0.01, 0.01, 0.0, 0.0, 0.0],
        tcp_location=[0.0, 0.0, 0.16, 1.0, 0.0, 0.0, 0.0],
    )


def test_flexiv_source_switches_configured_tool_in_idle_and_verifies_it():
    pytest.importorskip("flexivrdk")
    from unittest.mock import MagicMock, patch

    import flexivrdk

    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    handle = MagicMock()
    handle.exist.return_value = True
    handle.name.side_effect = ["CameraMount", "Flexiv-GN01"]
    handle.params.return_value = _tool_params()
    src = FlexivSource("sim", dof=7)
    src._robot = MagicMock()
    src._robot.mode.return_value = flexivrdk.Mode.NRT_JOINT_IMPEDANCE

    with patch.object(flexivrdk, "Tool", return_value=handle) as ToolCls:
        src.ensure_tool("Flexiv-GN01")

    ToolCls.assert_called_once_with(src._robot)
    src._robot.SwitchMode.assert_called_once_with(flexivrdk.Mode.IDLE)
    handle.exist.assert_called_once_with("Flexiv-GN01")
    handle.Switch.assert_called_once_with("Flexiv-GN01")
    assert handle.name.call_count == 2
    handle.params.assert_called_once_with()


def test_flexiv_source_tool_selection_is_idempotent_when_already_active():
    pytest.importorskip("flexivrdk")
    from unittest.mock import MagicMock, patch

    import flexivrdk

    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    handle = MagicMock()
    handle.exist.return_value = True
    handle.name.return_value = "Flexiv-GN01"
    handle.params.return_value = _tool_params()
    src = FlexivSource("sim", dof=7)
    src._robot = MagicMock()
    src._robot.mode.return_value = flexivrdk.Mode.IDLE

    with patch.object(flexivrdk, "Tool", return_value=handle):
        src.ensure_tool("Flexiv-GN01")

    src._robot.SwitchMode.assert_not_called()
    handle.exist.assert_not_called()
    handle.Switch.assert_not_called()
    handle.name.assert_called_once_with()
    handle.params.assert_called_once_with()


def test_flexiv_source_missing_configured_tool_fails_closed():
    pytest.importorskip("flexivrdk")
    from unittest.mock import MagicMock, patch

    import flexivrdk

    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    handle = MagicMock()
    handle.name.return_value = "Flange"
    handle.exist.return_value = False
    handle.list.return_value = ["Flange", "Flexiv-GN01"]
    src = FlexivSource("sim", dof=7)
    src._robot = MagicMock()
    src._robot.mode.return_value = flexivrdk.Mode.IDLE

    with patch.object(flexivrdk, "Tool", return_value=handle):
        with pytest.raises(RuntimeError, match="configured tool 'Missing' does not exist"):
            src.ensure_tool("Missing")

    handle.Switch.assert_not_called()
    handle.params.assert_not_called()


def test_a_read_only_gripper_setup_commands_nothing_and_owes_the_homing():
    """Idle reading enables the gripper and reads it; init_on_start homing waits for a real setup."""
    pytest.importorskip("flexivrdk")
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    import flexivrdk

    from dual_flexiv_control.configs import GripperCfg
    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    params = SimpleNamespace(min_width=0.0, max_width=0.1, min_vel=0.02, max_vel=0.15,
                             min_force=5.0, max_force=40.0, name="G")
    handle = MagicMock()
    handle.params.return_value = params
    handle.states.return_value = SimpleNamespace(width=0.042, force=1.5, is_moving=False)
    cfg = GripperCfg(enabled=True, name="G", init_on_start=True)
    src = FlexivSource("sim", dof=7)
    src._robot = MagicMock()
    with patch.object(flexivrdk, "Gripper", return_value=handle):
        assert src.setup_gripper(cfg, read_only=True) is True
        handle.Enable.assert_called_once_with("G")
        handle.Init.assert_not_called()
        handle.Move.assert_not_called()
        np.testing.assert_allclose(src.read_gripper_state(), [0.042, 1.5, 0.0])
        assert src.setup_gripper(cfg, read_only=True) is True      # still nothing commanded
        handle.Init.assert_not_called()
        assert src.setup_gripper(cfg) is True                      # the run's setup homes once
        assert src.setup_gripper(cfg) is True
    handle.Init.assert_called_once()
    handle.Enable.assert_called_once_with("G")

    # A gripper that cannot be enabled yet is not an error, and leaves nothing half set up.
    failing = MagicMock()
    failing.Enable.side_effect = RuntimeError("robot not ready")
    src = FlexivSource("sim", dof=7)
    src._robot = MagicMock()
    with patch.object(flexivrdk, "Gripper", return_value=failing):
        assert src.setup_gripper(GripperCfg(enabled=True, name="G"), read_only=True) is False
    assert src.gripper_ready is False and src.read_gripper_state() is None


def test_the_idle_arm_node_reads_the_gripper_and_retries_slowly_when_it_cannot():
    from types import SimpleNamespace

    from dual_flexiv_control.configs import GripperCfg
    from dual_flexiv_control.interfaces.flexiv import interface

    class Source:
        def __init__(self, works):
            self.works, self.gripper_ready, self.calls = works, False, []

        def setup_gripper(self, cfg, *, home=False, read_only=False):
            self.calls.append({"home": home, "read_only": read_only})
            self.gripper_ready = self.works
            return self.works

        def read_gripper_state(self):
            return np.array([0.03, 0.0, 0.0]) if self.gripper_ready else None

    def node(works, cfg=GripperCfg(enabled=True, name="G")):
        made = object.__new__(interface.FlexivInterface)
        made.name, made.arm = "flexiv:right", SimpleNamespace(gripper=cfg)
        made._source = Source(works)
        made._gripper_state_next_ns = 0      # a node built by an older daemon has no attach field
        return made

    second = int(1e9)
    working = node(True)
    working._attach_gripper_reader(1 * second)
    assert working._source.calls == [{"home": False, "read_only": True}]
    np.testing.assert_allclose(working._gripper_state_signal(1 * second), [0.03, 0.0, 0.0])
    working._attach_gripper_reader(2 * second)                     # ready: never asked again
    assert len(working._source.calls) == 1

    failing = node(False)
    failing._attach_gripper_reader(1 * second)
    failing._attach_gripper_reader(2 * second)                     # too soon to try again
    assert len(failing._source.calls) == 1
    assert failing._gripper_state_signal(2 * second) is None
    failing._attach_gripper_reader(int((1 + interface.GRIPPER_ATTACH_RETRY_S) * second))
    assert len(failing._source.calls) == 2

    # A rig without a gripper is never asked.
    for cfg in (GripperCfg(enabled=False, name="G"), GripperCfg(enabled=True, name="")):
        absent = node(True, cfg)
        absent._attach_gripper_reader(1 * second)
        assert absent._source.calls == []


def test_flexiv_source_setup_gripper_degrades_on_bad_name():
    """A wrong/unconfigured gripper name must NOT crash the arm: Enable raising leaves
    the gripper off (returns False, no handle, send_gripper a no-op)."""
    pytest.importorskip("flexivrdk")
    from unittest.mock import MagicMock, patch

    import flexivrdk

    from dual_flexiv_control.configs import GripperCfg
    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    handle = MagicMock()
    handle.Enable.side_effect = RuntimeError("no gripper named 'Bogus'")
    src = FlexivSource("sim", dof=7)
    src._robot = MagicMock()
    with patch.object(flexivrdk, "Gripper", return_value=handle):
        assert src.setup_gripper(GripperCfg(enabled=True, name="Bogus")) is False
    assert src.gripper_ready is False
    src.send_gripper(0.8)  # not set up -> no Move, no raise
    handle.Move.assert_not_called()


def test_flexiv_source_send_gripper_throttles_deadbands_and_maps():
    """send_gripper: first send always goes; then throttled to move_rate_hz + deadbanded,
    and the normalized value maps linearly open_w..closed_w (clipped to [0,1])."""
    pytest.importorskip("flexivrdk")
    from unittest.mock import MagicMock

    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    src = FlexivSource("sim", dof=7)
    handle = MagicMock()
    src._gripper = handle
    src._gripper_open_w, src._gripper_closed_w = 0.10, 0.00
    src._gripper_vel, src._gripper_force = 0.05, 20.0
    period = int(1e9 / 15)
    src._gripper_min_period_ns = period
    src._gripper_deadband = 0.02

    src.send_gripper(0.0, now_ns=0)  # first send unconditional -> width = open
    assert handle.Move.call_count == 1
    assert handle.Move.call_args[0] == pytest.approx((0.10, 0.05, 20.0))
    src.send_gripper(1.0, now_ns=1000)  # within min_period -> throttled
    assert handle.Move.call_count == 1
    src.send_gripper(0.005, now_ns=period + 1)  # change < deadband -> skipped
    assert handle.Move.call_count == 1
    src.send_gripper(1.0, now_ns=2 * period + 2)  # ok -> width = closed
    assert handle.Move.call_count == 2
    assert handle.Move.call_args[0][0] == pytest.approx(0.00)
    src.send_gripper(9.0, now_ns=3 * period + 3)  # clips to 1.0 (still closed width)
    assert handle.Move.call_args[0][0] == pytest.approx(0.00)


def test_flexiv_source_reads_measured_gripper_state():
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    src = FlexivSource("sim", dof=7)
    handle = MagicMock()
    handle.states.return_value = SimpleNamespace(width=0.043, force=12.5, is_moving=True)
    src._gripper = handle

    np.testing.assert_allclose(src.read_gripper_state(), [0.043, 12.5, 1.0])
    handle.states.assert_called_once_with()


def test_control_specs_names_and_dims():
    ctrl = _ctrl("qpos")
    specs = control_specs("left", ctrl)
    assert specs[SETPOINT].name == control_channel_name("left", "setpoint") == "cmd/left/setpoint"
    assert specs[SETPOINT].dim == 14
    assert specs[COMMAND].name == "cmd/left/command"
    assert specs[COMMAND].dim == ctrl.channel.command_dim


def test_setpoint_mailbox_is_latest_wins(tmp_path):
    ctrl = _ctrl("qpos")
    reg = StreamRegistry(tmp_path, "rid", sub="control")
    spec = control_specs("left", ctrl)[SETPOINT]
    writer = StreamWriter.create(spec, "rid", reg)
    try:
        reader = StreamReader.attach(reg.get(spec.name))
        for i in range(5):
            writer.write(pack_streamed(ctrl, {"q_d": np.full(7, float(i)), "dq_d": np.zeros(7)}))
        fields = slice_streamed(ctrl, reader.latest().newest)
        np.testing.assert_allclose(fields["q_d"], np.full(7, 4.0))  # freshest wins
        reader.close()
    finally:
        writer.close()
        writer.unlink()


def test_command_cursor_baselines_and_drains_in_order(tmp_path):
    ctrl = _ctrl("qpos")
    reg = StreamRegistry(tmp_path, "rid", sub="control")
    spec = control_specs("left", ctrl)[COMMAND]
    writer = StreamWriter.create(spec, "rid", reg)
    try:
        # Pre-attach backlog: must be ignored (startup-race fix).
        writer.write(ControlCommand(CommandKind.HOME).encode(spec.dim))
        cursor = CommandCursor(StreamReader.attach(reg.get(spec.name)))
        assert cursor.drain_new() == []  # the prior HOME is before the baseline

        writer.write(ControlCommand(CommandKind.STOP, (3.0,)).encode(spec.dim))
        writer.write(ControlCommand(CommandKind.SERVO_ON).encode(spec.dim))
        rows = cursor.drain_new()
        kinds = [ControlCommand.decode(r).kind for r in rows]
        assert kinds == [CommandKind.STOP, CommandKind.SERVO_ON]  # in order
        assert ControlCommand.decode(rows[0]).args[0] == pytest.approx(3.0)
        assert cursor.drain_new() == []  # nothing new on a re-drain
        cursor.close()
    finally:
        writer.close()
        writer.unlink()


def test_brain_setpoint_drives_fake_arm(tmp_path):
    """Post a qpos setpoint through real shared memory; the fake arm tracks it."""
    from dual_flexiv_control.interfaces.flexiv import FakeFlexivSource

    ctrl = _ctrl("qpos")
    coeffs = ControlCoeffsCfg()
    reg = StreamRegistry(tmp_path, "rid", sub="control")
    spec = control_specs("left", ctrl)[SETPOINT]
    writer = StreamWriter.create(spec, "rid", reg)
    try:
        reader = StreamReader.attach(reg.get(spec.name))
        src = FakeFlexivSource("sim", dof=7)
        src.open()

        q_target = np.linspace(0.1, 0.7, 7)
        writer.write(pack_streamed(ctrl, {"q_d": q_target, "dq_d": np.zeros(7)}))

        first = slice_streamed(ctrl, reader.latest().newest)
        src.enter_control()
        src.start_control(ctrl, coeffs, first, src.read())
        # One arm tick: read the freshest setpoint and actuate.
        fields = slice_streamed(ctrl, reader.latest().newest)
        src.send_control(ctrl, coeffs, fields, src.read(), 1.0 / ctrl.channel.rate_hz)

        np.testing.assert_allclose(np.asarray(src.read().q), q_target, atol=1e-3)
        assert src.last_command[0] == "qpos"
        reader.close()
    finally:
        writer.close()
        writer.unlink()


def test_send_control_safety_halt_covers_qpos_and_delta_qpos():
    """The same absolute-target L-inf gate covers both joint action spaces."""
    pytest.importorskip("flexivrdk")
    from types import SimpleNamespace

    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource
    from dual_flexiv_control.interfaces.flexiv.source import SafetyHalt

    coeffs = ControlCoeffsCfg()
    rs = SimpleNamespace(q=np.zeros(7))
    src = FlexivSource("sim", dof=7)  # not opened: the gate runs before any robot call
    src._joint_q_min = np.full(7, -3.1)
    src._joint_q_max = np.full(7, 3.1)

    with pytest.raises(SafetyHalt):  # qpos: commanded q_d far from measured q
        src.send_control(
            _ctrl("qpos"), coeffs, {"q_d": np.full(7, 5.0), "dq_d": np.zeros(7)}, rs, 0.005,
            safety_check=True, tolerance=0.5,
        )

    with pytest.raises(SafetyHalt):  # delta_qpos already arrives as an absolute q_d
        src.send_control(
            _ctrl("delta_qpos"), coeffs,
            {"q_d": np.full(7, 5.0), "dq_d": np.zeros(7)}, rs, 0.005,
            safety_check=True, tolerance=0.5,
        )


def test_start_control_switches_to_the_configured_mode_not_a_hardcoded_one():
    """`qpos_overdamped` must enter NRT_JOINT_IMPEDANCE, not plain qpos mode."""
    pytest.importorskip("flexivrdk")
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    import flexivrdk

    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    src = FlexivSource("sim", dof=7)
    src._robot = MagicMock()
    src._joint_q_min = np.full(7, -3.1)
    src._joint_q_max = np.full(7, 3.1)
    rs = SimpleNamespace(q=np.zeros(7), tcp_pose=np.zeros(7))

    with patch.object(FlexivSource, "_bootstrap_movej", return_value=True):
        ok = src.start_control(
            _ctrl("qpos_overdamped"), ControlCoeffsCfg(), {"q_d": np.zeros(7)}, rs,
        )
    assert ok is True
    src._robot.SwitchMode.assert_called_once_with(flexivrdk.Mode.NRT_JOINT_IMPEDANCE)


def test_hardware_delta_qpos_bootstrap_uses_shared_absolute_impedance_path():
    pytest.importorskip("flexivrdk")
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    import flexivrdk

    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    src = FlexivSource("sim", dof=7)
    home = np.linspace(0.2, 0.8, 7)
    src._robot = MagicMock()
    src._robot.states.return_value = SimpleNamespace(q=home.copy())
    src._joint_q_min = np.full(7, -3.1)
    src._joint_q_max = np.full(7, 3.1)
    before = SimpleNamespace(q=np.zeros(7), tcp_pose=np.zeros(7))

    with patch.object(FlexivSource, "_bootstrap_movej", return_value=True) as movej:
        ok = src.start_control(
            _ctrl("delta_qpos"),
            ControlCoeffsCfg(),
            {"q_d": home, "dq_d": np.zeros(7)},
            before,
        )

    assert ok is True
    np.testing.assert_allclose(movej.call_args.args[0], home)
    src._robot.SwitchMode.assert_called_once_with(flexivrdk.Mode.NRT_JOINT_IMPEDANCE)


def test_joint_target_clipping_resolves_nearest_equivalent_branch_first():
    """Regression: +167° must saturate at +175°, never traverse to -175°."""
    from dual_flexiv_control.interfaces.flexiv.source import (
        resolve_and_clip_joint_target,
    )

    lower = np.array([-3.0543])
    upper = np.array([3.0543])
    target = resolve_and_clip_joint_target(
        np.array([-3.08636934522591]),
        np.array([2.9137985706329346]),
        lower,
        upper,
    )
    np.testing.assert_allclose(target, upper)

    reverse = resolve_and_clip_joint_target(
        np.array([3.08636934522591]),
        np.array([-2.9137985706329346]),
        lower,
        upper,
    )
    np.testing.assert_allclose(reverse, lower)


def test_joint_target_clipping_preserves_in_range_target():
    from dual_flexiv_control.interfaces.flexiv.source import (
        resolve_and_clip_joint_target,
    )

    desired = np.array([0.2, 4.0])
    actual = resolve_and_clip_joint_target(
        desired,
        np.array([0.1, 3.9]),
        np.array([-2.8798, -1.4835]),
        np.array([2.8798, 4.6251]),
    )
    np.testing.assert_allclose(actual, desired)

    # Every follower-boundary input is periodic, including a multi-turn target.
    # Exact positive half-turn ties retain their sign.
    direct = resolve_and_clip_joint_target(
        np.array([4.0, np.pi]),
        np.zeros(2),
        np.full(2, -3.0543),
        np.full(2, 3.0543),
    )
    np.testing.assert_allclose(direct, [4.0 - 2.0 * np.pi, 3.0543])


def test_joint_target_resolves_logged_right_multiturn_incident_at_follower():
    """Regression: never send the 2026-08-05 316°..440° branch to MoveJ."""
    from dual_flexiv_control.interfaces.flexiv.source import (
        resolve_and_clip_joint_target,
    )

    desired = np.deg2rad([
        -18.984375,
        316.044921875,
        364.130859375,
        31.162109375,
        5.2734375,
        401.30859375,
        440.33203125,
    ])
    expected = np.deg2rad([
        -18.984375,
        -43.955078125,
        4.130859375,
        31.162109375,
        5.2734375,
        41.30859375,
        80.33203125,
    ])
    lower = np.array([-2.8798, -2.3562, -3.0543, -1.9548, -3.0543, -1.4835, -3.0543])
    upper = np.array([2.8798, 2.3562, 3.0543, 2.7751, 3.0543, 4.6251, 3.0543])

    actual = resolve_and_clip_joint_target(desired, expected, lower, upper)

    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_joint_target_clips_nearest_branch_without_searching_for_valid_equivalent():
    """Limit saturation must not replace continuity with another turn."""
    from dual_flexiv_control.interfaces.flexiv.source import (
        resolve_and_clip_joint_target,
    )

    desired = np.array([2.277560234069824])
    measured = np.array([-2.224604845046997])
    lower = np.array([-2.9672062397003174])
    upper = np.array([2.9672062397003174])

    actual = resolve_and_clip_joint_target(desired, measured, lower, upper)

    # The continuous branch is -4.0056 rad. Saturate it at the nearby negative
    # limit; selecting the in-range +2.2776 equivalent would command a 4.5 rad jump.
    np.testing.assert_allclose(actual, lower)


def test_joint_target_clips_logged_replug_j7_limit_crossing_without_wrap_jump():
    """Episode 18: crossing +J7's limit must keep saturating on the positive side."""
    from dual_flexiv_control.interfaces.flexiv.source import (
        resolve_and_clip_joint_target,
    )

    lower = np.array([-2.9670567512512207])
    upper = np.array([2.9670567512512207])
    actual = resolve_and_clip_joint_target(
        np.array([3.3195345401763916]),
        np.array([2.965831995010376]),
        lower,
        upper,
    )

    np.testing.assert_allclose(actual, upper)


def test_delta_qpos_absolute_target_saturation_blocks_outward_feedforward():
    pytest.importorskip("flexivrdk")
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    src = FlexivSource("sim", dof=7)
    src._robot = MagicMock()
    src._joint_q_min = np.full(7, -1.0)
    src._joint_q_max = np.full(7, 1.0)
    measured = np.array([0.99, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    rs = SimpleNamespace(q=measured.copy())

    src.send_control(
        _ctrl("delta_qpos"),
        ControlCoeffsCfg(),
        {
            "q_d": np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "dq_d": np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        },
        rs,
        0.01,
    )

    args = src._robot.SendJointPosition.call_args.args
    np.testing.assert_allclose(args[0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(args[1], np.zeros(7))


def test_apply_coeffs_resolves_K_q_fraction_against_live_nominal_stiffness():
    """Control impedance fractions scale the robot's own K_q_nom."""
    pytest.importorskip("flexivrdk")
    from unittest.mock import MagicMock

    from dual_flexiv_control.configs import JointImpedanceCfg
    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    src = FlexivSource("sim", dof=7)
    src._robot = MagicMock()
    src._robot.info.return_value.K_q_nom = [1000.0] * 7

    src._apply_coeffs(_ctrl("qpos_overdamped"), ControlCoeffsCfg())

    src._robot.SetJointImpedance.assert_called_once_with([400.0] * 7, [0.8] * 7)


def test_apply_coeffs_scales_joint_stiffness_for_collection():
    """Collection applies one third of the selected controller's base stiffness."""
    pytest.importorskip("flexivrdk")
    from unittest.mock import MagicMock

    from dual_flexiv_control.configs import ControlCoeffsCfg
    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    src = FlexivSource("sim", dof=7)
    src._robot = MagicMock()
    src._robot.info.return_value.K_q_nom = [900.0] * 7
    coeffs = ControlCoeffsCfg(joint_stiffness_scale=1.0 / 3.0)

    src._apply_coeffs(_ctrl("qpos_impedance"), coeffs)

    src._robot.SetJointImpedance.assert_called_once_with([300.0] * 7, [0.8] * 7)
    assert src.applied_control["K_q_nom"] == [900.0] * 7
    assert src.applied_control["K_q"] == [300.0] * 7
    assert src.applied_control["Z_q"] == [0.8] * 7
    assert "max_contact_wrench" not in src.applied_control


def test_cartesian_report_records_setters_and_clears_after_failed_setup():
    pytest.importorskip("flexivrdk")
    from unittest.mock import MagicMock

    from dual_flexiv_control.configs import compliant_coeffs
    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    src = FlexivSource("sim", dof=7)
    src._robot = MagicMock()
    ctrl = _ctrl("force")
    ctrl.force_axis_max_linear_vel = None
    coeffs = compliant_coeffs()
    src._apply_coeffs(ctrl, coeffs)
    applied = src.applied_control
    assert applied["K_x"] == ctrl.cartesian_impedance.K_x
    assert applied["Z_x"] == ctrl.cartesian_impedance.Z_x
    assert applied["max_contact_wrench"] == coeffs.max_contact_wrench
    assert applied["force_axis_max_linear_vel"] == [1.0] * 3
    assert applied["force_control_frame"]["root_coord"] == "WORLD"
    assert "K_q" not in applied
    src._robot.SetCartesianImpedance.side_effect = RuntimeError("refused")
    with pytest.raises(RuntimeError, match="refused"):
        src._apply_coeffs(ctrl, coeffs)
    assert src.applied_control is None


def test_apply_coeffs_falls_back_to_absolute_K_q_without_a_fraction():
    pytest.importorskip("flexivrdk")
    from unittest.mock import MagicMock

    from dual_flexiv_control.configs import JointImpedanceCfg
    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    src = FlexivSource("sim", dof=7)
    src._robot = MagicMock()

    ctrl = _ctrl("qpos_overdamped")
    ctrl.joint_impedance = JointImpedanceCfg(K_q=[50.0] * 7, Z_q=[0.7] * 7)
    src._apply_coeffs(ctrl, ControlCoeffsCfg())

    src._robot.info.assert_not_called()  # no live query needed for an absolute K_q
    src._robot.SetJointImpedance.assert_called_once_with([50.0] * 7, [0.7] * 7)
    assert src.applied_control["K_q"] == [50.0] * 7


def test_deadman_config_rejects_inverted_or_nonpositive_thresholds():
    from dual_flexiv_control.configs import ControlChannelCfg

    ControlChannelCfg(deadman_ms=100.0, deadman_hard_ms=500.0)  # ok
    with pytest.raises(ValueError):
        ControlChannelCfg(deadman_ms=600.0, deadman_hard_ms=500.0)  # inverted
    with pytest.raises(ValueError):
        ControlChannelCfg(deadman_ms=0.0)  # non-positive


def test_flexiv_source_send_gripper_force_cap_is_clamped_and_resends_on_change():
    """A grip force cap rides on Move, clamped to the gripper's range; NaN/None is
    the configured force; a changed cap re-sends even inside the width deadband."""
    pytest.importorskip("flexivrdk")
    from unittest.mock import MagicMock

    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    src = FlexivSource("sim", dof=7)
    handle = MagicMock()
    src._gripper = handle
    src._gripper_open_w, src._gripper_closed_w = 0.10, 0.00
    src._gripper_vel, src._gripper_force = 0.05, 20.0
    src._gripper_force_range = (5.0, 40.0)
    period = int(1e9 / 15)
    src._gripper_min_period_ns = period
    src._gripper_deadband = 0.02

    src.send_gripper(1.0, now_ns=0, force_n=30.0)
    assert handle.Move.call_args[0] == pytest.approx((0.0, 0.05, 30.0))
    src.send_gripper(1.0, now_ns=period + 1, force_n=30.2)  # same width, cap within 0.5 N
    assert handle.Move.call_count == 1
    src.send_gripper(1.0, now_ns=2 * period, force_n=12.0)  # same width, new cap -> resend
    assert handle.Move.call_count == 2
    assert handle.Move.call_args[0][2] == pytest.approx(12.0)
    src.send_gripper(1.0, now_ns=3 * period, force_n=500.0)  # clamped to max_force
    assert handle.Move.call_args[0][2] == pytest.approx(40.0)
    src.send_gripper(1.0, now_ns=4 * period, force_n=0.1)  # clamped to min_force
    assert handle.Move.call_args[0][2] == pytest.approx(5.0)
    src.send_gripper(1.0, now_ns=5 * period, force_n=float("nan"))  # configured force
    assert handle.Move.call_args[0][2] == pytest.approx(20.0)
    src.send_gripper(1.0, now_ns=6 * period)  # no cap given: configured force, no resend
    assert handle.Move.call_count == 5


def test_brain_gripper_mailbox_carries_target_and_force_cap():
    import math
    from types import SimpleNamespace

    from dual_flexiv_control.brain.brain import Brain
    from dual_flexiv_control.control import GRIPPER_COMMAND_DIM, gripper_spec
    from dual_flexiv_control.configs import ControlChannelCfg

    assert gripper_spec("right", ControlChannelCfg()).dim == GRIPPER_COMMAND_DIM == 2

    class Writer:
        def __init__(self, dim):
            self.spec = SimpleNamespace(dim=dim)
            self.samples = []

        def write(self, value):
            self.samples.append(np.asarray(value).copy())

    brain = Brain.__new__(Brain)
    wide, narrow = Writer(2), Writer(1)
    brain._gripper_writers = {"right": wide, "left": narrow}
    brain.command_gripper("right", 0.7)
    brain.command_gripper("right", 1.0, 25.0)
    brain.command_gripper("left", 0.4, 25.0)  # an old 1-wide mailbox gets the target only
    assert wide.samples[0][0] == pytest.approx(0.7) and math.isnan(wide.samples[0][1])
    np.testing.assert_allclose(wide.samples[1], [1.0, 25.0])
    np.testing.assert_allclose(narrow.samples[0], [0.4])
    brain.command_gripper("missing", 1.0, 5.0)  # no channel: no-op
