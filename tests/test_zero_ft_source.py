"""Arm-side wrist tare using an in-memory RDK and clock."""

import sys
from types import SimpleNamespace

import pytest

from dual_flexiv_control.interfaces.flexiv import source


@pytest.fixture
def arm(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now
    clock.sleep = lambda seconds: setattr(clock, "now", clock.now + seconds)
    monkeypatch.setattr(source, "time", clock)
    mode = SimpleNamespace(IDLE="idle", NRT_PRIMITIVE_EXECUTION="primitive")
    status = SimpleNamespace(
        mode=mode.IDLE, enabled=False, sensor=True, fault=False, estop=False, tool="GN01",
        speed=0.0, raw=1.0, stale=False, zeroed=False, cancelled=False, calls=[], polls=0,
    )

    class Robot:
        def connected(self): return True
        def mode(self): return status.mode
        def operational(self): return status.enabled
        def info(self): return SimpleNamespace(has_FT_sensor=status.sensor)
        def fault(self): return status.fault
        def operational_status(self): return SimpleNamespace(name="MINOR_FAULT")
        def estop_released(self): return not status.estop

        def states(self):
            return SimpleNamespace(
                timestamp=(1, 0) if status.stale else (1, int(clock.now * 1e9)),
                dq=[status.speed] * 7,
                ext_wrench_in_world=[0.02, 0, 0, 1, 0, 0] if status.zeroed else [3, 4, 0, 1, 0, 0],
                ft_sensor_raw=[status.raw] * 6,
            )

        def Enable(self):
            status.calls.append("enable")
            status.enabled = True

        def SwitchMode(self, target):
            status.calls.append(target)
            status.mode = target

        def ExecutePrimitive(self, name, params):
            status.calls.append((name, params))

        def primitive_states(self):
            status.polls += 1
            status.zeroed = status.polls >= 2
            return {"terminated": int(status.zeroed)}

        def Stop(self):
            status.calls.append("stop")
            status.mode = mode.IDLE

    rdk = SimpleNamespace(Mode=mode, Tool=lambda robot: SimpleNamespace(name=lambda: status.tool))
    monkeypatch.setitem(sys.modules, "flexivrdk", rdk)
    src = source.FlexivSource("test", connect_timeout_s=0.1)
    src._robot = Robot()
    status.robot = src._robot
    status.source = src

    def zero(ready=None):
        if ready is None:
            ready = lambda: status.calls.append("ready")
        return src.zero_ft_sensor("GN01", abort=lambda: status.cancelled, ready=ready)

    status.zero = zero
    return status


@pytest.mark.parametrize("enabled", [True, False])
def test_tare_issues_only_zero_and_returns_rest_norms(arm, enabled):
    arm.enabled = enabled
    assert arm.zero() == pytest.approx((5.0, 0.02))
    assert arm.calls == ([] if enabled else ["enable"]) + [
        "primitive", "ready", ("ZeroFTSensor", {}), "stop",
    ]
    assert arm.polls == 2
    assert arm.mode == "idle"


@pytest.mark.parametrize(("field", "value", "error"), [
    ("mode", "busy", "IDLE"),
    ("sensor", False, "no wrist"),
    ("tool", "Flange", "already be active"),
    ("fault", True, "fault"),
    ("estop", True, "E-stop"),
    ("raw", float("nan"), "invalid"),
    ("speed", 0.03, "moving"),
    ("stale", True, "stale"),
    ("cancelled", True, "cancelled"),
])
def test_tare_preflight_refuses_without_commands(arm, field, value, error):
    setattr(arm, field, value)
    with pytest.raises(RuntimeError, match=error):
        arm.zero()
    assert arm.calls == []


@pytest.mark.parametrize(("field", "value", "error"), [
    ("cancelled", True, "cancelled"),
    ("stale", True, "stale"),
    ("speed", 0.2, "moving"),
    ("tool", "Flange", "tool changed"),
    ("fault", True, "fault"),
])
def test_tare_rechecks_immediately_after_peer_wait(arm, field, value, error):
    with pytest.raises(RuntimeError, match=error):
        arm.zero(ready=lambda: setattr(arm, field, value))
    assert arm.calls == ["enable", "primitive", "stop"]


def test_tare_stops_if_peer_fails(arm):
    def fail():
        raise RuntimeError("peer failed")

    with pytest.raises(RuntimeError, match="peer failed"):
        arm.zero(ready=fail)
    assert arm.calls == ["enable", "primitive", "stop"]


def test_tare_checks_measured_width_despite_a_stuck_motion_flag(arm):
    arm.source.read_gripper_state = lambda: [0., 0., 1.]
    assert arm.zero() == pytest.approx((5., .02))


def test_width_change_while_waiting_for_peer_prevents_tare(arm):
    width = [0., 0., 0.]
    arm.source.read_gripper_state = lambda: width
    with pytest.raises(RuntimeError, match="gripper width"):
        arm.zero(ready=lambda: width.__setitem__(0, .004))
    assert arm.calls == ["enable", "primitive", "stop"]


def test_tare_enable_timeout_stops_without_primitive(arm):
    arm.robot.Enable = lambda: arm.calls.append("enable")
    with pytest.raises(TimeoutError, match="operational"):
        arm.zero()
    assert arm.calls == ["enable", "stop"]


def test_tare_primitive_timeout_stops(arm):
    arm.robot.primitive_states = lambda: {"terminated": 0}
    with pytest.raises(TimeoutError, match="did not finish"):
        arm.zero()
    assert arm.calls[-2:] == [("ZeroFTSensor", {}), "stop"]


def test_tare_fault_during_primitive_stops_without_reporting_success(arm):
    def fault():
        arm.fault = True
        return {"terminated": 1}

    arm.robot.primitive_states = fault
    with pytest.raises(RuntimeError, match="fault"):
        arm.zero()
    assert arm.calls[-2:] == [("ZeroFTSensor", {}), "stop"]
