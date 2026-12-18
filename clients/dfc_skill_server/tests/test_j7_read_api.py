"""Read-only J7 correction with temporary sensor rings and simulated clocks."""

from types import SimpleNamespace

import numpy as np
import pytest
from dfc_policy_client import Samples, Streams
from dfc_skill_server import frozen_sensors, tool_docs
from dfc_skill_server.rig import Rig
from dfc_skill_server.shared import sensor_names, sensor_streams
from dfc_skill_server.sim_sensors import SimSensors
from test_shared import publish

from dual_flexiv_control.policy import code

NAME = "left/wrench_tcp_j7"
DRIFT = "left/j7_drift"
LOAD = "left/j7_load"
VALID = [1.0, 36.0, 31.0, -0.6]
QUIET = [1.0, 0.12, 0.01, 3.0]


def rig(*sides):
    return Rig(
        SimpleNamespace(sides=sides, action_dof=lambda side: 7),
        skills=code.SkillLibrary(load=False),
    )


@pytest.mark.parametrize("read_only", [True, False])
@pytest.mark.parametrize("side,other", [("left", "right"), ("right", "left")])
def test_read_in_inspection_execution_and_frozen_check(
    tmp_path, monkeypatch, read_only, side, other
):
    stamp = 5_000_000_000
    clock = SimpleNamespace(monotonic_ns=lambda: stamp + 250_000_000)
    monkeypatch.setattr(code, "time", clock)
    monkeypatch.setattr(frozen_sensors, "time", clock)
    local = np.arange(6.0)
    estimate = local.copy()
    estimate[2] += 0.6
    name, drift, load = (
        f"{side}/{key}" for key in ("wrench_tcp_j7", "j7_drift", "j7_load")
    )
    publish(tmp_path, name, estimate, stamp)
    publish(tmp_path, drift, VALID, stamp)
    publish(tmp_path, load, QUIET, stamp)
    publish(tmp_path, f"{side}/wrench_tcp", local, stamp)
    publish(tmp_path, f"{other}/wrench_tcp_j7", -estimate, stamp)
    r = rig(side)
    with Streams(tmp_path, shm_dir=tmp_path) as source:
        sensors = sensor_streams(source, r.sides)
        assert {name, drift, load} <= set(sensors.names())
        assert not {name, drift, load}.intersection(sensor_names([other]))
        assert f"{other}/wrench_tcp_j7" not in sensors.names()
        robot = r.robot(sensors=sensors, read_only=read_only)
        robot._observe(
            {"observation.state": np.zeros(7), f"observation.wrench.{side}": -local}
        )
        result = robot.wrench_tcp_j7(side)
        np.testing.assert_array_equal(result, estimate)
        result[:] = -42
        np.testing.assert_array_equal(robot.wrench_tcp_j7(side), estimate)
        np.testing.assert_array_equal(
            robot.wrench_tcp_j7(side, require_quiet=True), estimate
        )
        np.testing.assert_array_equal(robot.sensors.value(f"{side}/wrench_tcp"), local)
        np.testing.assert_array_equal(robot.wrench(side), -local)
        with pytest.raises(code.CodePolicyError, match="in this launch"):
            robot.wrench_tcp_j7(other)
        snapshot = {}
        frozen_sensors.save_sensors(snapshot, source, r.sides, (), {})
        clock.monotonic_ns = lambda: stamp + 250_000_001
        with pytest.raises(code.CodePolicyError, match="stale"):
            robot.wrench_tcp_j7(side)
    with frozen_sensors.load_sensors(snapshot) as archived:
        check = r.robot(sensors=archived, read_only=read_only)
        np.testing.assert_array_equal(check.wrench_tcp_j7(side), estimate)
        np.testing.assert_array_equal(
            check.wrench_tcp_j7(side, require_quiet=True), estimate
        )


def batch(stamps, rows):
    return Samples(
        np.array(rows, dtype=float), np.array(stamps), np.arange(len(stamps))
    )


def test_bimanual_readings_do_not_share_wrench_tare_or_load_state():
    left, right = np.arange(6.0), np.arange(6.0) + 10.0
    readings = {
        NAME: batch([110], [left]),
        DRIFT: batch([110], [VALID]),
        LOAD: batch([110], [QUIET]),
        "right/wrench_tcp_j7": batch([90], [right]),
        "right/j7_drift": batch([90], [[1.0, 35.0, 29.0, -0.8]]),
        "right/j7_load": batch([90], [[3.0, 1.5, 0.2, 0.0]]),
    }
    sensors = SimpleNamespace(last=lambda name, k: readings[name], snapshot_ns=110)
    robot = rig("left", "right").robot(sensors=sensors)
    np.testing.assert_array_equal(robot.wrench_tcp_j7("right"), right)
    with pytest.raises(code.CodePolicyError, match="right/j7_load"):
        robot.wrench_tcp_j7("right", require_quiet=True)
    np.testing.assert_array_equal(robot.wrench_tcp_j7("left", require_quiet=True), left)
    readings["right/j7_drift"] = batch([90], [[0.0, 35.0, 0.0, 0.0]])
    with pytest.raises(code.CodePolicyError, match="reference"):
        robot.wrench_tcp_j7("right")
    np.testing.assert_array_equal(robot.wrench_tcp_j7("left"), left)


def test_adjacent_ticks_match_latest_common_stamp_and_newer_flags_can_invalidate_it():
    readings = {
        NAME: batch([80, 90, 100], np.arange(18.0).reshape(3, 6)),
        DRIFT: batch([90, 100, 110], [VALID] * 3),
        LOAD: batch([80, 90], [QUIET] * 2),
    }
    sensors = SimpleNamespace(last=lambda name, k: readings[name], snapshot_ns=110)
    robot = rig("left").robot(sensors=sensors)
    np.testing.assert_array_equal(robot.wrench_tcp_j7("left"), np.arange(12.0, 18.0))
    np.testing.assert_array_equal(
        robot.wrench_tcp_j7("left", require_quiet=True), np.arange(6.0, 12.0)
    )
    readings[LOAD] = batch([90, 100, 110], [QUIET, QUIET, [2.0, 0.5, 0.5, 0.0]])
    with pytest.raises(code.CodePolicyError, match="quiet"):
        robot.wrench_tcp_j7("left", require_quiet=True)
    np.testing.assert_array_equal(robot.wrench_tcp_j7("left"), np.arange(12.0, 18.0))
    for status in ([0.0, 36.0, 0.0, 0.0], [1.0, 36.0, 36.0, 0.0]):
        readings[DRIFT] = batch([90, 100, 110], [VALID, VALID, status])
        with pytest.raises(code.CodePolicyError, match="reference"):
            robot.wrench_tcp_j7("left")


@pytest.mark.parametrize("signal", [DRIFT, LOAD])
def test_physical_metadata_must_be_available_valid_fresh_and_aligned(signal):
    now = 1_000_000_000
    contact = np.array([1.0, 2.0, 8.0, 0.0, 0.0, 0.0])
    readings = {NAME: batch([now], [contact]), DRIFT: batch([now], [VALID])}
    sensors = SimpleNamespace(last=lambda name, k: readings[name], snapshot_ns=now)
    robot = rig("left").robot(sensors=sensors)
    readings.pop(signal, None)
    for invalid in [
        None,
        batch([], []),
        batch([now], [np.ones(3)]),
        batch([now], [[1.0, np.nan, 0.0, 0.0]]),
        batch([now + 1], [QUIET]),
        batch([now - 1], [QUIET]),
        batch([1], [QUIET]),
        *(batch([now], [[flag, 0.0, 0.0, 0.0]]) for flag in [0, 2, 3]),
    ]:
        if invalid is not None:
            readings[signal] = invalid
        with pytest.raises(code.CodePolicyError):
            robot.wrench_tcp_j7("left", require_quiet=signal == LOAD)
        if signal == LOAD:
            np.testing.assert_array_equal(robot.wrench_tcp_j7("left"), contact)


def test_stale_common_tick_cannot_hide_behind_fresh_unpaired_samples():
    readings = {
        NAME: batch([1, 999_999_999], np.ones((2, 6))),
        DRIFT: batch([1, 1_000_000_000], [VALID, VALID]),
    }
    sensors = SimpleNamespace(
        last=lambda name, k: readings[name], snapshot_ns=1_000_000_000
    )
    with pytest.raises(code.CodePolicyError, match="aligned"):
        rig("left").robot(sensors=sensors).wrench_tcp_j7("left")


def test_missing_unreferenced_or_invalid_correction_never_uses_uncorrected_value(
    tmp_path,
):
    with Streams(tmp_path, shm_dir=tmp_path) as source:
        publish(tmp_path, "left/wrench_tcp", np.arange(6.0), 100)
        robot = rig("left", "right").robot(sensors=source)
        with pytest.raises(code.CodePolicyError, match="unavailable"):
            robot.wrench_tcp_j7("left")
        with pytest.raises(code.CodePolicyError, match="right/wrench_tcp_j7"):
            robot.wrench_tcp_j7("right")
        with pytest.raises(code.CodePolicyError, match="in this launch"):
            robot.wrench_tcp_j7("unknown")

    for item, reason in [
        (batch([], []), "reference"),
        (batch([101], [np.zeros(6)]), "future"),
        (batch([100], [np.full(6, np.nan)]), "invalid"),
        (batch([100], [np.zeros(5)]), "invalid"),
    ]:
        sensors = SimpleNamespace(last=lambda name, k, item=item: item, snapshot_ns=100)
        with pytest.raises(code.CodePolicyError, match=reason):
            rig("left").robot(sensors=sensors).wrench_tcp_j7("left")


@pytest.mark.parametrize("sides", [("left",), ("right",), ("left", "right")])
def test_simulated_j7_is_only_the_synthetic_local_wrench(sides):
    frozen = SimpleNamespace(
        snapshot_ns=500,
        names=lambda: [
            NAME,
            DRIFT,
            LOAD,
            "left/temperature",
            "right/wrench_tcp_j7",
            "right/j7_drift",
            "right/j7_load",
        ],
    )
    history = SimSensors(100, frozen)
    robot = rig(*sides).robot(sensors=history.streams)
    assert not robot.sensors.names()
    for i in range(2):
        tick = {
            f"{side}/wrench_tcp": np.arange(6.0) + 10 * index + i
            for index, side in enumerate(sides)
        }
        history.append(tick)
        assert set(tick) == {f"{side}/wrench_tcp" for side in sides}
        for side in sides:
            reading = robot.wrench_tcp_j7(side)
            np.testing.assert_array_equal(reading, tick[f"{side}/wrench_tcp"])
            reading[:] = -99
    assert robot.sensors.names() == sorted(
        name
        for side in sides
        for name in (f"{side}/wrench_tcp", f"{side}/wrench_tcp_j7")
    )
    for side in sides:
        name, alias = f"{side}/wrench_tcp", f"{side}/wrench_tcp_j7"
        with pytest.raises(code.CodePolicyError, match="physical"):
            robot.wrench_tcp_j7(side, require_quiet=True)
        assert robot.sensors.info(alias).name == alias
        raw, corrected = (robot.sensors.last(key, 2) for key in (name, alias))
        np.testing.assert_array_equal(corrected.data, raw.data)
        np.testing.assert_array_equal(corrected.t_ns, raw.t_ns)
        np.testing.assert_array_equal(corrected.newest, tick[name])
        with pytest.raises(ValueError, match="derived"):
            history.append({**tick, alias: np.ones(6)})


def test_j7_discoverable_in_worker_reference():
    topics = tool_docs.reference()
    assert "robot.wrench_tcp_j7" in topics["robot"]["members"]
    assert "600 s" in topics["robot.wrench_tcp_j7"]["doc"]
    assert "require_quiet" in topics["robot.wrench_tcp_j7"]["signature"]
