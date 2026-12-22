"""Exercise the offline estimate and the read-only observer with synthetic rings."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.wrist_drift import (
    AMPLITUDE_N,
    TIME_CONSTANT_S,
    J7_KNOTS_C,
    J7_PROFILES,
    J7Drift,
    J7Load,
    corrected_tcp_wrench,
    drift_since_reference_n,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "clients/dfc_policy_client/src"))
sys.path.insert(0, str(ROOT / "scripts"))
import check_wrist_drift as check
import publish_wrist_drift as publish
from dfc_policy_client import Samples

del sys.path[:2]


def test_causal_filter_and_tare_preserve_history_and_all_other_components():
    model = J7Drift()
    wrench = np.arange(6.0)
    wrench.setflags(write=False)
    with pytest.raises(ValueError, match="history"):
        model.mark_zero()
    model.update(0, 26.0)
    model.update(10, 36.0)
    assert model.filtered_c == 26
    with pytest.raises(ValueError, match="reference"):
        model.corrected(wrench)
    model.mark_zero()
    model.update(610, 36.0)
    expected = 36 - 10 * np.exp(-1)
    assert model.filtered_c == pytest.approx(expected)
    corrected = model.corrected(wrench)
    manual = wrench.copy()
    # Left curve: 26 C to about 32.3 C crosses the 30 C knot.
    manual[2] -= (0.866 - 1.292) + (0.475 - 0.866) / 6 * (expected - 30)
    np.testing.assert_allclose(corrected, manual)
    model.mark_zero()
    np.testing.assert_array_equal(model.corrected(wrench), wrench)
    model.update(1210, 36.0)
    assert model.filtered_c == pytest.approx(36 - 10 * np.exp(-2))
    with pytest.raises(ValueError, match="advancing"):
        model.update(1210, 40.0)
    with pytest.raises(ValueError):
        model.update(1211, np.nan)


def test_wrist_profiles_use_different_curves_and_independent_references():
    left, right = J7Drift("left"), J7Drift("right")
    with pytest.raises(ValueError, match="unknown"):
        J7Drift("middle")
    for model in (left, right):
        model.update(0, 25.0)
        model.mark_zero()
        model.update(1, 35.0)
        model.update(601, 35.0)
    now = 25 + 10 * (1 - np.exp(-1.0))
    assert 30 < now < 36
    # From 25 C on the first segment to between the 30 C and 36 C knots.
    assert left.shift_n == pytest.approx(
        0.866 + (0.475 - 0.866) / 6 * (now - 30) - (1.824 + (1.292 - 1.824) / 3 * 2)
    )
    assert right.shift_n == pytest.approx(
        0.906 + (0.292 - 0.906) / 6 * (now - 30) - (2.402 + (1.427 - 2.402) / 3 * 2)
    )
    right.mark_zero()
    assert right.shift_n == 0 and left.shift_n != 0
    assert left.profile.serial == "Rizon4s-062841"
    assert right.profile.serial == "Rizon4s-062837"


@pytest.mark.parametrize("side", ["left", "right"])
def test_drift_curve_meets_its_knots_and_continues_past_both_ends(side):
    profile = J7_PROFILES[side]
    assert len(profile.curve_n) == len(J7_KNOTS_C) and profile.curve_n[-1] == 0
    for knot, value in zip(J7_KNOTS_C, profile.curve_n):
        assert profile.bias_n(knot) == pytest.approx(value)
    # A warmer wrist always reads lower, inside and outside the fitted range.
    readings = [profile.bias_n(c) for c in np.arange(15.0, 50.5, 0.5)]
    assert np.all(np.diff(readings) < 0)
    cold = (profile.curve_n[1] - profile.curve_n[0]) / 3
    warm = (profile.curve_n[-1] - profile.curve_n[-2]) / 6
    assert profile.bias_n(20.0) == pytest.approx(profile.curve_n[0] - 3 * cold)
    assert profile.bias_n(45.0) == pytest.approx(3 * warm)
    # A zero at boot leaves about -1.8 N (left) and -2.4 N (right) once warm.
    model = J7Drift(side)
    model.update(0, 23.0)
    model.mark_zero()
    model.update(1, 42.0)
    model.update(1e6, 42.0)
    assert model.shift_n == pytest.approx(-profile.curve_n[0], abs=1e-6)


def confirmed(side="left"):
    monitor = publish.Monitor(side)
    monitor.observe_zero("done", 1.0)
    # A session that already says "done" does not establish a reference.
    assert monitor.update(10**9, 21.0, 25.0, 4.0, np.zeros(6))[1] is None
    monitor.observe_zero("running", 2.0)
    assert monitor.update(2 * 10**9, 22.0, 35.0, 4.0, np.zeros(6))[1] is None
    monitor.observe_zero("done", 3.0)
    for i in range(20):
        data = monitor.update(
            3 * 10**9 + i * 5_000_000, 23 + i * 0.005, 35.0, 5.0, np.zeros(6)
        )
        assert (data[1] is not None) == (i == 19)
    assert 25 < monitor.model.reference_c < 26
    return monitor


def test_offset_step_tare_and_controller_clock():
    monitor = confirmed()
    status, corrected = monitor.update(4 * 10**9, 24.0, 35.0, 5.0, np.arange(6.0))
    assert status[0] == 1 and status[3] < 0
    assert corrected[2] == 2 - status[3]
    assert monitor.update(4_005_000_000, 24.0, 35.0, 5.0, np.zeros(6)) is None
    for i in range(3):
        status, corrected = monitor.update(
            4_010_000_000 + i * 5_000_000, 24.01 + i * 0.005, 35.0, 5.004, np.zeros(6)
        )
        assert status[0] == 0 and corrected is None
    assert monitor.model.reference_c is None
    monitor = confirmed()
    monitor.observe_zero("failed", 4.0)
    assert monitor.model.reference_c is None
    monitor = confirmed()
    monitor.observe_zero("running", 4.0)
    assert monitor.update(4 * 10**9, 24.0, 35.0, 5.0, np.zeros(6))[1] is None
    monitor.observe_zero("done", 5.0)
    for i in range(20):
        data = monitor.update(
            5 * 10**9 + i * 5_000_000, 25 + i * 0.005, 35.0, 5.003, np.ones(6)
        )
    np.testing.assert_array_equal(data[1], np.ones(6))
    assert 25 < monitor.model.reference_c < 26


@pytest.mark.parametrize("wall,controller", [(4, 12.0), (4, 50.0), (12, 32.0)])
def test_discontinuity_drops_tare(wall, controller):
    monitor = confirmed()
    assert monitor.update(wall * 10**9, controller, 27.0, 5.0, np.zeros(6))[1] is None
    assert monitor.model.filtered_c == 27 and monitor.model.reference_c is None


def test_recent_history_requires_matching_run_clock_and_offset(tmp_path, monkeypatch):
    monkeypatch.setattr(publish.time, "monotonic", lambda: 100.0)
    info = {
        "run_id": "run",
        "time_s": 90.0,
        "robot_s": 80.0,
        "last_c": 34.0,
        "filtered_c": 32.0,
        "reference_c": 31.0,
        "offset": 4.9,
    }
    path = tmp_path / "j7-history.json"
    path.write_text(json.dumps(info))
    for run, clock, offset, expected in [
        ("run", 90.0, 4.9, True),
        ("other", 90.0, 4.9, False),
        ("run", 85.0, 4.9, False),
        ("run", 90.0, 5.0, False),
    ]:
        monitor = publish.Monitor()
        monitor.restore(path, run)
        monitor.observe_zero("done", 100.0)
        for i in range(publish.CONFIRM_SAMPLES):
            result = monitor.update(
                100 * 10**9 + i * 5_000_000, clock + i / 200, 34.0, offset, np.zeros(6)
            )
            if i < publish.CONFIRM_SAMPLES - 1:
                assert result[1] is None
        assert (result[1] is not None) == expected


def test_restart_preserves_only_verifiable_history(tmp_path, monkeypatch):
    path = tmp_path / "j7-history.json"
    monkeypatch.setattr(publish.time, "monotonic", lambda: 4.0)
    original = confirmed()
    original.checkpoint(path, "previous")
    saved = json.loads(path.read_text())
    for changes in [
        {"boot_id": "other"},
        {"model_id": "other"},
        {"time_s": -21.0},
        {"time_s": 4.1},
        {"filtered_c": float("nan")},
    ]:
        path.write_text(json.dumps(saved | changes))
        monitor = publish.Monitor()
        monitor.restore(path, "new")
        assert monitor.model.time_s is None

    path.write_text(json.dumps(saved))
    for offset, expected in [(5.0, True), (0.0, False), (5.002, False)]:
        monitor = publish.Monitor()
        monitor.restore(path, "new")
        for i in range(20):
            t = 4 + i / 200
            monitor.observe_zero(None, t)
            status, corrected = monitor.update(
                round(t * 1e9), 20 + t, 35, offset, np.zeros(6)
            )
            assert (corrected is not None) == (expected and i == 19)
        assert (monitor.model.reference_c is not None) == expected
        assert saved["filtered_c"] < status[1] < 26
        if expected:
            assert status[2] == original.model.reference_c

    # Even a transient disagreement during verification rejects the old tare.
    monitor = publish.Monitor()
    monitor.restore(path, "new")
    for i in range(60):
        t = 4 + i / 200
        assert (
            monitor.update(round(t * 1e9), 20 + t, 35, 0 if i == 8 else 5, np.zeros(6))[
                1
            ]
            is None
        )
    assert monitor.model.reference_c is None
    # Save the EMA without a tare. No subsequent status alone can revive one.
    monitor.checkpoint(path, "new")
    monkeypatch.setattr(publish.time, "monotonic", lambda: 6.0)
    resumed = publish.Monitor()
    resumed.restore(path, "new")
    resumed.observe_zero("done", 6)
    assert resumed.model.filtered_c == monitor.model.filtered_c
    assert resumed.update(6_000_000_000, 26, 35, 5, np.zeros(6))[1] is None


def test_ambiguous_offset_does_not_identify_a_new_session(tmp_path, monkeypatch):
    path = tmp_path / "j7-history.json"
    monkeypatch.setattr(publish.time, "monotonic", lambda: 4.0)
    original = confirmed()
    original.offset = 0.0
    original.checkpoint(path, "previous")
    monitor = publish.Monitor()
    monitor.restore(path, "new")
    assert monitor.model.reference_c is None
    assert monitor.model.filtered_c == original.model.filtered_c


@pytest.mark.parametrize("side,other", [("left", "right"), ("right", "left")])
def test_reference_never_crosses_arms(tmp_path, monkeypatch, side, other):
    monkeypatch.setattr(publish.time, "monotonic", lambda: 4.0)
    path = tmp_path / "state.json"
    original = confirmed(side)
    original.checkpoint(path, "run")
    wrong = publish.Monitor(other)
    wrong.restore(path, "run")
    assert wrong.model.time_s is None
    right = publish.Monitor(side)
    right.restore(path, "run")
    assert right.model.reference_c == original.model.reference_c
    assert right.verify == publish.CONFIRM_SAMPLES
    data = json.loads(path.read_text())
    data.pop("model_id")
    data.pop("boot_id")
    path.write_text(json.dumps(data))
    unlabelled = publish.Monitor("right")
    unlabelled.restore(path, "run")
    assert unlabelled.model.time_s is None


def test_disconnect_prevents_legacy_reference_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(publish.time, "monotonic", lambda: 4.0)
    path = tmp_path / "j7-history-left.json"
    original = confirmed()
    original.checkpoint(tmp_path / "j7-history.json", "run")
    original.reset()
    original.checkpoint(path, "run")
    assert path.exists()
    resumed = publish.Monitor("left")
    resumed.restore(path, "run")
    assert resumed.model.reference_c is None and resumed.model.time_s is None


def test_persistent_load_never_becomes_a_new_zero():
    monitor = confirmed()
    reference = monitor.model.reference_c
    tick = 0

    def feed(n, z, speed=0):
        nonlocal tick
        for _ in range(n):
            tick += 1
            t = 4 + tick / 200
            wrench = np.array([1.0, -2.0, z, 0.1, -0.2, 0.3])
            status, corrected = monitor.update(
                round(t * 1e9), 20 + t, 35, 5, wrench, speed
            )
            assert status[0] == 1 and status[2] == reference
            assert corrected[2] == z - status[3]
            assert np.array_equal(corrected[[0, 1, 3, 4, 5]], wrench[[0, 1, 3, 4, 5]])
        return monitor.load_status

    assert feed(39, 0)[0] == J7Load.UNKNOWN
    assert feed(441, 0)[0] == J7Load.QUIET
    assert feed(1, 7.34)[0] == J7Load.DISTURBED
    assert feed(39, 7.34)[2] == pytest.approx(7.34, abs=0.001)
    assert feed(40, 0.32)[0] == J7Load.DISTURBED
    assert feed(2040, 0.32)[0] == J7Load.PERSISTENT
    assert feed(1, 0.32, speed=0.03)[0] == J7Load.DISTURBED
    assert feed(479, 0)[0] == J7Load.QUIET
    assert feed(1, 0, speed=0.03)[0] == J7Load.DISTURBED
    assert feed(2399, -0.4)[0] == J7Load.PERSISTENT
    monitor.observe_zero("running", 40)
    assert monitor.update(40_000_000_000, 60, 35, 5, np.zeros(6))[1] is None
    assert monitor.load_status[0] == J7Load.UNKNOWN


def test_load_monitor_requires_continuity_and_rejects_moving_arm():
    load = J7Load()
    for i in range(500):
        state = load.update(i / 200, 0.03, 0)
    assert state[0] == load.QUIET
    assert load.update(3, 0.03, 0)[0] == load.UNKNOWN
    for i in range(1, 2500):
        assert load.update(3 + i / 200, 0.42, 0.03)[0] in (load.UNKNOWN, load.DISTURBED)
    with pytest.raises(ValueError):
        load.update(16, np.nan, 0)


def test_derived_readings_match_source_timestamps(monkeypatch):
    rings = fake_rings()
    monkeypatch.setattr(publish.time, "monotonic_ns", lambda: 320_000_000)
    rows = list(publish.samples(rings, 299_000_000))
    assert [r[0] for r in rows] == [300_000_000, 305_000_000, 310_000_000, 315_000_000]
    assert rows[-1][3] == pytest.approx(15.0 - 9.81 * 1.231185436)
    rings.arrays["left/ft_sensor_raw"][-1, 2] = 9.0
    rings.arrays["left/wrench_tcp_raw"][-1, 2] = -6.0
    assert next(iter(publish.samples(rings, 310_000_000)))[3] == rows[-1][3]
    rings.arrays.update(
        {k.replace("left/", "right/"): v.copy() for k, v in rings.arrays.items()}
    )
    rings.arrays["right/temperature"][:, 6] = 42
    right = next(iter(publish.samples(rings, 310_000_000, "right")))
    assert right[2] == 42
    assert right[3] == pytest.approx(15.0 - 9.81 * 1.223860383)


def test_two_publishers_migrate_only_left_and_handle_independent_loss(
    tmp_path, monkeypatch
):
    emitted = {}

    def writer(spec, run, registry):
        emitted[spec.name] = []
        return SimpleNamespace(
            write=lambda vec, t: emitted[spec.name].append((t, tuple(vec))),
            close=lambda: None,
            unlink=lambda: None,
        )

    monkeypatch.setattr(publish.StreamWriter, "create", writer)
    t = 4.0
    monkeypatch.setattr(publish.time, "monotonic", lambda: t)
    monkeypatch.setattr(publish.time, "monotonic_ns", lambda: round(t * 1e9))
    confirmed().checkpoint(tmp_path / "j7-history.json", "run")
    state = {"arms_down": [], "force_zero": {"status": "done"}}
    registry = publish.StreamRegistry(tmp_path, "run")

    def readings(streams, after_ns, side):
        if side == "left" and streams == "missing":
            raise KeyError("no left telemetry")
        temp, offset, fz = (31, 5, 0.02) if side == "left" else (42, 2, -0.32)
        for i in range(1, 21):
            ts = t + i / 200
            yield (
                round(ts * 1e9),
                ts + 20,
                temp,
                offset,
                np.array([1, 2, fz, 4, 5, 6]),
                0.0,
            )

    monkeypatch.setattr(publish, "samples", readings)
    with ExitStack() as stack:
        left, right = [
            publish.ArmPublisher(s, tmp_path, registry, stack)
            for s in ("left", "right")
        ]

        def poll(streams=None):
            nonlocal t
            for publisher in (left, right):
                publisher.poll(streams, state)
            t += 0.1

        poll()
        assert len(emitted["left/wrench_tcp_j7"]) == 1
        assert emitted["right/j7_drift"][-1][1] == (0, 42, 0, 0)
        assert not emitted["right/wrench_tcp_j7"]
        assert left.checkpoint != right.checkpoint
        state["force_zero"]["status"] = "running"
        poll()
        assert emitted["left/j7_drift"][-1][1][0] == 0
        assert emitted["right/j7_load"][-1][1][0] == 0
        state["force_zero"]["status"] = "done"
        poll()
        assert emitted["right/wrench_tcp_j7"][-1][1] == (1, 2, -0.32, 4, 5, 6)
        assert right.monitor.model.reference_c == 42
        assert left.monitor.model.reference_c < 26
        for _ in range(108):
            poll()
        assert emitted["left/j7_load"][-1][1][0] == J7Load.QUIET
        assert emitted["right/j7_load"][-1][1][0] == J7Load.PERSISTENT
        count = len(emitted["right/wrench_tcp_j7"])
        poll("missing")
        assert len(emitted["right/wrench_tcp_j7"]) == count + 20
        state["arms_down"] = ["flexiv:right"]
        poll()
        assert emitted["right/j7_drift"][-1][1][0] == 0
        assert emitted["left/j7_drift"][-1][1][0] == 1
        state["arms_down"] = []
        poll()
        assert right.monitor.model.reference_c is None
        assert len(emitted["right/wrench_tcp_j7"]) == count + 20
    assert json.loads(left.checkpoint.read_text())["reference_c"] is not None
    assert json.loads(right.checkpoint.read_text())["reference_c"] is None


def test_tare_only_resets_baseline_and_only_local_z_changes():
    tau = TIME_CONSTANT_S
    w = np.arange(18.0).reshape(3, 6)
    w.setflags(write=False)
    out = corrected_tcp_wrench(
        w, age_s=[tau, 2 * tau, 2 * tau], zero_age_s=[tau, tau, 2 * tau]
    )
    expected = w.copy()
    expected[1, 2] += AMPLITUDE_N * (np.exp(-1.0) - np.exp(-2.0))
    np.testing.assert_allclose(out, expected)
    assert not np.shares_memory(out, w)
    assert abs(drift_since_reference_n(20000, 18000)) < 0.01
    assert drift_since_reference_n(2000, 0) < -0.8
    assert corrected_tcp_wrench(w[0], age_s=1, zero_age_s=0).shape == (6,)


@pytest.mark.parametrize(
    "age,zero", [(0, 1), (1, -1), (np.nan, 0), (np.inf, 2), ([1, 2], 0)]
)
def test_invalid_age(age, zero):
    with pytest.raises(ValueError):
        corrected_tcp_wrench(np.zeros(6), age_s=age, zero_age_s=zero)


def fake_rings():
    ns = np.arange(64) * 5_000_000
    fields = {
        "robot_timestamp": np.stack([np.zeros(64), ns], axis=1),
        "temperature": [25.0] * 7,
        "flange_pose": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        "dq": [0.0] * 7,
        "ft_sensor_raw": [0.0, 0.0, 15.0, 0.0, 0.0, 0.0],
        "gripper": [0.03, 0.0, 0.0],
        "wrench_tcp": [0.0] * 6,
        "wrench_tcp_raw": [0.0] * 6,
    }
    arrays = {
        "left/" + k: np.broadcast_to(v, (64, np.shape(v)[-1])).copy()
        for k, v in fields.items()
    }

    def last(name, count):
        return Samples(arrays[name][-count:], ns[-count:], np.arange(64)[-count:])

    return SimpleNamespace(last=last, arrays=arrays)


def test_republished_frozen_state_and_active_arm():
    rings = fake_rings()
    row = check.window(rings, 320_000_000)
    assert row["extra_z_N"] == pytest.approx(15.0 - 9.81 * check.LEFT_GN01_KG)
    assert row["static"] and check.cool(row)
    rings.arrays["left/dq"][-1, 0] = 0.1
    assert not check.window(rings, 320_000_000)["static"]
    with pytest.raises(ValueError, match="stale"):
        check.window(rings, 900_000_000)
    rings.arrays["left/robot_timestamp"][:] = 0.0
    with pytest.raises(ValueError, match="controller timestamp"):
        check.window(rings, 320_000_000)


def test_gripper_width_changes_disqualify_a_window_even_with_zero_speed():
    rings = fake_rings()
    gripper = rings.arrays["left/gripper"]
    gripper[:, 2] = 1.0  # The hardware may leave this asserted at a fixed width.
    assert check.window(rings, 320_000_000)["static"]
    gripper[-1, 0] += 0.001
    assert not check.window(rings, 320_000_000)["static"]
    gripper[-1, 0] = np.nan
    assert not check.window(rings, 320_000_000)["static"]


@pytest.mark.parametrize("sim,age", [(True, 0), (False, 60)])
def test_sim_and_expired_session_are_skipped_before_reading(tmp_path, sim, age):
    session = {
        "sim": sim,
        "rig": "bimanual",
        "arms_down": [],
        "heartbeat_ts": check.time.time() - age,
    }
    (tmp_path / "session.json").write_text(json.dumps(session))
    with pytest.raises(ValueError, match="no current physical"):
        check.observe(tmp_path)


def sample(t):
    age = max(t - check.ORIGIN_DELAY_S, 0)
    temp = 25 + min(12, age / 500)
    return {
        "t_s": t,
        "robot_s": t + 50,
        "run": "a",
        "static": True,
        "mean_C": temp,
        "joints_C": [temp] * 7,
        "position_m": [0.0] * 3,
        "quat": [1.0, 0.0, 0.0, 0.0],
        "width_m": 0.03,
        "extra_z_N": 4.0 + float(drift_since_reference_n(age, 0)),
        "tcp_z_N": 10.0 if age < 3600 else -1.0,
    }


def test_matching_and_coverage():
    series = [sample(t) for t in range(0, 7500, 10)]
    assert not check.cool(series[-1])
    assert not check.continuous(series[0], dict(series[1], run="b"))
    assert not check.continuous(series[0], dict(series[1], robot_s=0))
    assert not check.continuous(series[0], series[11])
    for change in (
        {"static": False},
        {"width_m": 0.05},
        {"position_m": [0.0, 0.0, 0.03]},
        {"quat": [0.0, 1.0, 0.0, 0.0]},
    ):
        assert not check.matches(series[0], dict(series[0], **change))
    assert check.score(series[:85])["coverage"] == "inconclusive"
    result = check.score(series)
    assert result["coverage"] == "sufficient"
    assert result["unchanged_rms_N"] > 1.0
    assert result["elapsed_rms_N"] < 1e-12


def test_one_capture_does_not_mix_restarts(tmp_path, monkeypatch):
    readings = iter(
        [
            sample(8000),
            sample(0),
            sample(10),
            sample(20),
            sample(30),
            dict(sample(40), run="b"),
        ]
    )
    monkeypatch.setattr(check, "observe", lambda _: next(readings))
    monkeypatch.setattr(check.time, "sleep", lambda _: None)
    out = tmp_path / "observation"
    check.watch(tmp_path, out)
    data = [json.loads(s) for s in (out / "samples.jsonl").read_text().splitlines()]
    assert [r["t_s"] for r in data] == [0, 10, 20, 30]
    assert json.loads((out / "summary.json").read_text())["coverage"] != "sufficient"
