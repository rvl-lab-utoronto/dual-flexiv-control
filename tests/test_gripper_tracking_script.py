"""Pure-logic tests for the standalone gripper tracking diagnostic."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gripper_tracking_test.py"


def _load():
    spec = importlib.util.spec_from_file_location("gripper_tracking_test", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tracking = _load()


def test_diagnostic_defaults_to_100_hz_and_one_metre_per_second():
    args = tracking.parse_args([])
    assert args.rate == pytest.approx(100.0)
    assert args.duration == pytest.approx(2.0)
    assert args.velocity == pytest.approx(1.0)


def test_fractional_close_target_is_bounded_and_labeled():
    args = tracking.parse_args(["--close-fraction", "0.1"])
    assert args.close_fraction == pytest.approx(0.1)
    assert tracking._target_label(args) == "10% closed"

    with pytest.raises(SystemExit):
        tracking.parse_args(["--close-fraction", "1.1"])
    with pytest.raises(SystemExit):
        tracking.parse_args(["--open", "--close-fraction", "0.1"])


def test_tracking_sends_exactly_one_move_after_baseline(monkeypatch):
    clock = {"ns": 0}

    def now_ns():
        clock["ns"] += 1_000
        return clock["ns"]

    def sleep_until(deadline_ns, _spin_margin_s):
        clock["ns"] = max(clock["ns"], deadline_ns)

    monkeypatch.setattr(tracking.time, "perf_counter_ns", now_ns)
    monkeypatch.setattr(tracking, "_sleep_until_ns", sleep_until)

    class FakeGripper:
        def __init__(self):
            self.moves = []

        def Move(self, width, velocity, force):
            self.moves.append((width, velocity, force))

        def states(self):
            return SimpleNamespace(width=0.0, force=0.0, is_moving=False)

    gripper = FakeGripper()
    samples, errors = tracking.run_tracking(
        gripper,
        target_width_m=0.0,
        velocity_m_s=1.0,
        force_n=20.0,
        rate_hz=100.0,
        baseline_s=0.02,
        duration_s=0.065,
        spin_margin_s=0.0,
        max_errors=10,
    )
    assert errors == []
    assert [move[0] for move in gripper.moves] == pytest.approx([0.0])
    assert sum(row["command_sent"] for row in samples) == 1
    assert len(samples) > len(gripper.moves)
    assert any(row["feedback_time_s"] < 0.0 for row in samples)
    assert any(row["feedback_time_s"] >= 0.0 for row in samples)


def test_summary_reports_rate_latency_and_flat_feedback():
    rows = []
    for index in range(3):
        rows.append({
            "command_time_s": index * 0.002,
            "feedback_time_s": index * 0.002,
            "actual_width_m": 0.0,
            "move_call_ms": 0.25 + index * 0.1,
            "states_call_ms": 0.50,
            "tick_lateness_ms": 0.01,
            "command_sent": int(index == 0),
            "move_ok": 1,
            "states_ok": 1,
        })
    summary = tracking.summarize_samples(
        rows,
        requested_rate_hz=500.0,
        open_width_m=0.1,
        closed_width_m=0.0,
        errors=[],
    )
    assert summary["achieved_rate_hz"] == pytest.approx(500.0)
    assert summary["move_call_ms"]["median"] == pytest.approx(0.35)
    assert summary["feedback_span_m"] == 0.0
    assert summary["feedback_usable"] is False
    assert summary["move_mutex_probe"]["active"] is False


def test_tracking_records_mutex_probe_only_around_move(monkeypatch):
    clock = {"ns": 0}

    def now_ns():
        clock["ns"] += 1_000
        return clock["ns"]

    def sleep_until(deadline_ns, _spin_margin_s):
        clock["ns"] = max(clock["ns"], deadline_ns)

    monkeypatch.setattr(tracking.time, "perf_counter_ns", now_ns)
    monkeypatch.setattr(tracking, "_sleep_until_ns", sleep_until)

    class FakeProbe:
        def __init__(self):
            self.calls = []

        def begin(self):
            self.calls.append("begin")

        def end(self):
            self.calls.append("end")
            return {
                "lock_calls": 3,
                "wait_ns": 1_250,
                "max_wait_ns": 750,
                "completed_holds": 3,
                "max_hold_ns": 2_500_000,
                "dropped_events": 0,
            }

    class FakeGripper:
        def Move(self, _width, _velocity, _force):
            pass

        def states(self):
            return SimpleNamespace(width=0.0, force=0.0, is_moving=False)

    probe = FakeProbe()
    samples, errors = tracking.run_tracking(
        FakeGripper(),
        target_width_m=0.0,
        velocity_m_s=1.0,
        force_n=20.0,
        rate_hz=100.0,
        baseline_s=0.01,
        duration_s=0.03,
        spin_margin_s=0.0,
        max_errors=10,
        mutex_probe=probe,
    )

    assert errors == []
    assert probe.calls == ["begin", "end"]
    command = next(row for row in samples if row["command_sent"])
    assert command["move_mutex_lock_calls"] == 3
    assert command["move_mutex_wait_ms"] == pytest.approx(0.00125)
    assert command["move_mutex_max_wait_ms"] == pytest.approx(0.00075)
    assert command["move_mutex_max_hold_ms"] == pytest.approx(2.5)


def test_write_outputs_creates_csv_summary_and_offline_plot(tmp_path):
    pytest.importorskip("plotly")
    rows = [{
        "index": 0,
        "scheduled_s": 0.0,
        "command_time_s": 0.0,
        "feedback_time_s": 0.001,
        "command_width_m": 0.1,
        "actual_width_m": 0.09,
        "actual_force_n": 0.0,
        "is_moving": 1,
        "move_call_ms": 0.4,
        "states_call_ms": 0.5,
        "tick_interval_ms": float("nan"),
        "tick_lateness_ms": 0.01,
        "command_sent": 1,
        "move_ok": 1,
        "states_ok": 1,
    }]
    summary = tracking.summarize_samples(
        rows,
        requested_rate_hz=500.0,
        open_width_m=0.1,
        closed_width_m=0.0,
        errors=[],
    )
    csv_path, summary_path, plot_path = tracking.write_outputs(tmp_path, rows, summary)
    assert "command_width_m" in csv_path.read_text()
    assert '"requested_rate_hz": 500.0' in summary_path.read_text()
    plot = plot_path.read_text()
    assert "plotly" in plot.lower()
    assert "Move requested" in plot
    assert "received position" in plot
