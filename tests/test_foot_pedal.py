"""Hardware-free tests for the Linux foot-pedal event decoder."""

from __future__ import annotations


def test_pedal_distinguishes_double_tap_and_ignores_repeat(monkeypatch):
    from dual_flexiv_control.dashboard import foot_pedal

    taps = []
    doubles = []
    times = iter((1.0, 1.1, 2.0))
    monkeypatch.setattr(foot_pedal.time, "monotonic", lambda: next(times))
    monitor = foot_pedal.FootPedalMonitor(
        lambda: taps.append("tap"),
        on_double_tap=lambda: doubles.append("double"),
        autostart=False,
    )

    monitor._handle_event(0, 48, 1)   # non-key event
    monitor._handle_event(1, 48, 1)   # press
    monitor._handle_event(1, 48, 2)   # repeat
    monitor._handle_event(1, 48, 0)   # release
    monitor._handle_event(1, 48, 1)   # second press: double tap
    monitor._handle_event(1, 48, 0)
    monitor._handle_event(1, 48, 1)   # new single-tap window

    assert taps == ["tap", "tap"]
    assert doubles == ["double"]


def test_pedal_callback_failure_does_not_escape(caplog):
    from dual_flexiv_control.dashboard import foot_pedal

    def fail():
        raise RuntimeError("callback broke")

    monitor = foot_pedal.FootPedalMonitor(fail, autostart=False)
    monitor._handle_event(1, 48, 1)

    assert "foot pedal action failed" in caplog.text
