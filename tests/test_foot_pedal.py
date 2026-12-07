"""Hardware-free tests for the Linux foot-pedal gesture decoder."""

from __future__ import annotations

import pytest

PRESS, RELEASE, REPEAT = 1, 0, 2
KEY = 1


class _Clock:
    def __init__(self):
        self.now = 10.0

    def __call__(self):
        return self.now


@pytest.fixture
def pedal(monkeypatch):
    from dual_flexiv_control.dashboard import foot_pedal

    clock = _Clock()
    monkeypatch.setattr(foot_pedal.time, "monotonic", clock)
    events = []
    monitor = foot_pedal.FootPedalMonitor(
        lambda: events.append("short"),
        on_long_press=lambda: events.append("long"),
        autostart=False,
    )
    return monitor, clock, events


def test_quick_press_is_a_short_press_on_release(pedal):
    monitor, clock, events = pedal
    monitor._handle_event(0, 48, PRESS)        # non-key event
    monitor._handle_event(KEY, 48, PRESS)
    monitor._handle_event(KEY, 48, REPEAT)      # kernel key repeat
    clock.now += 0.2
    monitor._fire_due(clock.now)
    assert events == []
    monitor._handle_event(KEY, 48, RELEASE)
    assert events == ["short"]


def test_held_press_fires_long_while_still_held_and_release_adds_nothing(pedal):
    monitor, clock, events = pedal
    monitor._handle_event(KEY, 48, PRESS)
    clock.now += 0.49
    monitor._fire_due(clock.now)
    assert events == []
    clock.now += 0.02
    monitor._fire_due(clock.now)
    assert events == ["long"]
    clock.now += 1.0
    monitor._handle_event(KEY, 48, RELEASE)
    monitor._fire_due(clock.now)
    assert events == ["long"]


def test_contact_bounce_neither_splits_nor_shortens_a_press(pedal):
    monitor, clock, events = pedal
    monitor._handle_event(KEY, 48, PRESS)
    clock.now += 0.01
    monitor._handle_event(KEY, 48, RELEASE)     # bounce: too soon to count
    clock.now += 0.01
    monitor._handle_event(KEY, 48, PRESS)       # same physical press
    assert events == []
    clock.now += 0.6
    monitor._fire_due(clock.now)
    assert events == ["long"]


def test_a_bounced_quick_tap_still_resolves_to_one_short_press(pedal):
    monitor, clock, events = pedal
    monitor._handle_event(KEY, 48, PRESS)
    clock.now += 0.02
    monitor._handle_event(KEY, 48, RELEASE)
    assert monitor._gesture_deadline() == pytest.approx(10.08)
    clock.now += 0.1
    monitor._fire_due(clock.now)
    assert events == ["short"]


def test_pedal_callback_failure_does_not_escape(caplog, monkeypatch):
    from dual_flexiv_control.dashboard import foot_pedal

    clock = _Clock()
    monkeypatch.setattr(foot_pedal.time, "monotonic", clock)

    def fail():
        raise RuntimeError("callback broke")

    monitor = foot_pedal.FootPedalMonitor(fail, autostart=False)
    monitor._handle_event(KEY, 48, PRESS)
    clock.now += 0.2
    monitor._handle_event(KEY, 48, RELEASE)
    assert "foot pedal action failed" in caplog.text
    # No long-press callback configured: a long hold is simply ignored.
    monitor._handle_event(KEY, 48, PRESS)
    clock.now += 1.0
    monitor._fire_due(clock.now)
