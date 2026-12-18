"""Deterministic command clock, real validation worker, no sockets or hardware."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.configs import StreamPolicyCfg
from dual_flexiv_control.policy.lookahead import TargetWindow
from dual_flexiv_control.policy.stream_gateway import SkillGateway


def until(predicate):
    deadline = time.monotonic() + 2
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.001)


@pytest.fixture
def stream():
    now = 1_000_000_000
    origin = {"right": np.array([0.])}
    state = SimpleNamespace(checks=[], release=threading.Event(), pause=None, fault=None)

    def check(q, previous):
        assert threading.current_thread().name == "dfc-collision"
        value = q["right"][0]
        state.checks.append((previous["right"][0], value))
        if value == state.pause:
            assert state.release.wait(3)
        if value == state.fault:
            return "collision with table"

    g = SkillGateway("unused", skill="test", continuous=True, sides=["right"],
                     dof={"right": 1}, gripper_sides=["right"], max_age_ms=50,
                     command_rate_hz=200, clock=lambda: now,
                     workspace_gate=SimpleNamespace(check=check))
    g.connected_ns = now
    g.lookahead = w = TargetWindow(g, origin, rate_hz=100, capacity=3)
    state.gateway, state.window = g, w

    def send(ticket, value, epoch=0):
        g._on_target({"t_ns": now, "q": {"right": [value]}, "order": [epoch, ticket],
                      "gripper": {"right": value / 10}, "gripper_force": {"right": value + 1}})

    def poll(ms=0):
        nonlocal now
        now += int(ms * 1e6)
        return g.for_dispatch(g.accepted - 1, {})

    state.send, state.poll = send, poll
    w.start()
    try:
        yield state
    finally:
        state.release.set()
        g.close()
        assert not w._checker.is_alive() and not w._writer.is_alive()


def test_checked_prefix_is_ordered_paced_and_acknowledged_only_after_post(stream):
    s, w, g = stream, stream.window, stream.gateway
    s.pause = 2
    for i in (1, 2, 3):
        s.send(i, i)
    until(lambda: len(s.checks) == 2)
    first = s.poll()
    assert first.gripper == {"right": 0.1} and first.gripper_force == {"right": 2}
    assert w.order == (0, 0) and g.accepted == 0
    w.posted(first)
    assert w.order == (0, 1)
    assert s.poll(10) is None  # checker is blocked, command thread can still repost
    s.release.set()
    until(lambda: w.stats()["peak_ready"] == 2)
    second = s.poll(15)
    assert second.seq == 1 and second.q["right"][0] == 2
    w.posted(second)
    assert s.poll(5) is None  # no catch-up burst
    third = s.poll(5)
    assert third.seq == 2 and third.gripper == {"right": 0.3}
    w.posted(third)
    assert s.checks == [(0, 1), (1, 2), (2, 3)]
    assert w.order == (0, 3) and g.accepted == 3


def test_expiry_invalidates_checked_pending_and_in_flight_rows(stream):
    s, w, g = stream, stream.window, stream.gateway
    s.send(1, 1)
    until(lambda: w.stats()["peak_ready"] == 1)
    w.posted(s.poll())
    s.pause = 3
    s.send(2, 2)
    s.send(3, 3)
    until(lambda: len(s.checks) == 3)
    assert s.poll(51) is None
    assert g.silence_s() == pytest.approx(0.051)
    assert w.order == (1, 1) and w.stats()["discarded"] == 2
    s.send(4, 4)  # still in transit when the old window expired
    s.send(2, 5, epoch=1)
    s.release.set()
    until(lambda: w._ready == 1)
    target = s.poll()
    assert target.seq == 1 and target.q["right"][0] == 5
    w.posted(target)
    assert s.checks == [(0, 1), (1, 2), (2, 3), (1, 5)]
    assert w.order == (1, 2) and g.late == 1 and not g.rejected


def test_already_stale_on_arrival_never_enters_the_collision_model(stream):
    g = stream.gateway
    g._on_target({"q": {"right": [2.]}, "t_ns": g._clock() - 51_000_000, "order": [0, 1]})
    assert stream.poll() is None
    stream.send(1, 1, epoch=1)
    until(lambda: stream.window._ready == 1)
    assert stream.checks == [(0, 1)]
    assert stream.poll().q["right"][0] == 1


def test_invalidated_collision_cannot_be_bypassed_by_timing_out(stream):
    s = stream
    s.fault = s.pause = 1
    s.send(1, 1)
    until(lambda: len(s.checks) == 1)
    assert s.poll(51) is None
    s.send(1, 2, epoch=1)
    s.release.set()
    until(lambda: s.gateway.blocked)
    assert s.poll() is None
    assert s.checks == [(0, 1)]


@pytest.mark.parametrize("fault", ["collision", "disconnect", "done", "stop"])
def test_fault_prevents_dispatch_of_queued_motion(stream, fault):
    s, g = stream, stream.gateway
    s.fault = 2 if fault == "collision" else None
    s.send(1, 1)
    s.send(2, 2)
    if fault == "collision":
        until(lambda: g.rejected)
        assert g.blocked == "collision with table"
    else:
        until(lambda: s.window._ready == 2)
        if fault == "disconnect":
            g._lost = "gone"
        elif fault == "stop":
            g.end("stopped")
        else:
            g._done = {"success": False}
    assert s.poll() is None and not g.accepted


@pytest.mark.parametrize("fault", ["overflow", "order", "jump", "invalid"])
def test_invalid_sequence_fails_closed(stream, fault):
    s, g = stream, stream.gateway
    if fault == "overflow":
        for i in range(1, 5):
            s.send(i, i)
    if fault == "order":
        s.send(2, 1)
    if fault == "jump":
        g.max_joint_vel = 1.0
        s.send(1, 1)
    if fault == "invalid":
        g._on_target({"q": {"right": [0.]}, "t_ns": g._clock()})
    assert g.blocked and g.rejected and s.poll() is None


def test_lookahead_must_be_bounded():
    for value in (-1, 0, True, 1.5):
        with pytest.raises(ValueError, match="collision_lookahead_steps"):
            StreamPolicyCfg(collision_lookahead_steps=value)


def test_refusal_during_post_preserves_inflight_prefix_and_discards_suffix(stream):
    from dual_flexiv_control.policy.workspace_gate import TargetRefusal

    s, w, g = stream, stream.window, stream.gateway
    s.pause = 2
    check = g.workspace_gate.check

    def gate(q, previous):
        check(q, previous)
        if q["right"][0] == 2:
            return TargetRefusal("workspace gate: camera mount clearance")

    g.workspace_gate.check = gate
    for i in (1, 2, 3):
        s.send(i, i)
    until(lambda: len(s.checks) == 2)
    first = s.poll()
    s.release.set()
    until(lambda: w._refusal)
    w.posted(first)
    assert s.poll(10) is None
    status = g._status_locked()
    assert status["order"] == (1, 1) and status["workspace_rejections"] == status["rejected"] == 1
    assert "camera mount" in status["last_reject"] and g.blocked is None
    assert w.stats()["discarded"] == 2 and w.stats()["expired_windows"] == 0
    s.send(4, 4)  # late arrival from the abandoned sequence
    s.send(2, 5, epoch=1)
    until(lambda: w._ready == 1)
    recovery = s.poll(10)
    assert recovery.q["right"][0] == 5
    w.posted(recovery)
    assert s.checks == [(0, 1), (1, 2), (1, 5)]
    assert w.order == (1, 2) and g.accepted == 2


def test_workspace_check_exception_remains_fatal(stream):
    def broken(*args):
        raise RuntimeError("failed geometry query")

    stream.gateway.workspace_gate.check = broken
    stream.send(1, 1)
    until(lambda: stream.gateway.blocked)
    assert "failed geometry query" in stream.gateway.blocked
    assert stream.poll() is None and stream.window.order == (0, 0)
