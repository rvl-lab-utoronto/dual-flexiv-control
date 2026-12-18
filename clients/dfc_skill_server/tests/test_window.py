"""Ordered lookahead using synthetic dispatch acknowledgements and no robot I/O."""

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from dfc_skill_server.window import CommandWindow

from dual_flexiv_control.policy.code import SkillError


def command(i):
    return {"q": {"left": np.zeros(7), "right": np.full(7, i / 1000)},
            "gripper": {"right": i / 10}, "gripper_force": {"right": i + 5}}


class Episode:
    active = True
    rejected = 0

    def __init__(self):
        self.info = {"lookahead_steps": 3}
        self.status = {}
        self.changed = threading.Condition()
        self.waiting = threading.Event()
        self.stop = threading.Event()
        self.sent = []
        self.checked = []
        self.held = command(0)
        self.report = {"rows": 0}
        self.window = CommandWindow(self, self.held, self.stop.is_set, self.report)

    def q(self, side, max_age_s):
        self.checked.append((side, max_age_s))

    def command(self, *, order, **target):
        self.sent.append((order, target))
        return self.active

    def wait_status(self, previous, timeout_s):
        with self.changed:
            self.waiting.set()
            self.changed.wait_for(lambda: self.status is not previous, timeout=timeout_s)

    def ack(self, epoch, ticket):
        with self.changed:
            self.status = {"order": [epoch, ticket]}
            self.changed.notify_all()


def test_only_dispatch_commits_complete_command_and_counts_motion():
    ep = Episode()
    w = ep.window
    w.idle()
    w.drain()  # the pending idle renewal does not delay a skill boundary
    w.submit(command(1))
    row = command(2)
    w.submit(row)
    row["q"]["right"][:] = 9
    row["gripper"]["right"] = 0
    row["gripper_force"].clear()
    assert ep.checked == [("left", 0.2), ("right", 0.2)] * 3
    w.idle()
    assert len(ep.sent) == 3 and ep.report["rows"] == 0
    np.testing.assert_equal(ep.held, command(0))
    ep.ack(0, 3)
    w.drain()
    assert ep.report["rows"] == 2
    np.testing.assert_equal(ep.held, command(2))
    w.idle()
    np.testing.assert_equal(ep.sent[-1], ((0, 4), command(2)))
    ep.ack(0, 4)
    w.drain()
    assert ep.report["rows"] == 2


def test_full_window_waits_for_dispatch_without_blocking_idle():
    ep = Episode()
    w = ep.window
    for i in (1, 2, 3):
        w.submit(command(i))
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            next_row = pool.submit(w.submit, command(4))
            assert ep.waiting.wait(1)
            w.idle()
            assert not next_row.done() and len(ep.sent) == 3
            ep.ack(0, 1)
            next_row.result(timeout=1)
            np.testing.assert_equal(ep.held, command(1))
            assert ep.sent[-1][0] == (0, 4)
            ep.waiting.clear()
            drained = pool.submit(w.drain)
            assert ep.waiting.wait(1)
            ep.ack(0, 4)
            drained.result(timeout=1)
        finally:
            ep.stop.set()
    np.testing.assert_equal(ep.held, command(4))
    assert ep.report["rows"] == 4


@pytest.mark.parametrize("operation", ["submit", "wait_for_room", "drain"])
def test_expiry_seen_by_idle_preserves_prefix_and_fails_skill_once(operation):
    ep = Episode()
    w = ep.window
    for i in (1, 2, 3):
        w.submit(command(i))
    ep.ack(1, 1)  # first row posted, second expired, third depends on second
    w.idle()
    np.testing.assert_equal(ep.sent[-1], ((1, 2), command(1)))
    ep.ack(2, 1)  # another expiry during idle must not hide the first
    w.idle()
    np.testing.assert_equal(ep.sent[-1], ((2, 2), command(1)))
    ep.ack(0, 3)  # delayed old epoch status must not commit a recycled ticket
    with pytest.raises(SkillError, match="expired"):
        getattr(w, operation)(*([command(4)] if operation == "submit" else []))
    assert len(ep.sent) == 5 and ep.report["rows"] == 1
    np.testing.assert_equal(ep.held, command(1))
    ep.ack(2, 2)
    w.drain()
    w.submit(command(5))
    np.testing.assert_equal(ep.sent[-1], ((2, 3), command(5)))
    ep.ack(2, 3)
    w.drain()
    assert ep.report["rows"] == 2


def test_idle_only_expiry_does_not_fail_next_skill():
    ep = Episode()
    ep.window.idle()
    ep.ack(1, 0)
    ep.window.submit(command(1))
    assert ep.sent[-1][0] == (1, 1)
    ep.ack(1, 1)
    ep.window.drain()
    assert ep.report["rows"] == 1


def test_expiry_wakes_full_window_without_sending_the_next_row():
    ep = Episode()
    for i in (1, 2, 3):
        ep.window.submit(command(i))
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            waiting = pool.submit(ep.window.submit, command(4))
            assert ep.waiting.wait(1)
            ep.ack(1, 2)
            with pytest.raises(SkillError, match="expired"):
                waiting.result(timeout=1)
        finally:
            ep.stop.set()
    assert len(ep.sent) == 3 and ep.report["rows"] == 2
    np.testing.assert_equal(ep.held, command(2))


@pytest.mark.parametrize("disconnect", [False, True])
def test_stop_or_disconnect_releases_waiter_without_recovery_or_resend(disconnect):
    ep = Episode()
    for i in (1, 2, 3):
        ep.window.submit(command(i))
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            waiting = pool.submit(ep.window.submit, command(4))
            assert ep.waiting.wait(1)
            if disconnect:
                ep.active = False
            else:
                ep.stop.set()
            waiting.result(timeout=1)
        finally:
            ep.stop.set()
    ep.ack(1, 0)
    ep.window.idle()
    ep.window.drain()
    assert len(ep.sent) == 3 and ep.report["rows"] == 0


def test_final_status_updates_accounting_without_sending_or_waiting():
    ep = Episode()
    for i in (1, 2, 3):
        ep.window.submit(command(i))
    ep.ack(0, 2)
    ep.active = False
    ep.window.finish()
    np.testing.assert_equal(ep.held, command(2))
    assert ep.report["rows"] == 2 and len(ep.sent) == 3


def test_bad_acknowledgement_rejection_and_frozen_telemetry_are_fatal():
    ep = Episode()
    ep.ack(0, 1)
    with pytest.raises(RuntimeError, match="outside"):
        ep.window.idle()
    ep.ack(0, 0)
    ep.rejected = 1
    ep.status["last_reject"] = "jump"
    with pytest.raises(RuntimeError, match="jump"):
        ep.window.submit(command(1))
    ep.rejected = 0

    def stale(side, max_age_s):
        raise RuntimeError("frozen")

    ep.q = stale
    with pytest.raises(RuntimeError, match="frozen"):
        ep.window.submit(command(1))
    assert not ep.sent


def test_workspace_rejection_seen_by_idle_interrupts_once_and_preserves_posted_grip():
    ep = Episode()
    w = ep.window
    for i in (1, 2, 3):
        w.submit(command(i))
    ep.rejected = 1
    ep.status = {"order": [1, 1], "workspace_rejections": 1, "rejected": 1,
                 "last_reject": "workspace gate: camera mount clearance"}
    w.idle()
    np.testing.assert_equal(ep.sent[-1], ((1, 2), command(1)))
    ep.status = {**ep.status, "order": [2, 1]}  # idle renewal expired
    w.idle()
    with pytest.raises(SkillError, match="camera mount clearance"):
        w.submit(command(4))
    assert ep.report["rows"] == 1
    ep.status = {**ep.status, "order": [2, 2]}
    w.submit(command(5))
    np.testing.assert_equal(ep.sent[-1], ((2, 3), command(5)))
    ep.status = {**ep.status, "order": [2, 3]}
    w.drain()
    assert ep.report["rows"] == 2
    np.testing.assert_equal(ep.held, command(5))
    ep.status = {**ep.status, "rejected": 2, "last_reject": "jump"}
    with pytest.raises(RuntimeError, match="jump"):
        w.idle()


def test_refusal_of_an_idle_hold_is_not_retried():
    ep = Episode()
    ep.window.idle()
    ep.status = {"order": [1, 0], "workspace_rejections": 1, "rejected": 1, "last_reject": "unsafe hold"}
    with pytest.raises(RuntimeError, match="unsafe hold"):
        ep.window.idle()
    assert len(ep.sent) == 1
