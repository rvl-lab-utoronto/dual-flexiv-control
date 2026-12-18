"""Exercise both sides of the force zero command without touching hardware."""

import multiprocessing as mp
import queue
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.interfaces.flexiv import force_zero
from dual_flexiv_control.interfaces.flexiv.interface import FlexivInterface
from dual_flexiv_control.session import SessionDaemon, SessionState


def daemon():
    d = SessionDaemon.__new__(SessionDaemon)
    d.state = SessionState(pid=1, run_id="test", rig="bimanual", sim=False)
    d.session_qs = {side: queue.Queue() for side in force_zero.SIDES}
    d.config = SimpleNamespace(arms={
        side: SimpleNamespace(tool_name="G", streams={"q": SimpleNamespace(dummy=False)},
                              control_enabled=True) for side in force_zero.SIDES
    })
    d.run = d.pending = None
    d._arm_status = lambda side, **kw: np.array([1., 0., 0., 1., 1.])
    return d


def start(d):
    d._dispatch_command("zero_ft_sensors", {"unloaded": True})
    assert d.state.state == "zeroing_force" and d.state.force_zero["status"] == "running"


@pytest.mark.parametrize("condition", [
    "run", "pending", "sim", "dummy", "disabled", "missing", "down", "busy",
    "stale", "estop", "unconfirmed",
])
def test_pair_refused_before_issuing_either_command(condition):
    d = daemon()
    if condition in ("run", "pending"):
        setattr(d, condition, object())
    if condition == "sim":
        d.state.sim = True
    if condition == "dummy":
        d.config.arms["right"].streams["q"].dummy = True
    if condition == "disabled":
        d.config.arms["right"].control_enabled = False
    if condition == "missing":
        del d.config.arms["right"]
    if condition == "down":
        d.state.arms_down = ["flexiv:left"]
    if condition in ("estop", "busy", "stale"):
        d._arm_status = lambda side, **kw: (
            None if condition == "stale" else [1, int(condition == "estop"), int(condition == "busy")]
        )
    d._dispatch_command("zero_ft_sensors", {"unloaded": "true" if condition == "unconfirmed" else True})
    assert d.state.force_zero["status"] == "failed"
    assert all(q.empty() for q in d.session_qs.values())


def test_exclusive_until_both_results_and_no_episode_side_effects():
    d = daemon()
    d.state.eval_next = True
    start(d)
    for kind in ("start", "switch", "restart", "next_episode", "reconnect_arm",
                 "move_home", "gripper", "zero_ft_sensors"):
        d._dispatch_command(kind, {})
        assert "Wait" in d.state.message
    left, right = (q.get_nowait().channel for q in d.session_qs.values())
    with left, right:
        left.send("ready")
        assert not d._tend_force_zero() and not left.poll()
        right.send("ready")
        assert not d._tend_force_zero()
        assert left.recv() == right.recv() == "zero"
        left.send((3., .02))
        assert not d._tend_force_zero() and d.state.state == "zeroing_force"
        right.send("arm fault")
        assert d._tend_force_zero()
    assert d.state.force_zero["status"] == "failed"
    assert "0.020 N" in d.state.message and "arm fault" in d.state.message
    assert d.state.state == "viewing" and d.state.eval_next and d.state.run_seq == 0


@pytest.mark.parametrize("why", ["refusal", "disconnect", "stop"])
def test_abort_while_waiting_for_peer(why):
    d = daemon()
    start(d)
    left, right = (q.get_nowait().channel for q in d.session_qs.values())
    with left, right:
        left.send("ready")
        if why == "stop":
            d._dispatch_command("stop", {})
            assert right.recv() == "cancel"
            right.send("stopped")
        elif why == "disconnect":
            right.close()
        else:
            right.send("wrong tool")
        assert not d._tend_force_zero()
        assert left.recv() == "cancel"
        left.send("cancelled")
        assert d._tend_force_zero()
        assert d.state.force_zero["status"] == "failed"


def test_delayed_command_cannot_fire_after_timeout(monkeypatch):
    d = daemon()
    start(d)
    monkeypatch.setattr(force_zero, "_TIMEOUT_S", 0)
    assert d._tend_force_zero() and d.state.force_zero["status"] == "failed"
    for q in d.session_qs.values():
        cmd = q.get_nowait()
        cmd.run(SimpleNamespace(zero_ft_sensor=lambda *a, **kw: pytest.fail("late tare")),
                "G", threading.Event(), lambda t: None)


def _mock_worker(commands, started):
    node = FlexivInterface.__new__(FlexivInterface)
    node._session_q = commands
    started.set()
    end = time.monotonic() + 10
    while (command := node._poll_session_q()) is None:
        assert time.monotonic() < end
        time.sleep(.005)

    def zero(tool, *, abort, ready):
        assert tool == "G" and not abort()
        ready()
        assert not abort()
        return 4.8, .012

    command.run(SimpleNamespace(zero_ft_sensor=zero), "G", threading.Event(), lambda t: None)


def test_real_spawn_queue_round_trip_with_fake_sources():
    ctx = mp.get_context("spawn")
    d = daemon()
    d.session_qs = {side: ctx.Queue() for side in force_zero.SIDES}
    workers = []
    try:
        for q in d.session_qs.values():
            started = ctx.Event()
            p = ctx.Process(target=_mock_worker, args=(q, started))
            p.start()
            workers.append(p)
            assert started.wait(10)
        start(d)
        end = time.monotonic() + 5
        while not d._tend_force_zero():
            assert time.monotonic() < end
            time.sleep(.01)
        assert d.state.force_zero["status"] == "done"
        assert d.state.message.count("0.012 N") == 2
    finally:
        for p in workers:
            p.join(2)
            if p.is_alive():
                p.terminate()
                p.join()
        for q in d.session_qs.values():
            q.close()
