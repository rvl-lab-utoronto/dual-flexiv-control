"""Per-arm Go home: daemon validation, the arm-side MoveJ, and the dashboard request."""

from __future__ import annotations

import queue
from types import SimpleNamespace

import numpy as np

from dual_flexiv_control import session as session_mod
from dual_flexiv_control.interfaces.flexiv.interface import HomeCommand
from dual_flexiv_control.session import SessionDaemon

HOME = [0.0, -0.7, 0.0, 1.5, 0.0, 0.6, 0.0]


def _daemon(monkeypatch, *, start_qpos=None, run=None, down=(), in_control=()):
    daemon = SessionDaemon.__new__(SessionDaemon)
    daemon.config = SimpleNamespace(arms={
        "left": SimpleNamespace(name="Lefty", dof=7),
        "right": SimpleNamespace(name="Righty", dof=7),
    })
    daemon.overrides = []
    daemon.run, daemon.pending = run, None
    daemon.state = SimpleNamespace(message=None)
    daemon.session_qs = {"left": queue.Queue(), "right": queue.Queue()}
    daemon._arms_still_in_control = lambda: list(in_control)
    daemon._down_sides = lambda: set(down)
    composed = SimpleNamespace(task=SimpleNamespace(collection=SimpleNamespace(
        start_qpos={"left": HOME} if start_qpos is None else start_qpos,
    )))
    monkeypatch.setattr(session_mod, "run_overrides", lambda *args: ["task=replug"])
    monkeypatch.setattr(session_mod, "compose_config", lambda overrides: composed)
    return daemon


def test_daemon_queues_the_task_home_for_an_idle_arm(monkeypatch):
    daemon = _daemon(monkeypatch)
    daemon._handle_move_home({"cmd": "move_home", "side": "left", "task": "replug"})
    command = daemon.session_qs["left"].get_nowait()
    assert command == HomeCommand(q=tuple(HOME), task="replug")
    assert daemon.state.message == "moving Lefty (left) to the replug home"


def test_daemon_refuses_home_when_it_cannot_run(monkeypatch):
    cases = [
        (dict(run=object()), {"side": "left", "task": "replug"}, "during a run"),
        (dict(down={"left"}), {"side": "left", "task": "replug"}, "is down"),
        (dict(in_control={"left"}), {"side": "left", "task": "replug"}, "winding down"),
        ({}, {"side": "left", "task": ""}, "select a task"),
        ({}, {"side": "middle", "task": "replug"}, "unknown arm side"),
        ({}, {"side": "right", "task": "replug"}, "no collection.start_qpos.right"),
        (dict(start_qpos={"left": HOME[:6]}), {"side": "left", "task": "replug"}, "7 finite"),
    ]
    for kwargs, cmd, expected in cases:
        daemon = _daemon(monkeypatch, **kwargs)
        daemon._handle_move_home({"cmd": "move_home", **cmd})
        assert expected in daemon.state.message, (cmd, daemon.state.message)
        assert all(q.empty() for q in daemon.session_qs.values())


def test_arm_runs_movej_to_the_home_and_always_stops():
    from dual_flexiv_control.interfaces.flexiv.interface import FlexivInterface

    calls = []

    class Source:
        def enter_control(self):
            calls.append("enter")

        def ensure_tool(self, name):
            calls.append(("tool", name))

        def read(self):
            return SimpleNamespace(q=np.zeros(7))

        def move_home(self, q, rs, abort=None):
            calls.append(("move_home", tuple(q)))
            assert abort() is False
            return True

        def stop(self):
            calls.append("stop")

    node = FlexivInterface.__new__(FlexivInterface)
    node.name, node._source = "flexiv:left", Source()
    node.arm = SimpleNamespace(tool_name="gripper_tool")
    node._write_telemetry = lambda t_ns: None
    stop_event = SimpleNamespace(is_set=lambda: False)
    node._run_home_command(stop_event, HomeCommand(q=tuple(HOME), task="replug"))
    assert calls == ["enter", ("tool", "gripper_tool"), ("move_home", tuple(HOME)), "stop"]
    assert node._control_active is False

    def broken(q, rs, abort=None):
        raise RuntimeError("primitive refused")

    calls.clear()
    node._source.move_home = broken
    node._run_home_command(stop_event, HomeCommand(q=tuple(HOME)))
    assert calls[-1] == "stop"


def test_dashboard_sends_one_move_home_command():
    from dual_flexiv_control.dashboard.session import SessionManager

    manager = SessionManager.__new__(SessionManager)
    sent = []
    manager.send = lambda cmd: sent.append(cmd) or True
    assert manager.move_home("left", "replug")
    assert sent == [{"cmd": "move_home", "side": "left", "task": "replug"}]
