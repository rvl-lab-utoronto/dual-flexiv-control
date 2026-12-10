"""The dashboard's Program panel against a real program server over HTTP.

The server runs with a fake eval client (nothing connects to a session); the
panel runs with no page under it, so its actions happen and nothing is drawn.
"""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

pytest.importorskip("dfc_program_server")

SKILL = '''\
ENTRY = {"nudge": {"summary": "Nudge one joint", "task": "default", "policy": "stream",
                   "arguments": {"side": {"from": "literal", "value": "right"},
                                 "amount_rad": {"type": "float", "default": 0.05, "min": 0.0,
                                                "max": 0.2},
                                 "fast": {"type": "bool", "default": False}}}}


def nudge(robot, side, amount_rad, fast):
    """Move joint 6 by ``amount_rad`` over 0.2 s."""
    start = robot.q(side)
    goal = start.copy()
    goal[5] += amount_rad
    n = robot.steps(0.1 if fast else 0.2)
    for i in range(1, n + 1):
        yield robot.action({side: start + (goal - start) * i / n})
'''

HOME = np.array([0.0, -0.7, 0.0, 1.57, 0.0, 0.7, 0.0])


@pytest.fixture
def served(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from dfc_program_server.http import serve
    from dfc_program_server.rig import Rig
    from dfc_program_server.server import ProgramServer
    from dual_flexiv_control.layout import DFCStateActionLayout
    from dual_flexiv_control.dashboard import program_panel
    from dual_flexiv_control.session import compose_config

    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "nudge.py").write_text(SKILL)
    layout = DFCStateActionLayout.from_arms(
        compose_config(["rig=bimanual", "runtime.sim=true"]).arms, ["q"], ["right"])
    frame = np.zeros((48, 64, 3), np.uint8)

    class Streams:
        def value(self, name, max_age_s=None):
            return HOME.copy() if name == "right/q" else None

        def latest(self, name):
            return SimpleNamespace(data=frame.reshape(1, -1), t_ns=np.array([0]), n=1)

        last = lambda self, name, k: self.latest(name)  # noqa: E731

        def info(self, name):
            return SimpleNamespace(sample_shape=frame.shape)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    monkeypatch.setattr("time.monotonic_ns", lambda: 0)  # every frame is fresh

    def rig_factory(rig_name, sides, *, task, cameras, parameters, skills, tools):
        return Rig(layout, cameras=["cam/static/left", "cam/static/right"], parameters=parameters,
                   skills=skills, home={"right": HOME})

    class NoEval:
        def wait_for_episode(self, timeout_s=None):
            import time

            time.sleep(timeout_s or 0.1)
            return None

    server = ProgramServer(tmp_path / "runtime", rig="bimanual", skills_dir=skills,
                           client_factory=lambda *_: NoEval(), rig_factory=rig_factory,
                           streams_factory=lambda _dir: Streams(),
                           policy_streams_factory=lambda *a: None)
    httpd = serve(server, port=0, background=True)
    monkeypatch.setattr(program_panel, "PROGRAM_SERVER_URL",
                        f"http://127.0.0.1:{httpd.server_address[1]}")

    async def inline(function, *args, **kwargs):
        return function(*args, **kwargs)

    monkeypatch.setattr(program_panel.run, "io_bound", inline)
    page = SimpleNamespace(task_name="default", program_policy="stream", updates=0)
    page.update = lambda: setattr(page, "updates", page.updates + 1)
    panel = program_panel.ProgramPanel(page)
    panel.visible = True
    yield panel, server
    httpd.shutdown()
    server.close()


def test_stream_policies_are_recognised():
    from dual_flexiv_control.dashboard.program_panel import is_stream_policy

    assert is_stream_policy("stream") and is_stream_policy("wooden_jenga")
    assert not is_stream_policy("openpi") and not is_stream_policy(None)
    assert not is_stream_policy("no_such_policy")


def test_an_unreachable_server_reads_as_not_running(monkeypatch):
    from types import SimpleNamespace

    from dual_flexiv_control.dashboard import program_panel

    monkeypatch.setattr(program_panel, "PROGRAM_SERVER_URL", "http://127.0.0.1:9")

    async def inline(function, *args, **kwargs):
        return function(*args, **kwargs)

    monkeypatch.setattr(program_panel.run, "io_bound", inline)
    page = SimpleNamespace(update=lambda: None)
    panel = program_panel.ProgramPanel(page)
    panel.visible = True
    asyncio.run(panel._poll())
    assert panel.reachable is False and panel.status is None


def test_poll_loads_status_and_catalog_and_arm_sends_typed_values(served):
    panel, server = served
    asyncio.run(panel._poll())
    assert panel.reachable and panel.status["state"] == "idle"
    assert "nudge" in {e["name"] for e in panel.catalog["entries"]}

    panel.choice = "nudge"
    panel.values = {"nudge": {"amount_rad": "0.1", "fast": True}}
    asyncio.run(panel.arm())
    assert server.state == "armed"
    assert server.selection.arguments == {"amount_rad": 0.1, "fast": True}

    asyncio.run(panel.run_preflight())
    assert panel.preflight["ok"] and panel.preflight["rows"] == 1

    asyncio.run(panel._poll())
    assert panel.status["selection"]["entry"] == "nudge"
    assert any("armed skill nudge" in line["text"] for line in panel.lines)


def test_bad_values_are_reported_not_sent(served):
    panel, server = served
    asyncio.run(panel._poll())
    panel.choice = "nudge"
    panel.values = {"nudge": {"amount_rad": "lots"}}
    asyncio.run(panel.arm())
    assert panel.message[0] == "error" and "not a number" in panel.message[1]
    panel.values = {"nudge": {"amount_rad": "0.9"}}
    asyncio.run(panel.arm())
    assert panel.message[0] == "error" and "outside" in panel.message[1]
    assert server.state == "idle"


def test_disarm_and_a_refused_cancel_come_back_as_messages(served):
    panel, server = served
    asyncio.run(panel._poll())
    panel.choice = "nudge"
    asyncio.run(panel.arm())
    asyncio.run(panel.simple("cancelling", "/cancel"))
    assert panel.message == ("error", "no run is in progress")
    asyncio.run(panel.simple("disarming", "/deselect"))
    assert server.state == "idle"
    assert json.loads(json.dumps(server.status()))["selection"] is None


def test_choosing_a_program_loads_it_with_defaults_and_clearing_unloads_it(served):
    panel, server = served
    asyncio.run(panel._poll())
    asyncio.run(panel.choose("hold_home"))
    assert server.state == "armed" and server.selection.entry.name == "hold_home"
    assert server.selection.arguments == {}
    asyncio.run(panel.choose(None))
    assert server.state == "idle"
