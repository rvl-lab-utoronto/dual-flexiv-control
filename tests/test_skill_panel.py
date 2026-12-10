"""The dashboard's Skill panel against a real skill server over HTTP.

The server runs on a throwaway skill repository with no rig behind it; the
panel runs with a stand-in page, so its polling happens and nothing is drawn.
Nothing here starts a run: the panel only reads, and what ▶ Run would send is
checked as data.
"""

from __future__ import annotations

import asyncio
import socket
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("nicegui")
pytest.importorskip("dfc_skill_server")

from dfc_skill_server.server import SkillServer, serve  # noqa: E402

from dual_flexiv_control.dashboard import skill_panel  # noqa: E402
from dual_flexiv_control.dashboard.skill_panel import SkillPanel, record_text  # noqa: E402

DEMO = '''"""Demo skills."""

LAUNCH = {
    "wave": {
        "summary": "Wave the arm a little",
        "task": "demo_task",
        "sides": ["right"],
        "arguments": {
            "amplitude": {"type": "float", "default": 0.01, "min": 0.0, "max": 0.05, "unit": "rad"},
            "repeats": {"type": "int", "default": 2},
            "fast": {"type": "bool", "default": False},
            "side": {"from": "literal", "value": "right"},
        },
    },
}


def wave(robot, side, amplitude=0.01, repeats=2, fast=False):
    """Move a joint by ``amplitude`` and back."""
    yield from robot.hold(0.01)
'''


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                   check=True, capture_output=True)


@pytest.fixture
def served(tmp_path):
    root = tmp_path / "skills-repo"
    (root / "skills").mkdir(parents=True)
    (root / "skills" / "demo.py").write_text(DEMO)
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "demo")
    server = SkillServer(tmp_path / "runtime", skills_dir=root / "skills", rig="test_rig",
                         rig_factory=lambda *a, **k: None, policy_streams_factory=lambda *a: None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    threading.Thread(target=serve, args=(server,), kwargs={"port": port}, daemon=True).start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.05)
    yield server, port
    server.close()


class _Page:
    def __init__(self, task="demo_task"):
        self.task_name = task
        self._tasks = [SimpleNamespace(name="demo_task"), SimpleNamespace(name="other")]
        self.updates = 0

    def update(self):
        self.updates += 1

    def _set_task(self, name):
        self.task_name = name
        self.update()


@pytest.fixture
def panel(monkeypatch):
    async def io_bound(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr(skill_panel.run, "io_bound", io_bound)
    page = _Page()
    return SkillPanel(page)


def _poll(panel):
    panel.signature()  # what the page does when it shows the panel
    asyncio.run(panel._poll())


def test_the_panel_reads_the_catalog_and_the_library_commit(served, panel):
    server, port = served
    panel.point_at("127.0.0.1", port)
    _poll(panel)
    assert panel.reachable is True
    assert [s["name"] for s in panel.catalog["skills"]] == ["wave"]
    assert panel.catalog["library"]["commit"] == server.metadata()["library"]["commit"]


def test_run_needs_a_skill_then_sends_it_with_typed_arguments(served, panel):
    _server, port = served
    panel.point_at("127.0.0.1", port)
    _poll(panel)
    assert panel.problem() == "choose a skill"
    assert panel.launch() is None
    panel.choose("wave")
    assert panel.problem() is None
    # Left blank: the server fills in the defaults.
    assert panel.launch() == {"skill": "wave", "arguments": {}}
    panel._set_value("wave", "amplitude", "0.02")
    panel._set_value("wave", "repeats", "3")
    panel._set_value("wave", "fast", True)
    assert panel.launch() == {"skill": "wave",
                              "arguments": {"amplitude": 0.02, "repeats": 3, "fast": True}}


def test_a_value_that_is_not_a_number_blocks_run(served, panel):
    _server, port = served
    panel.point_at("127.0.0.1", port)
    _poll(panel)
    panel.choose("wave")
    panel._set_value("wave", "repeats", "three")
    assert "repeats" in panel.problem()


def test_choosing_a_skill_follows_its_task_and_a_mismatch_blocks_run(served, panel):
    _server, port = served
    panel.page.task_name = "other"
    panel.point_at("127.0.0.1", port)
    _poll(panel)
    panel.choose("wave")
    assert panel.page.task_name == "demo_task"
    panel.page.task_name = "other"  # the operator changed it back
    assert "demo_task" in panel.problem()


def test_no_server_reads_as_unreachable_and_blocks_run(panel):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    panel.point_at("127.0.0.1", port)
    _poll(panel)
    assert panel.reachable is False
    assert panel.problem() == "the skill server is not answering"


def test_a_hidden_panel_asks_nothing_of_run(panel):
    panel.hide()
    assert panel.problem() is None and panel.launch() is None


def test_a_last_run_that_ended_with_an_error_reads_red_with_the_error():
    last = {"skill": "wooden_jenga_sweep", "commit": "c5162c222f6c", "success": False,
            "error": "StaleDataError: stream 'right/q': newest sample is 0.21s old [limit]"}
    text = skill_panel.last_run_text(last)
    assert text.startswith(":red[") and "failed with an error" in text
    assert "StaleDataError: stream 'right/q'" in text and "(limit)" in text  # no stray ]
    assert skill_panel.last_run_text({**last, "error": None}).startswith(":gray[")
    assert "· failed]" in skill_panel.last_run_text({**last, "error": None})
    assert "success" in skill_panel.last_run_text({**last, "error": None, "success": True})


def test_record_text():
    assert record_text(None) == "no runs yet"
    assert record_text({"runs": 5, "successes": 3, "at_commit": {"runs": 2, "successes": 1}}) \
        == "3 of 5 succeeded (1 of 2 at this commit)"
    assert record_text({"runs": 2, "successes": 2, "at_commit": {"runs": 2, "successes": 2},
                        "dry_runs": 1}) == "2 of 2 succeeded · 1 dry"


def test_code_as_policy_runs_without_a_skill(served, panel):
    _server, port = served
    panel.optional = True
    panel.point_at("127.0.0.1", port)
    _poll(panel)
    assert panel.problem() is None and panel.launch() is None  # waits for a program
    panel.choose("wave")
    assert panel.launch() == {"skill": "wave", "arguments": {}}


def test_code_as_policy_without_a_skill_server_still_runs(panel):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    panel.optional = True
    panel.point_at("127.0.0.1", port)
    _poll(panel)
    assert panel.problem() is None and panel.launch() is None
