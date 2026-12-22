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
import tempfile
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
def served(tmp_path, request):
    root = tmp_path / "skills-repo"
    (root / "skills").mkdir(parents=True)
    (root / "skills" / "demo.py").write_text(DEMO)
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "demo")
    # A deep pytest path can exceed the Unix socket name limit.
    private = tempfile.TemporaryDirectory()
    request.addfinalizer(private.cleanup)
    server = SkillServer(tmp_path / "runtime", skills_dir=root / "skills", rig="test_rig",
                         agent_socket=f"{private.name}/agent.sock",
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


def test_run_uses_the_task_profile_and_sends_typed_arguments(served, panel):
    _server, port = served
    panel.point_at("127.0.0.1", port)
    _poll(panel)
    assert panel.problem() is None
    # Left blank: the server fills in the defaults.
    assert panel.launch() == {"skill": "wave", "arguments": {}, "continuous": True}
    panel._set_value("wave", "amplitude", "0.02")
    panel._set_value("wave", "repeats", "3")
    panel._set_value("wave", "fast", True)
    assert panel.launch() == {"skill": "wave", "continuous": True,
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
    assert panel.problem() == "the skill library has no rollout profile for task other"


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


def test_continuous_warning_applies_to_any_profile():
    agent = {"mode": "continuous", "skill": None, "skills": ["wave", "inspect"], "attached": False}
    text = skill_panel.continuous_text({"agent": agent}, "wave")
    assert "No agent attached" in text and "holds the last target" in text and "Stop" in text
    assert "starts in hold" in text and "first skill" in text
    assert "can attach automatically" in text and "without further input" in text
    assert "attached before **Run** takes priority" in text
    assert skill_panel.continuous_text({"agent": agent}, "inspect") == text
    assert skill_panel.continuous_text({"agent": agent}, None) is None
    for mode in ("off", "directed", "shadow", "assisted"):
        assert skill_panel.continuous_text({"agent": {**agent, "mode": mode}}, "wave") is None
    assert skill_panel.continuous_text({}, "wave") is None


def test_continuous_manual_agent_has_priority_and_escapes_its_model():
    agent = {"mode": "continuous", "attached": True, "model": "manual<local>[1]"}
    text = skill_panel.continuous_text({"agent": agent}, "wave")
    assert "Agent attached · `manual&lt;local>(1)`" in text
    assert "attached agent takes priority" in text and "attach automatically" not in text


def test_continuous_defaults_to_task_profile_only_and_respects_external_program(panel):
    panel.visible = panel.reachable = True
    panel.status = {"agent": {"mode": "continuous", "skill": None, "skills": ["wave", "inspect"]}}
    panel.catalog = {"skills": [{"name": "wave", "task": "demo_task"},
                                {"name": "inspect", "task": "other"}]}
    assert panel.problem() is None
    assert panel.launch() == {"skill": "wave", "arguments": {}, "continuous": True}
    panel.page.task_name = "other"
    assert panel.selection() == "inspect"
    panel.catalog["skills"].append({"name": "inspect2", "task": "other"})
    assert panel.problem() == "the skill library has several rollout profiles for task other"
    assert panel.launch() is None
    panel.optional = True
    panel.page.task_name = "demo_task"
    assert panel.selection() == "wave"
    panel.choose(None)
    assert panel.problem() is None and panel.launch() is None
    panel.optional = False
    panel.status = {"agent": None}
    assert panel.problem() == "choose a skill" and panel.launch() is None
    panel.choose("wave")
    assert panel.launch() == {"skill": "wave", "arguments": {}}


def test_continuous_first_hold_never_claims_the_profile_is_running():
    from dual_flexiv_control.dashboard import cap

    agent = {"mode": "continuous", "skill": None, "attached": False}
    current = {"agent_mode": "continuous", "profile": "wave", "skill": None, "run_id": "r1",
               "rollout": {"state": "holding", "skill": None, "skills": ["inspect", "wave"]}}
    text = skill_panel.continuous_text({"agent": agent, "current": current}, "wave")
    assert "Holding initial target" in text and "first skill" in text and "inspect" in text
    assert "Running" not in text and "None" not in text and "None" not in cap._agent_text(agent)
    details = cap._run_details(current, True)
    assert "Waiting for first skill" in details and "Profile · wave" in details
    assert "Running" not in details and "inspect, wave" in cap._run_metadata(current)


@pytest.mark.parametrize("method", ["start_run", "switch_run"])
def test_continuous_mode_reaches_the_session_daemon(method, monkeypatch):
    from dual_flexiv_control.dashboard.session import SessionManager

    manager = SessionManager()
    sent = []
    monkeypatch.setattr(manager, "send", sent.append)
    for flag in ({"continuous": True}, {}):
        launch = {"skill": "wave", "arguments": {"fast": False}, **flag}
        getattr(manager, method)("eval", "demo_task", launch=launch)
        assert sent[-1]["launch"] == launch


def test_continuous_status_tracks_swaps_and_holds_across_polls(panel, monkeypatch):
    from dual_flexiv_control.dashboard import cap

    agent = {"mode": "continuous", "skill": None, "attached": True, "model": "anthropic:claude-fable-5-2"}
    attempt = {"skill": "inspect", "state": "running", "attempt": 2, "reason": ""}
    current = {"agent_mode": "continuous", "profile": "wave", "skill": "inspect",
               "run_id": "r1", "rollout": attempt}
    status = {"serving_backend": "dfc-skill-server", "agent": agent, "current": current}
    panel.point_at("127.0.0.1", 1234)
    panel.catalog = {}
    monkeypatch.setattr(skill_panel, "get", lambda *a, **kw: (200, status))
    _poll(panel)
    text = skill_panel.continuous_text(panel.status, "other")
    assert "Running `inspect`" in text and "attempt 2" in text and "Agent attached" in text
    assert agent["model"] in text
    assert "r1" in text and cap._active_label(current) == "Running · inspect"
    assert "Profile · wave" in cap._run_details(current, True)

    held = {**attempt, "state": "holding", "reason": "<check> failed [depth]"}
    current = {**current, "skill": None, "rollout": held}
    status = {**status, "current": current, "agent": {**agent, "attached": False}}
    _poll(panel)
    text = skill_panel.continuous_text(panel.status, None)
    assert "Holding last target" in text and "No agent attached" in text and "Stop" in text
    assert agent["model"] not in text
    assert "&lt;check> failed (depth)" in text and "<check>" not in text
    assert "Running" not in text and "r1" in text
    details = cap._run_details(current, True)
    assert "Holding last target · inspect" in details and "&lt;check&gt;" in details
    assert panel.page.updates == 2


def test_continuous_last_run_summarizes_profile_and_attempts():
    last = {"agent_mode": "continuous", "skill": None, "profile": "wave", "commit": "c5162c22",
            "end_reason": "stopped", "attempt_count": 2, "success": None}
    text = skill_panel.last_run_text(last)
    assert "profile `wave`" in text and "stopped · 2 attempts" in text and "None" not in text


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
    panel.choose(None)
    assert panel.problem() is None and panel.launch() is None  # waits for a program
    panel.choose("wave")
    assert panel.launch() == {"skill": "wave", "arguments": {}, "continuous": True}


def test_code_as_policy_without_a_skill_server_still_runs(panel):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    panel.optional = True
    panel.point_at("127.0.0.1", port)
    _poll(panel)
    assert panel.problem() is None and panel.launch() is None


def test_design_enabled_panel_shows_sequences_and_failed_preflight():
    status = {"agent_image": "sha256:example", "agent": {"mode": "continuous"}}
    text = skill_panel.continuous_text(status, "reset")
    assert "execute sequences" in text and "Agent Manager" in text
    assert "Stop" in text and "exit" not in text
    status["current"] = {"agent_mode": "continuous", "designs": {"scan": {"revision": 1}},
                         "rollout": {"state": "running", "skill": "scan", "remaining": ["poke", "observe"]}}
    text = skill_panel.continuous_text(status, "reset")
    assert "Saved skills 1" in text and "Up next `poke` → `observe`" in text
    status["current"]["rollout"] = {"state": "holding", "check_error": "bad target <unsafe>"}
    text = skill_panel.continuous_text(status, "reset")
    assert "Check failed" in text and "bad target" in text and "<unsafe>" not in text


def test_an_empty_task_row_is_filled_once_from_the_last_rollout(panel):
    panel.page.task_name = None
    panel.visible = panel.reachable = True
    panel.status = {"agent": {"mode": "continuous"}, "last_run": {"task": "other"}}
    panel.catalog = {"skills": [], "profiles": [{"name": "wave", "task": "demo_task"},
                                                {"name": "inspect", "task": "other"}]}
    assert panel.problem() == "choose a task"
    assert panel._default_task() is True and panel.page.task_name == "other"
    assert panel.launch() == {"skill": "inspect", "arguments": {}, "continuous": True}
    panel.page.task_name = None  # the operator cleared it: it stays cleared
    assert panel._default_task() is False and panel.page.task_name is None
