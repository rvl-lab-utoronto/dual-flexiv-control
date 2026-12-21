"""A design session: the rollout's design tools with the test set where the rig would be.

The agent's side of the channel and the trials are stood in for. The skill
store is the real one, so what a change is part of is read as a session reads it.
"""

import hashlib
import json
import time
from types import SimpleNamespace

import pytest

from dfc_skill_server import design_session
from dfc_skill_server.design_session import DesignSession
from dfc_skill_server.designs import DesignStore

SOURCE = "def run(robot):\n    yield robot.action({})\n"


class Agent:
    """The channel as the session uses it: every wait is answered with the next scripted choice."""

    memories_enabled = indexed_memories = replay_enabled = False

    def __init__(self, choices=()):
        self.choices, self.offers, self.asked = list(choices), [], {}
        self.log = [{"deadline_ns": time.monotonic_ns() + int(600e9)}]
        self.channel = SimpleNamespace(decision_timeout_s=1800.)
        self.ws = self.selected_peer = object()

    def wait_for_skill(self, offer, stopped, **asked):
        self.offers.append(offer())
        self.asked = asked
        return self.choices.pop(0) if self.choices else None


class Trials:
    def __init__(self):
        self.layouts = {0: [], 1: [], 4: []}
        self.launch = SimpleNamespace(setup=SimpleNamespace(hold_s=20.))
        self.started, self.waits, self.checks, self._batch = [], [], [], []

    def start(self, items):
        self.started.append([(skill, [program["name"] for program in programs]) for skill, programs in items])
        self._batch = [SimpleNamespace(skill=skill) for skill, _ in items]

    def wait(self, deadline=None, stopped=lambda: False):
        self.waits.append(deadline)
        return True

    def running(self):
        return False

    def report(self):
        return [{"skill": item.skill, "status": "finished", "passed": 1, "layouts": 3,
                 "before": {"passed": 0, "programs": []}} for item in self._batch]

    def picture_of(self, item):
        return "aGk="

    def check(self, name, programs, rows, stopped):
        self.checks.append((name, [program["name"] for program in programs], rows))
        return {"ok": True, "layout": 0, "rows": rows, "programs": [], "score": {"max_tilt_deg": float("nan")}}


@pytest.fixture
def session(tmp_path):
    store = DesignStore(tmp_path / "designs", {"profile": "tower"}, set())
    rig = SimpleNamespace(skills=SimpleNamespace(names=lambda: [], files=lambda: {}))
    view = SimpleNamespace(skills=SimpleNamespace(image=None), workspace_file=None)
    return DesignSession(Agent(), store, rig, (view, "fake", SimpleNamespace(task="tower")), "Build the tower.",
                         Trials(), lambda: False, say=lambda *_: None)


def test_every_saved_change_is_answered_with_its_trials(session):
    saved = session._tool("design", name="edges", source=SOURCE)
    assert saved["ok"] and (saved["name"], saved["revision"]) == ("edges", 1)
    # A skill used by nothing is tried on its own, and the call waits for the set while the offer lasts.
    assert session.trials.started == [[("edges", ["edges"])]]
    assert session.trials.waits[-1] == pytest.approx(session._deadline() - design_session.MARGIN_S)
    assert saved["trials"][0]["passed"] == 1 and saved["trials"][0]["before"]["passed"] == 0
    assert saved["image"] == "aGk="
    assert session.report["rollout"]["reason"] == "edges: 1 of 3 layouts pass (before: 0)"

    session._tool("design", name="build", steps=["edges"])
    assert session.trials.started[-1] == [("build", ["edges"])]
    # From now on a change to the step is a change to the sequence, and that is what is tried.
    edited = session._tool("design", name="edges", source=SOURCE + "# tighter\n", revision=1)
    assert edited["revision"] == 2 and session.trials.started[-1] == [("build", ["edges"])]
    assert [trial["skill"] for trial in edited["trials"]] == ["build"]

    # A change that could not be saved runs nothing.
    refused = session._tool("design", name="edges", source=SOURCE, revision=1)
    assert not refused.get("ok") and len(session.trials.started) == 3


def test_the_agent_is_told_where_it_is_and_what_the_last_set_found(session):
    session._tool("design", name="edges", source=SOURCE)
    offer = session._offer()
    assert offer["choices"] == ["hold", "edges"] and offer["default"] == "hold"
    context = offer["context"]
    assert "3 starting layouts" in context["design_session"] and "layout 0" in context["design_session"]
    assert context["task"] == "Build the tower." and context["trials"][0]["skill"] == "edges"
    assert context["options"]["edges"]["designed"] is True
    json.dumps(offer, allow_nan=False)


def test_there_is_no_live_scene_but_one_layout_can_be_checked(session):
    session._tool("design", name="edges", source=SOURCE)
    assert session._tool("inspect", code="print(1)") == {"output": "", "error": design_session.NO_SCENE}
    assert session._tool("inspect", skill="edges")["source"] == SOURCE
    assert not session._tool("simulate")["ok"]

    probe = "def run(robot):\n    robot.results['seen'] = 1\n    yield robot.action({})\n"
    checked = session._tool("check", source=probe, rows=5)
    assert checked["ok"] and checked["digest"] == hashlib.sha256(probe.encode()).hexdigest()
    assert checked["score"] == {"max_tilt_deg": None}  # nothing a reply cannot carry
    assert session.trials.checks[-1][1:] == ([f"program-{checked['digest'][:12]}"], 5)
    by_name = session._tool("check", choice="edges", rows=200)
    assert (by_name["checked"], by_name["revision"]) == ("edges", 1)
    assert session.trials.checks[-1] == ("edges", ["edges"], 200)


def test_choosing_runs_the_test_set_and_nothing_else(session):
    session._tool("design", name="edges", source=SOURCE)
    session.decisions.choices = ["edges", ["edges", "edges"], "nonsense", "hold"]
    session.run()
    assert session.decisions.asked["designs"] is True
    assert session.trials.started[1:] == [[("edges", ["edges"])], [("edges + edges", ["edges", "edges"])]]
    after_first, after_second, after_unknown, _ = session.decisions.offers[1:]
    assert (after_first["context"]["skill"], after_first["context"]["state"]) == ("edges", "holding")
    assert after_first["context"]["reason"] == "edges: 1 of 3 layouts pass (before: 0)"
    assert after_second["context"]["skill"] == "edges + edges"
    assert "unknown design" in after_unknown["context"]["check_error"]
