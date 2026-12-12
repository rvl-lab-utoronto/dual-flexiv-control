"""One synthetic rollout from initial hold through replacements and operator Stop."""

import threading
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from test_decisions import Episode, rig, wait_for

from dfc_policy_client import Session
from dfc_skill_server.catalog import Entry
from dfc_skill_server.decisions import AgentChannel
from dfc_skill_server.execute import run_episode
from dfc_skill_server.rollout import Skill
from dual_flexiv_control.policy.code import SkillLibrary


@pytest.mark.parametrize("fault", ["silence", "early", "stale", "stop", "crash", "standalone"])
def test_step_deadline_does_not_swallow_worker_or_stop_failures(monkeypatch, fault):
    from dfc_skill_server import isolated

    # The host is 0.5 s from the step deadline. Unless the worker is healthy
    # and still sending heartbeats, this must remain a terminal timeout.
    now = 29.5

    def receive(timeout):
        nonlocal now
        assert timeout == 0.5
        if fault != "early":
            now += timeout
        raise TimeoutError("worker timed out")

    monkeypatch.setattr(isolated, "time", SimpleNamespace(monotonic=lambda: now))
    policy = isolated.RemotePolicy.__new__(isolated.RemotePolicy)
    policy.continuous = fault != "standalone"
    policy.worker = SimpleNamespace(receive=receive, stopped=lambda: fault == "stop",
                                    process=SimpleNamespace(poll=lambda: 1 if fault == "crash" else None))
    last_heartbeat = {"silence": None, "stale": 28.0}.get(fault, 29.5)
    with pytest.raises(TimeoutError, match="worker timed out"):
        policy._step_message(30.0, last_heartbeat)


SOURCE = """
def inspect_scene(robot):
    "Report a bad observation."
    robot.set_grip_force("right", 8.0)
    yield robot.action({"left": robot.target("left"), "right": robot.target("right") + 0.002},
                       gripper={"left": 1.0, "right": 0.6})
    robot.results["inspect_scene"] = {"status": "invalid_observation", "reason": "table offset"}


def recover(robot):
    "Provide a checkpoint."
    yield from robot.hold(0.02)
    yield from robot.handoff("between transfers")
    robot.results["recover"] = {"status": "ok", "observed": robot.grip_force("right")}


def conflict(robot):
    "One successful subskill must not mask a later failure."
    yield from robot.hold(0.01)
    robot.results["scan"] = {"status": "ok"}
    robot.results["place"] = {"status": "invalid_observation", "reason": "lost sight"}


def failed_overall(robot):
    "Report an overall failure."
    yield from robot.hold(0.01)
    robot.results["scan"] = {"status": "ok"}
    robot.results["status"] = "failed"


def fail(robot):
    "Fail with an unissued force change."
    yield from robot.hold(0.01)
    robot.set_grip_force("right", 40)
    raise ValueError("check failed")


def would_open(robot):
    "Try to open a held gripper."
    yield from robot.hold(0.01, gripper=0.0)


def would_jump(robot):
    "Try a large first step."
    yield robot.action({s: robot.target(s) + 0.8 for s in robot.sides})


def abort_contact(robot):
    "Stop allowing swaps after a physical abort."
    yield from robot.hold(0.01)
    robot.results["requires_operator"] = True
    raise RuntimeError("unconfirmed retreat")
"""


class Live(Episode):
    def __init__(self):
        super().__init__()
        self.dones = []
        self.info = {"agent_exit": True}

    def done(self, **kwargs):
        self.dones.append(kwargs)
        super().done(**kwargs)
        if kwargs.get("agent_exit"):
            self.end_reason = "agent_exit"

    def stop(self):
        self.end_reason, self.active = "stopped", False


@contextmanager
def running(tmp_path, *, sequences=False):
    (tmp_path / "demo.py").write_text(SOURCE)
    robot_rig = rig()
    robot_rig.skills = SkillLibrary(tmp_path)
    options = {name: Skill(Entry(name, "demo.py", SOURCE, success_status=["ok"]), {}, {})
               for name in robot_rig.skills.names()}
    settings = {}
    if sequences:
        from dfc_skill_server.designs import DesignStore

        settings = {"programs": (robot_rig, "fake", options["recover"].entry),
                    "designs": DesignStore(tmp_path / "designs", {"profile": "recover"}, set(options))}
    episode = Live()
    origin = {s: np.full(7, 0.001) for s in episode.sides}
    with TemporaryDirectory() as private, ThreadPoolExecutor(max_workers=1) as pool:
        channel = AgentChannel(Path(private) / "agent.sock", "continuous", None)
        channel.start()
        decisions = channel.begin("rollout", threading.Event())

        def execute():
            try:
                return run_episode(episode, robot_rig, decisions=decisions, skills=options,
                                   origin=origin, settle_s=0, **settings)
            finally:
                decisions.end("stopped")

        report = pool.submit(execute)
        try:
            wait_for(lambda: len(episode.commands) > 3)
            yield episode, channel, report
        finally:
            episode.stop()
            report.result(timeout=3)
            channel.close()


def test_hold_replace_recover_resume_and_stop_in_one_rollout(tmp_path):
    with running(tmp_path) as (ep, channel, report):
        with Session.attach(channel.path, timeout_s=3) as agent:
            start = agent.observe()
            assert start["context"]["skill"] is None
            assert start["context"]["attempt"] == 0
            assert "stop" not in start["choices"] and "resume" not in start["choices"]
            for q, grip, force in ep.commands:
                assert np.all(q["right"] == 0.001) and grip is None and force is None
            invalid = agent.run("inspect_scene")
            assert "table offset" in invalid["context"]["reason"]
            wait_for(lambda: ep.commands[-1][2] is not None)
            first_hold = len(ep.commands)
            agent.cancel()
        wait_for(lambda: channel.peer is None)
        wait_for(lambda: len(ep.commands) >= first_hold + 5)
        with Session.attach(channel.path, timeout_s=3) as replacement:
            assert replacement.observe()["id"] != invalid["id"]
            assert "changes the held gripper" in replacement.run("would_open")["context"]["reason"]
            assert "jumps" in replacement.run("would_jump")["context"]["reason"]
            assert "resume" in replacement.run("recover")["choices"]
            failed = replacement.run("fail")
            assert "check failed" in failed["context"]["reason"] and "resume" not in failed["choices"]
            assert "resume" in replacement.run("recover")["choices"]
            ep.force = 4.5
            assert replacement.run("resume")["context"]["reason"] == "ok"
            assert ep.active and not ep.dones
            for q, grip, force in ep.commands[first_hold:]:
                assert np.allclose(q["right"], 0.003) and np.allclose(q["left"], 0.001)
                assert grip == {"left": 1.0, "right": 0.6} and force == {"right": 8}
            ep.stop()
            outcome = report.result(timeout=2)
        assert outcome["finished"] and not outcome["error"] and not ep.dones
        assert [a["outcome"] for a in outcome["attempts"]] == [
            "returned", "error", "error", "replaced", "error", "returned"]
        assert outcome["results"]["recover"]["observed"] == 4.5
        assert outcome["attempts"][-1]["success"] is True


def test_operator_can_stop_with_no_agent_or_skill(tmp_path):
    with running(tmp_path) as (ep, _, report):
        ep.stop()
        result = report.result(timeout=2)
        assert result["attempts"] == [] and result["rows"] == 0
        assert result["finished"] and not ep.dones


@pytest.mark.parametrize("first", [None, "inspect_scene", ["recover", "inspect_scene"]])
def test_agent_exit_ends_without_verdict_or_resuming_queue(tmp_path, first):
    with running(tmp_path, sequences=True) as (ep, channel, report):
        with Session.attach(channel.path, timeout_s=3) as agent:
            start = agent.observe()
            assert "exit" in start["choices"] and "exit" not in start["context"]["skills"]
            if first:
                result = agent.run(first)
                assert "exit" in result["choices"]
                if isinstance(first, list):
                    assert result["context"]["remaining"] == ["inspect_scene"]
            with pytest.raises(ValueError):
                agent.run(["recover", "exit"])
            done = agent.run("exit")
            assert done["type"] == "end"
            outcome = report.result(timeout=2)
            assert outcome["finished"] and not outcome["error"]
            assert outcome["end_reason"] == "agent_exit"
            assert outcome["rollout"]["remaining"] == []
            assert len(outcome["attempts"]) == int(bool(first))
            if isinstance(first, list):
                assert outcome["attempts"][0]["outcome"] == "agent_exit"
                assert not outcome["results"]
            assert ep.dones == [{"agent_exit": True, "note": "Agent requested exit"}]


def test_target_rejection_remains_terminal_during_hold(tmp_path):
    with running(tmp_path) as (ep, _, report):
        ep.status["last_reject"] = "jump"
        ep.rejected = 1
        result = report.result(timeout=2)
        assert not result["finished"] and "jump" in result["error"]
        assert len(ep.dones) == 1 and ep.dones[0]["error"]


def test_physical_abort_keeps_sender_but_allows_no_further_selection(tmp_path):
    with running(tmp_path) as (ep, channel, report):
        with Session.attach(channel.path, timeout_s=2) as agent:
            request = next(agent.events())
            request.respond("abort_contact")
            wait_for(lambda: channel.active.log[0]["selected"] == "abort_contact")
            start = len(ep.commands)
            wait_for(lambda: len(ep.commands) > start + 10)
            assert not channel.active.pending and ep.active
            ep.stop()
            result = report.result(timeout=2)
            assert "Operator Stop required" in result["rollout"]["reason"]
            assert not result["rollout"]["skills"]


def test_failed_step_abandons_remaining_choices(tmp_path):
    for first in ("inspect_scene", "fail", "abort_contact", "conflict", "failed_overall"):
        with running(tmp_path, sequences=True) as (ep, channel, report):
            with Session.attach(channel.path, timeout_s=3) as agent:
                request = next(agent.events())
                request.respond([first, "recover"])
                if first == "abort_contact":
                    wait_for(lambda: channel.active.log[0]["selected"] == [first, "recover"])
                    count = len(ep.commands)
                    wait_for(lambda: len(ep.commands) >= count + 6)
                    assert not channel.active.pending
                else:
                    offered = agent.observe()
                    assert offered["context"]["attempt"] == 1
                    assert not offered["context"].get("remaining")
                    if first == "conflict":
                        assert "lost sight" in offered["context"]["reason"]
                    if first == "failed_overall":
                        assert offered["context"]["reason"] == "failed"
                ep.stop()
                assert [a["skill"] for a in report.result(timeout=2)["attempts"]] == [first]


def test_switching_peers_drops_the_remaining_sequence(tmp_path):
    with running(tmp_path, sequences=True) as (ep, channel, report):
        with Session.attach(channel.path, timeout_s=3) as agent:
            offered = agent.run(["recover", "inspect_scene"])
            assert offered["context"]["remaining"] == ["inspect_scene"]
        wait_for(lambda: channel.peer is None)
        with Session.attach(channel.path, timeout_s=3) as new_peer:
            assert not new_peer.observe()["context"].get("remaining")
            assert new_peer.run("resume")["context"]["attempt"] == 1
            ep.stop()
            assert len(report.result(timeout=2)["attempts"]) == 1


@pytest.mark.parametrize("selection", [["recover", "inspect_scene"], "resume"])
def test_accepted_reply_cannot_cross_a_reconnect(tmp_path, monkeypatch, selection):
    from dfc_skill_server.decisions import Decisions

    accepted, release = threading.Event(), threading.Event()
    original = Decisions.ask

    def delayed(self, *args, **kwargs):
        answer = original(self, *args, **kwargs)
        if answer == selection:
            accepted.set()
            release.wait(3)
        return answer

    monkeypatch.setattr(Decisions, "ask", delayed)
    with running(tmp_path, sequences=True) as (ep, channel, report):
        with Session.attach(channel.path, timeout_s=3) as agent:
            if selection == "resume":
                assert "resume" in agent.run("recover")["choices"]
            next(agent.events()).respond(selection)
            assert accepted.wait(2)
        wait_for(lambda: channel.peer is None)
        with Session.attach(channel.path, timeout_s=3) as replacement:
            wait_for(lambda: channel.peer is not None)
            release.set()
            offer = replacement.observe()
            assert offer["context"]["attempt"] == int(selection == "resume")
            assert ("resume" in offer["choices"]) == (selection == "resume")
            assert not offer["context"]["remaining"]
            ep.stop()
            assert not report.result(timeout=2)["error"]


def test_shorter_preview_cannot_erase_a_failed_check(tmp_path, monkeypatch):
    from dfc_skill_server.rollout import Rollout

    replies = iter([{"ok": False, "rows": 50, "error": "bad target"},
                    {"ok": True, "rows": 1}, {"ok": True, "rows": 100}])
    monkeypatch.setattr(Rollout, "_check", lambda self, skill, rows: next(replies))
    with running(tmp_path, sequences=True) as (ep, channel, report):
        with Session.attach(channel.path, timeout_s=3) as agent:
            events = agent.events()
            offer = next(events)
            source = "def run(robot):\n    yield from robot.hold(1)"
            assert offer.tool("design", name="pause_here", source=source)["ok"]
            assert not offer.tool("check", choice="pause_here", rows=100)["ok"]
            preview = offer.tool("check", choice="pause_here")
            assert preview["ok"] and preview["recheck_rows"] == 100
            offer.respond("pause_here")
            refused = next(events)
            assert "100 rows" in refused.data["context"]["check_error"]
            assert "recheck_rows" not in refused.tool("check", choice="pause_here", rows=100)
            ep.stop()
            assert not report.result(timeout=2)["attempts"]
