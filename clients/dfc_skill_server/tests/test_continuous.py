"""One synthetic rollout from initial hold through replacements and operator Stop."""

import json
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
from dfc_skill_server.rollout import Skill, _result_context
from dual_flexiv_control.policy.code import SkillLibrary


@pytest.mark.parametrize("continuous,setting,seconds", [
    (True, None, 120), (True, "47.5", 47.5), (False, "47.5", 30),
])
def test_step_budget_keeps_heartbeat_deadline(monkeypatch, continuous, setting, seconds):
    from dfc_skill_server import isolated
    from dual_flexiv_control.policy.code import SkillError

    monkeypatch.delenv("DFC_CAP_STEP_TIMEOUT_S", raising=False)
    if setting:
        monkeypatch.setenv("DFC_CAP_STEP_TIMEOUT_S", setting)
    now = 0.0

    def receive(timeout):
        nonlocal now
        assert 0 < timeout <= 2
        if timeout <= 0.5:
            now += timeout
            raise TimeoutError("worker timed out")
        now += 0.5
        return {"type": "heartbeat"}

    worker = SimpleNamespace(sock=None, stopped=lambda: False, process=SimpleNamespace(poll=lambda: None),
                             receive=lambda _: {"type": "ready", "continuous_version": 2})
    monkeypatch.setattr(isolated, "Worker", lambda *args, **kwargs: worker)
    monkeypatch.setattr(isolated, "send", lambda *args: None)
    monkeypatch.setattr(isolated, "send_streams", lambda *args: None)
    monkeypatch.setattr(isolated, "time", SimpleNamespace(monotonic=lambda: now))
    robot_rig = rig()
    robot_rig.skills.image = "synthetic"
    robot_rig.skills.inputs = lambda: {}
    policy = isolated.RemotePolicy(robot_rig, robot_rig.robot(), Episode(), "", "test.py",
                                   {}, "fake", SimpleNamespace(task=None, stream_names={}),
                                   None, lambda: False, continuous=continuous)
    worker.receive = receive
    if continuous:
        with pytest.raises(SkillError, match=f"timed out after {seconds} seconds"):
            policy.infer(None)
    else:
        with pytest.raises(TimeoutError, match="worker timed out"):
            policy.infer(None)
    assert now == seconds


@pytest.mark.parametrize("continuous,age_ns,expected", [
    (True, 50_000_000, "accepted"),
    (True, 50_000_001, "recoverable"),
    (True, 52_170_000, "recoverable"),
    (False, 52_170_000, "fatal"),
    (True, -1, "fatal"),
])
def test_worker_target_age_is_checked_before_applying_state(monkeypatch, continuous, age_ns, expected):
    from dfc_skill_server import isolated
    from dual_flexiv_control.policy.code import SkillError

    now = 1_000_000_000
    monkeypatch.setattr(isolated, "time", SimpleNamespace(monotonic=lambda: 1., monotonic_ns=lambda: now))
    monkeypatch.setattr(isolated, "send", lambda *a: None)
    policy = isolated.RemotePolicy.__new__(isolated.RemotePolicy)
    policy.continuous, policy.step_timeout_s = continuous, 120
    policy.rig, policy.latencies, policy.finished = rig(), [], False
    policy.robot = SimpleNamespace(commanded_grippers={"left"}, grip_force_limits={"left": 8},
                                   results={"phase": "approach"})
    message = {"type": "target", "t_ns": now - age_ns, "row": [0.] * policy.rig.layout.dim,
               "force": {"right": 12}, "commanded_grippers": ["left", "right"], "finished": False,
               "handoff": "paused" if continuous else None,
               "results": {"phase": "unconfirmed", "requires_operator": True}}
    policy.worker = SimpleNamespace(sock=None, receive=lambda _: message)
    if expected == "accepted":
        policy.infer(None)
        assert policy.handoff == "paused" and policy.latencies == [50]
        assert policy.robot.grip_force_limits == {"right": 12}
        return
    with pytest.raises(RuntimeError, match="stale worker target") as error:
        policy.infer(None)
    assert isinstance(error.value, SkillError) == (expected == "recoverable")
    assert policy.robot.commanded_grippers == {"left"} and policy.robot.grip_force_limits == {"left": 8}
    assert policy.robot.results == {"phase": "approach"}
    assert not policy.latencies and not policy.handoff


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
    "Simulate an older skill that wrote a flag before raising."
    yield from robot.hold(0.01)
    robot.results["requires_operator"] = True
    raise RuntimeError("unconfirmed retreat")


def metadata(robot):
    "Legacy result fields are ordinary data at handoff and return."
    robot.results["requires_operator"] = True
    yield from robot.handoff("checkpoint")
    robot.results["metadata"] = {"status": "ok", "requires_operator": True}
"""


class Live(Episode):
    def __init__(self):
        super().__init__()
        self.dones = []
        self.info = {"agent_exit": True}  # Even an older controller cannot enable agent exit.

    def done(self, **kwargs):
        self.dones.append(kwargs)
        super().done(**kwargs)

    def stop(self):
        self.end_reason, self.active = "stopped", False


@contextmanager
def running(tmp_path, *, sequences=False, skill_bank=None):
    (tmp_path / "demo.py").write_text(SOURCE)
    robot_rig = rig()
    robot_rig.skills = SkillLibrary(tmp_path)
    options = {name: Skill(Entry(name, "demo.py", SOURCE, success_status=["ok"]), {}, {})
               for name in robot_rig.skills.names()}
    settings = {}
    if sequences:
        from dfc_skill_server.designs import DesignStore

        settings = {"programs": (robot_rig, "fake", options["recover"].entry), "skill_bank": skill_bank,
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


@pytest.mark.parametrize("setting,seconds", [(None, 600), ("900.5", 900.5)])
def test_continuous_decision_deadline(tmp_path, monkeypatch, setting, seconds):
    monkeypatch.delenv("DFC_CAP_DECISION_TIMEOUT_S", raising=False)
    if setting:
        monkeypatch.setenv("DFC_CAP_DECISION_TIMEOUT_S", setting)
    with running(tmp_path) as (_, channel, _):
        with Session.attach(channel.path, timeout_s=3) as agent:
            offer = agent.observe()
            assert offer["timeout_s"] == seconds
            assert offer["deadline_ns"] - offer["t_ns"] == int(seconds * 1e9)
            assert offer["default"] is None


def test_full_review_reaches_the_next_agent_privately(tmp_path):
    from dfc_agent.persistent import _checkpoint
    from dfc_skill_server.designs import DesignStore

    store = DesignStore(tmp_path / "designs", {"profile": "recover"}, set())
    store.remember_review({"launch_id": "prior", "t": 2}, "preliminary")
    text = "Codex review " + "界" * 1500 + "\nGenerality — Fixed crop missed a shifted block."
    store.apply_reflection([], launch_id="prior", previous=[], started=1, summary=text)
    with running(tmp_path, sequences=True) as (_, channel, report):
        with Session.attach(channel.path, timeout_s=3, memories=True) as agent:
            offer = next(agent.events()).data
            prompt = json.loads(_checkpoint(offer, False)[0]["text"])
            assert prompt["last_review"]["text"] == text
            assert "episode_review" not in prompt and "memories" not in prompt
            assert "Fixed crop" not in json.dumps([agent.history(), channel.active.inspection()])
    assert "Fixed crop" not in json.dumps(report.result())


def test_indexed_offer_includes_full_review_and_reads_only_requested_profile_keys(tmp_path):
    from dfc_agent.persistent import _checkpoint
    from dfc_skill_server.designs import DesignStore

    store = DesignStore(tmp_path / "designs", {"profile": "recover"}, set())
    other = DesignStore(tmp_path / "designs", {"profile": "elsewhere"}, set())
    other.remember("foreign", "other profile", launch_id="other")
    for i in [*range(9), 10, 9]:
        catalog = other if i == 10 else store
        launch = f"{i:032x}"
        catalog.remember_review({"launch_id": launch, "t": i}, "preliminary")
        catalog.apply_reflection([], launch_id=launch, previous=[], started=i,
                                 summary=f"private review #{i}.", experiment={
                                     "ended": i, "episode": i, "scores": {"correctness": i % 6},
                                     "skills": [{"name": "align", "revision": i + 1}]})
    store.remember("grip", "private grip note", launch_id="prior")
    store.remember("geometry", "private geometry note", launch_id="prior")
    store.remember_review({"launch_id": "prior", "t": 11}, "preliminary")
    text = "Codex review " + "界" * 1500 + "\nGenerality — Fixed crop missed a shifted block."
    store.apply_reflection([], launch_id="prior", previous=[], started=1, summary=text)
    with running(tmp_path, sequences=True) as (_, channel, report):
        with Session.attach(channel.path, timeout_s=3, memories="indexed") as agent:
            event = next(agent.events())
            assert "recall" in event.data["tools"]
            assert "private grip" not in str(event.data) and "foreign" not in str(event.data)
            prompt = json.loads(_checkpoint(event.data, False)[0]["text"])
            assert set(prompt["memory_index"]) == {"grip", "geometry"}
            assert prompt["last_review"]["text"] == text and "memories" not in prompt
            assert [r["text"] for r in prompt["earlier_reviews"]] == ["private review #9.", "private review #8."]
            assert "private review #7." not in str(prompt)
            page = event.tool("experiments")
            assert page["next_offset"] == 8 and "private review" not in str(page)
            assert [r["episode"] for r in page["experiments"]] == list(range(9, 1, -1))
            page = event.tool("experiments", offset=8)
            assert page["next_offset"] is None and len(page["experiments"]) == 2
            match, = event.tool("experiments", query="REVIEW #0.", axis="correctness", score=0, episode=0)["experiments"]
            assert "strategy" not in match and "plan" not in match
            detail = event.tool("experiments", launch_id=match["launch_id"])["experiment"]
            assert detail["review"] == "private review #0." and "plan" not in detail
            assert event.tool("experiments", launch_id=f"{10:032x}").get("error")
            for args in ({"offset": -1}, {"episode": True}, {"launch_id": "../file"}, {"axis": "correctness"},
                         {"score": -1, "axis": "smoothness"}, {"axis": "../", "score": 5},
                         {"scope": "other"}, {"query": ""}):
                with pytest.raises(ValueError, match="experiments"):
                    event.tool("experiments", **args)
            for args in ({"keys": []}, {"keys": ["grip", "grip"]}, {"keys": [None]},
                         {"keys": ["grip"], "scope": "elsewhere"}, {"keys": ["../file"]}):
                with pytest.raises(ValueError, match="recall"):
                    event.tool("recall", **args)
            assert event.tool("recall", keys=["foreign"]).get("error")
            result = event.tool("recall", keys=["grip"])
            assert result["ok"] and result["memories"][0]["text"] == "private grip note"
            assert "geometry" not in str(result) and "launch_id" not in str(result)
            assert event.tool("remember", key="grip", text="private update")["ok"]
            assert event.tool("recall", keys=["grip"])["memories"][0]["text"] == "private update"
            assert "private" not in str([agent.history(), channel.active.inspection()])
        wait_for(lambda: channel.peer is None)
        with Session.attach(channel.path, timeout_s=3) as agent:
            event = next(agent.events())
            assert not {"experiments", "recall"}.intersection(event.data["tools"])
            assert "memories" not in event.data["context"]
    assert "private" not in str(report.result())


def test_skill_bank_is_optional_read_only_and_keeps_other_tasks_out_of_choices(tmp_path):
    calls = []

    def bank(**args):
        calls.append(args)
        return {"read_only": True, "name": "align", "revision": 2, "source": "foreign source"}

    with running(tmp_path, sequences=True, skill_bank=bank) as (_, channel, report):
        with Session.attach(channel.path, timeout_s=3, memories="indexed") as agent:
            event = next(agent.events())
            assert "skill_bank" in event.data["tools"] and not calls
            assert "align" not in event.data["choices"]
            for bad in ({"skill": "align"}, {"profile": "../"}, {"offset": True}, {"query": ""},
                        {"revision": 1}, {"profile": "other", "skill": "align", "revision": False},
                        {"profile": "other", "skill": "align", "query": "x"}, {"scope": "other"}):
                with pytest.raises(ValueError, match="skill_bank"):
                    event.tool("skill_bank", **bad)
            assert not calls
            args = {"profile": "other", "skill": "align", "revision": 2}
            assert event.tool("skill_bank", **args)["source"] == "foreign source"
            assert calls == [args] and "align" not in event.data["choices"]
            assert not event.tool("inspect", skill="align")["ok"]
            with pytest.raises(ValueError):
                event.respond("align")
            assert "foreign source" not in str([agent.history(), channel.active.inspection()])
        wait_for(lambda: channel.peer is None)
        with Session.attach(channel.path, timeout_s=3) as agent:
            event = next(agent.events())
            assert "skill_bank" not in event.data["tools"]
            with pytest.raises(ValueError, match="not offered"):
                event.tool("skill_bank")
    assert "foreign source" not in str(report.result())


def test_agent_memories_require_opt_in_and_persist_across_rollouts(tmp_path):
    with running(tmp_path, sequences=True) as (ep, channel, report):
        with Session.attach(channel.path, timeout_s=3, memories=True) as agent:
            first = next(agent.events())
            assert "remember" in first.data["tools"] and "memories" not in first.data["context"]
            choices = first.data["choices"].copy()
            saved = first.tool("remember", key="lighting", text="private note")
            assert saved["ok"] and saved["key"] == "lighting" and saved["launch_id"] == "rollout"
            assert first.data["choices"] == choices and not report.done()
            assert "private note" not in json.dumps([saved, agent.history(), channel.active.inspection()])
        wait_for(lambda: channel.peer is None)
        with Session.attach(channel.path, timeout_s=3) as agent:
            first = next(agent.events())
            assert "remember" not in first.data["tools"] and "memories" not in first.data["context"]
            with pytest.raises(ValueError, match="not offered"):
                first.tool("remember", key="lighting", text="unauthorized")
            agent._ws.send(json.dumps({"type": "tool", "name": "remember", "id": first.data["id"],
                                       "call_id": "a", "arguments": {"key": "lighting", "text": "unauthorized"}}))
        wait_for(lambda: channel.peer is None)
        assert ep.active
    assert report.result()["attempts"] == []

    with running(tmp_path, sequences=True) as (_, channel, report):
        with Session.attach(channel.path, timeout_s=3, memories=True) as agent:
            first = next(agent.events())
            note, = first.data["context"]["memories"]
            assert note == {"text": "private note", "key": "lighting",
                            "updated_at": saved["updated_at"], "launch_id": "rollout"}
            assert "private note" not in json.dumps([agent.history(), channel.active.log,
                                                     channel.active.inspection()])
            assert first.tool("remember", key="lighting", text="corrected")["ok"]
        wait_for(lambda: channel.peer is None)
        with Session.attach(channel.path, timeout_s=3, memories=True) as agent:
            next_note, = agent.observe()["context"]["memories"]
            assert next_note["text"] == "corrected"
    assert report.result()["attempts"] == []

    with running(tmp_path) as (_, channel, _):
        with Session.attach(channel.path, timeout_s=3, memories=True) as agent:
            offer = agent.observe()
            assert "remember" not in offer.get("tools", ()) and "memories" not in offer["context"]


@pytest.mark.parametrize("setting", ["0", "-1", "nan", "inf", "invalid"])
def test_invalid_continuous_timeout_does_not_change_directed_mode(tmp_path, monkeypatch, setting):
    monkeypatch.setenv("DFC_CAP_DECISION_TIMEOUT_S", setting)
    with pytest.raises(ValueError, match="DFC_CAP_DECISION_TIMEOUT_S"):
        AgentChannel(tmp_path / "unused", "continuous", None)
    assert AgentChannel(tmp_path / "unused", "directed", "test").decision_timeout_s == 120


def test_decision_includes_full_skill_results_beyond_original_limit():
    results = {"diagnostic": {"trace": "x" * 60_000, "status": "ok"}}
    assert _result_context(results) == {"results": results}


@pytest.mark.parametrize("samples", [[1] * 25_000, [float("nan")]], ids=["oversized", "nonfinite"])
def test_decision_preserves_diagnostics_when_compacting_results(samples):
    failure = {"error": "collision", "details": {"links": ["finger", "box"]}}
    latest = {"why": "blocked", "point": [1, 2, 3]}
    results = {"move": {"status": "refused", "attempts": [{}, {**latest, "samples": samples}]},
               "planning_failure": failure}
    context = _result_context(results)
    assert context["results_truncated"]
    assert context["results"]["planning_failure"] == failure
    assert context["results"]["move"] == {"status": "refused", "attempts": [latest]}
    assert len(json.dumps(context["results"], allow_nan=False)) <= 64 << 10
    assert len(results["move"]["attempts"]) == 2
    assert results["move"]["attempts"][-1]["samples"] is samples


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
def test_agent_cannot_exit_even_with_older_controller(tmp_path, first):
    with running(tmp_path, sequences=True) as (ep, channel, report):
        with Session.attach(channel.path, timeout_s=3) as agent:
            start = agent.observe()
            assert "exit" not in start["choices"]
            offered = start
            if first:
                offered = agent.run(first)
            assert "exit" not in offered["choices"]
            with pytest.raises(ValueError):
                agent.run("exit")
            with pytest.raises(ValueError):
                agent.run(["recover", "exit"])
            # Submit a stale choice directly, bypassing the client's validation.
            agent._ws.send(json.dumps({"id": offered["id"], "type": "choice", "choice": "exit"}))
            wait_for(lambda: channel.active.log[-1]["id"] != offered["id"])
            assert channel.active.log[-2]["status"] == "invalid"
            current = channel.active.log[-1]
            assert "exit" not in current["choices"]
            if isinstance(first, list):
                assert current["context"]["remaining"] == ["inspect_scene"]
                assert "resume" in current["choices"]
            assert ep.active and not report.done() and not ep.dones
            ep.stop()
            outcome = report.result(timeout=2)
            assert outcome["finished"] and not outcome["error"]
            assert outcome["end_reason"] == "stopped"
            assert len(outcome["attempts"]) == int(bool(first))
            if isinstance(first, list):
                assert outcome["attempts"][0]["outcome"] == "interrupted"
                assert not outcome["results"]
            assert not ep.dones


def test_target_rejection_remains_terminal_during_hold(tmp_path):
    with running(tmp_path) as (ep, _, report):
        ep.status["last_reject"] = "jump"
        ep.rejected = 1
        result = report.result(timeout=2)
        assert not result["finished"] and "jump" in result["error"]
        assert len(ep.dones) == 1 and ep.dones[0]["error"]


def test_result_fields_cannot_suspend_decisions_or_override_success(tmp_path):
    with running(tmp_path, sequences=True) as (ep, channel, report):
        with Session.attach(channel.path, timeout_s=3) as agent:
            paused = agent.run(["metadata", "recover"])
            assert paused["context"]["results"]["requires_operator"] is True
            assert "resume" in paused["choices"]
            following = agent.run("resume")
            assert following["context"]["skill"] == "recover"
            assert following["context"]["attempt"] == 2
            ep.stop()
            assert report.result(timeout=2)["attempts"][0]["success"] is True


def test_failed_step_abandons_remaining_choices(tmp_path):
    for first in ("inspect_scene", "fail", "abort_contact", "conflict", "failed_overall"):
        with running(tmp_path, sequences=True) as (ep, channel, report):
            with Session.attach(channel.path, timeout_s=3) as agent:
                request = next(agent.events())
                request.respond([first, "recover"])
                offered = agent.observe()
                assert offered["context"]["attempt"] == 1
                assert not offered["context"].get("remaining")
                assert "recover" in offered["choices"] and "resume" not in offered["choices"]
                if first == "abort_contact":
                    assert "unconfirmed retreat" in offered["context"]["reason"]
                    assert offered["context"]["results"]["requires_operator"] is True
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


def test_ordered_workspace_refusal_returns_to_same_agent_for_replacement(tmp_path, monkeypatch):
    def command(self, *, q, order, gripper=None, gripper_force=None):
        if q["right"][0] > .002:
            self.rejected += 1
            self.status = {"order": (order[0] + 1, order[1] - 1), "rejected": self.rejected,
                           "workspace_rejections": self.rejected, "last_reject": "camera mount clearance"}
        else:
            self.commands.append((q, gripper, gripper_force))
            self.status = {**self.status, "order": order}
        return True

    original = Live.__init__

    def init(self):
        original(self)
        self.info["lookahead_steps"] = 3

    monkeypatch.setattr(Live, "__init__", init)
    monkeypatch.setattr(Live, "command", command)
    with running(tmp_path, sequences=True) as (ep, channel, report):
        with Session.attach(channel.path, timeout_s=3) as agent:
            offer = agent.run(["inspect_scene", "recover"])
            context = offer["context"]
            assert "camera mount clearance" in context["reason"]
            assert context["remaining"] == [] and "resume" not in offer["choices"]
            np.testing.assert_allclose(context["target"]["q"]["right"], .001)
            assert context["target"]["gripper"] is None and context["target"]["gripper_force"] is None
            assert ep.active and not report.done()
            assert agent.run("recover")["context"]["reason"] == "between transfers"
            assert ep.active and ep.rejected == 1
            ep.stop()
    result = report.result()
    assert result["finished"] and not result["error"]
    assert result["attempts"][0]["outcome"] == "error" and result["attempts"][0]["end_row"] == 0
    assert all(grip is None and force is None for _, grip, force in ep.commands)


def test_declared_skill_wiring_is_read_only_and_on_demand(tmp_path):
    declaration = {"inputs": {"image": {"type": "RGBImage"}}, "outputs": {"image": {"type": "RGBImage"}},
                   "parameters": {}, "preconditions": ["fresh image"]}
    with running(tmp_path, sequences=True) as (_, channel, report):
        with Session.attach(channel.path, timeout_s=3) as agent:
            event = next(agent.events())
            assert event.data["declaration_schema"] == "dfc.morsl.v1"
            assert "check_wiring" in event.data["tools"]
            saved = event.tool("design", name="observe", source="def run(robot): yield from robot.hold()",
                               declaration=declaration)
            assert saved["declaration_origin"] == "declared" and "source" not in saved
            assert "declaration" not in event.data["context"]["options"]["observe"]
            brief = event.tool("inspect", skill="observe", declaration_only=True)
            assert "source" not in brief and brief["declaration"] == saved["declaration"]
            choices = list(event.data["choices"])
            args = dict(output="image", consumer="skill:observe", input="image")
            check = event.tool("check_wiring", producer="skill:observe", **args)
            assert check["compatible"] and check["revisions"] == [1, 1]
            assert not event.tool("check_wiring", producer="bank:other/foreign", **args)["ok"]
            assert choices == event.data["choices"]
    assert "fresh image" not in str(report.result())
