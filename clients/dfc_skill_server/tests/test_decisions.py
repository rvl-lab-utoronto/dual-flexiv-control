"""Real skill execution and local decision channel, with synthetic robot I/O."""

import base64
import hashlib
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest

from dfc_policy_client import Session
from dfc_skill_server.decisions import AgentChannel
from dfc_skill_server.designs import DesignStore
from dfc_skill_server.execute import run_episode
from dfc_skill_server.rig import Rig
from dual_flexiv_control.layout import DFCStateActionLayout
from dual_flexiv_control.policy.code import SkillLibrary


class Episode:
    sides = ["left", "right"]
    active = dry_run = True
    rejected = 0
    end_reason = None
    end_detail = ""
    instruction = "test"

    def __init__(self):
        self.streams = self
        self.status = {}
        self.force = 6.0
        self.commands = []

    def value(self, stream, max_age_s):
        if stream.endswith("/q"):
            return np.zeros(7)
        if stream.endswith("/gripper"):
            return np.array([0.044, self.force, 0.0])

    def rate(self, hz):
        return SimpleNamespace(sleep=lambda: time.sleep(0.002))

    def q(self, side, max_age_s=None):
        return np.zeros(7)

    home = wait_q = q

    def has_gripper(self, side):
        return True

    def command(self, q, gripper=None, gripper_force=None):
        self.commands.append((q, gripper, gripper_force))

    def done(self, **kwargs):
        self.active, self.end_reason = False, "done"


CHOOSE = '''
def run(robot):
    robot.set_grip_force("right", 8)
    yield robot.action({"left": robot.q("left"), "right": robot.q("right") + 0.002},
                       gripper={"left": 0.75, "right": 1.0})
    answer = yield from robot.agent.choose(
        "Try again?", ["retry", "abort"], timeout_s=3,
        context={"force": robot.grip_force("right")})
    robot.results.update(answer=answer, force=robot.grip_force("right"))
'''

COMPOSE = '''
def run(robot):
    def take():
        yield robot.action({s: robot.q(s) for s in robot.sides}, gripper=1.0)
        return robot.grip_force("right")

    def available():
        return {"take": take} if robot.grip_force("right") >= 5.0 else {}

    robot.results["steps"] = yield from robot.agent.compose(available, max_steps=2, timeout_s=3)
'''


def rig():
    return Rig(DFCStateActionLayout.bimanual_qpos(), skills=SkillLibrary(load=False))


def wait_for(predicate):
    deadline = time.monotonic() + 2
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.001)


@contextmanager
def run(source=CHOOSE, mode="assisted"):
    episode, stub, cancel = Episode(), rig(), threading.Event()
    with TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=1) as pool:
        channel = AgentChannel(Path(directory) / "agent.sock", mode, "example")
        channel.start()
        try:
            with Session.attach(channel.path, timeout_s=2) as client:
                wait_for(lambda: channel.peer is not None)
                decisions = channel.begin("launch-1", cancel)

                def execute():
                    try:
                        return run_episode(episode, stub, source, "example.py", settle_s=0,
                                           stop=cancel, decisions=decisions)
                    finally:
                        decisions.end("finished")

                report = pool.submit(execute)
                try:
                    yield client, episode, decisions.log, report
                finally:
                    cancel.set()
                    report.result(timeout=3)
        finally:
            channel.close()


def test_off_uses_the_default_without_an_agent_connection():
    report = run_episode(Episode(), rig(), CHOOSE, "example.py", settle_s=0)
    assert report["finished"] and report["results"]["answer"] == "abort"


def test_waiting_holds_the_full_command_and_refreshes_before_resuming():
    with run() as (client, episode, log, report):
        assert client.observe()["context"] == {"force": 6.0}
        wait_for(lambda: episode.commands and episode.commands[-1][2])
        start = len(episode.commands)
        wait_for(lambda: len(episode.commands) >= start + 4)
        for q, gripper, force in episode.commands[start:]:
            assert np.allclose(q["right"], 0.002) and np.allclose(q["left"], 0)
            assert gripper == {"left": 0.75, "right": 1.0}
            assert force == {"right": 8.0}
        episode.force = 1.0
        assert client.run("retry", model="fixture")["type"] == "end"
        result = report.result()
        assert result["rows"] == 1
        assert result["results"] == {"answer": "retry", "force": 1.0}
        assert log[0]["status"] == "accepted" and log[0]["model"] == "fixture"


def test_directed_steps_keep_one_episode_and_respect_the_step_budget():
    with run(COMPOSE, "directed") as (client, _, log, report):
        first = client.observe()
        assert first["choices"] == ["take", "finish", "abort"]
        second = client.run("take")
        assert second["context"]["history"] == [{"step": "take", "result": 6.0}]
        assert client.run("take")["type"] == "end"
        assert report.result()["rows"] == len(log) == 2
        assert log[0]["context"]["history"] == []


def test_step_disappearing_during_decision_is_never_executed():
    with run(COMPOSE, "directed") as (client, episode, _, report):
        assert "take" in client.observe()["choices"]
        episode.force = 0.0
        client.run("take")
        result = report.result()
        assert "no longer available" in result["error"]
        assert result["rows"] == 0


def test_cancel_interrupts_a_pending_decision():
    with run() as (client, _, _, report):
        client.observe()
        client.cancel()
        result = report.result(timeout=1)
        assert "cancel" in result["error"]
        assert "answer" not in result["results"]


def test_shadow_completes_without_waiting_for_a_response():
    with run(mode="shadow") as (client, _, log, report):
        assert report.result(timeout=1)["results"]["answer"] == "abort"
        assert client.observe()["shadow"] is True
        assert client.run("retry")["type"] == "end"
        assert log[0]["selected"] == "abort"


def test_notification_with_image_does_not_gate_the_next_choice():
    source = '''
def run(robot):
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    yield from robot.agent.notify("look", images={"front": image})
    robot.results["answer"] = yield from robot.agent.choose("Continue?", ["yes", "abort"])
'''
    with run(source) as (client, _, _, report):
        events = client.events()
        message = next(events).data
        assert message["notify"] and message["shadow"]
        assert base64.b64decode(message["images"]["front"]).startswith(b"\xff\xd8")
        next(events).respond("yes")
        assert list(events) == []
        assert report.result()["results"]["answer"] == "yes"


def test_expired_choice_uses_only_the_declared_default():
    with run(CHOOSE.replace("timeout_s=3", "timeout_s=0.04")) as (client, _, log, report):
        client.observe()
        assert report.result(timeout=1)["results"]["answer"] == "abort"
        assert log[0]["status"] == "timeout" and "reply" not in log[0]


def test_server_rejects_unoffered_choice_even_if_client_skips_validation():
    with run() as (client, _, log, report):
        current = client.observe()
        client._ws.send(json.dumps({"type": "choice", "id": current["id"], "choice": "invalid"}))
        assert report.result(timeout=1)["results"]["answer"] == "abort"
        assert log[0]["status"] == "invalid" and "reply" not in log[0]


@contextmanager
def continuous_offer(*, snapshot=None, tool=None, designs=False, source_enabled=False,
                     simulate_enabled=False, simulation_library=False, simulation_coders=(), **overrides):
    cancel = threading.Event()
    request = {"question": "Pick the next skill", "choices": ["inspect", "retry"],
               "default": "retry", "timeout_s": 3, "context": {}, "images": {}, **overrides}
    with TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=1) as pool:
        channel = AgentChannel(Path(directory) / "agent.sock", "continuous", None)
        channel.start()
        try:
            decisions = channel.begin("launch-1", cancel)
            offer = (lambda: {**request, **snapshot()}) if snapshot else request
            answer = pool.submit(decisions.wait_for_skill, offer, cancel.is_set,
                                 tool=tool, designs=designs, source_enabled=source_enabled,
                                 simulate_enabled=simulate_enabled, simulation_library=simulation_library,
                                 simulation_coders=simulation_coders)
            try:
                yield decisions, answer
            finally:
                cancel.set()
                answer.result(timeout=1)
                decisions.end("operator stop")
        finally:
            channel.close()


@pytest.mark.parametrize("designs,enabled", [(True, False), (False, True)])
def test_optional_tools_require_designs_and_worker_support(designs, enabled):
    calls = []

    def tool(name, **args):
        calls.append(name)
        return {"ok": True}

    with (
        continuous_offer(tool=tool, designs=designs, source_enabled=enabled, simulate_enabled=enabled,
                         tools=["source", "simulate", "remember"],
                         context={"memories": [{"text": "private"}]}) as (session, answer),
        Session.attach(session.channel.path, timeout_s=2, memories=enabled) as client,
    ):
        event = next(client.events())
        assert not {"source", "simulate", "remember"}.intersection(event.data["tools"])
        assert "memories" not in event.data["context"]
        # A custom peer cannot call a capability omitted from this offer.
        for name, args in [("source", {"topic": "robot.hold"}), ("simulate", {}),
                           ("remember", {"key": "sample", "text": "forged"})]:
            client._ws.send(json.dumps({"type": "tool", "id": event.data["id"], "call_id": "x",
                                        "name": name, "arguments": args}))
        event.respond("retry")
        assert answer.result(timeout=1) == "retry"
        assert not calls


@pytest.mark.parametrize("opt_in,designs,metadata", [(False, True, True), (True, False, True), (True, True, False)])
def test_replay_requires_opt_in_and_a_design_offer_with_video_context(opt_in, designs, metadata):
    calls = []
    context = {"replay": {"cameras": ["cam/static/left"]}} if metadata else {}
    with (
        continuous_offer(tool=calls.append, designs=designs, context=context, tools=["replay"]) as (session, answer),
        Session.attach(session.channel.path, timeout_s=2, replay=opt_in) as client,
    ):
        event = next(client.events())
        assert "replay" not in event.data["tools"]
        client._ws.send(json.dumps({"type": "tool", "id": event.data["id"], "call_id": "forged",
                                    "name": "replay", "arguments": {}}))
        event.respond("retry")
        assert answer.result(timeout=1) == "retry"
        assert not calls


def test_replay_returns_frames_on_the_same_offer_without_logging_images():
    calls = []
    context = {"replay": {"cameras": ["cam/static/left"], "now_s": 50}}

    def tool(name, **args):
        calls.append((name, args))
        return {"ok": True, "timestamps_s": [1.03], "image": "REPLAYJPEG"}

    with (
        continuous_offer(tool=tool, designs=True, context=context) as (session, answer),
        Session.attach(session.channel.path, timeout_s=2, replay=True) as client,
    ):
        event = next(client.events())
        assert "replay" in event.data["tools"] and event.data["context"] == context
        client._ws.send(json.dumps({"type": "tool", "id": event.data["id"], "call_id": "bad",
                                    "name": "replay", "arguments": {"path": "other.mp4"}}))
        assert "error" in client._receive(call_id="bad")["result"]
        args = {"attempt": 1, "camera": "cam/static/left", "timestamps_s": [1]}
        assert event.tool("replay", **args)["image"] == "REPLAYJPEG"
        assert calls == [("replay", args)] and not answer.done()
        assert "REPLAYJPEG" not in json.dumps(session.log)
        event.respond("retry")
        assert answer.result(timeout=1) == "retry"


def test_source_requires_one_topic_and_keeps_the_decision_open():
    calls = []

    def tool(name, **args):
        calls.append((name, args))
        return {"ok": True, "source": "private implementation"}

    with (
        continuous_offer(tool=tool, designs=True, source_enabled=True) as (session, answer),
        Session.attach(session.channel.path, timeout_s=2) as client,
    ):
        event = next(client.events())
        assert {"docs", "source"} <= set(event.data["tools"])
        invalid = [{}, {"topic": ""}, {"topic": "  "}, {"topic": 1}, {"topic": "robot", "path": "x"},
                   {"topic": "/etc/passwd"}, {"topic": "../skills/old.py"}]
        for i, args in enumerate(invalid):
            client._ws.send(json.dumps({"type": "tool", "id": event.data["id"], "call_id": str(i),
                                        "name": "source", "arguments": args}))
            assert "error" in client._receive(call_id=str(i))["result"]
        result = event.tool("source", topic="robot.hold")
        assert result == {"ok": True, "source": "private implementation"}
        assert calls == [("source", {"topic": "robot.hold"})]
        assert "private implementation" not in json.dumps(session.inspection())
        assert not answer.done()
        event.respond("retry")
        assert answer.result(timeout=1) == "retry"


def test_simulate_rejects_invalid_wire_arguments_and_never_changes_check_permission():
    calls = []

    def tool(name, **args):
        calls.append((name, args))
        return {"ok": True, "digest": hashlib.sha256(args.get("source", "").encode()).hexdigest()}

    with (
        continuous_offer(tool=tool, designs=True, simulate_enabled=True) as (session, answer),
        Session.attach(session.channel.path, timeout_s=2) as client,
    ):
        event = next(client.events())
        assert "simulate" in event.data["tools"] and "source" not in event.data["tools"]
        invalid = [{"choice": "retry", "source": "both"}, {"choice": ["retry"]},
                   {"choice": "absent"}, {"rows": True}, {"blocks": [[1, 2, 3, "four"]]}]
        for i, args in enumerate(invalid):
            client._ws.send(json.dumps({"type": "tool", "id": event.data["id"], "call_id": str(i),
                                        "name": "simulate", "arguments": args}))
            assert "error" in client._receive(call_id=str(i))["result"]
        assert not calls
        assert event.tool("simulate")["ok"]
        preview = event.tool("simulate", source="private trial", blocks=[])
        with pytest.raises(ValueError, match="successful check"):
            event.run_program(preview["digest"])
        client._ws.send(json.dumps({"type": "run", "id": event.data["id"], "digest": preview["digest"]}))
        event.discard()
        event = next(client.events())
        assert session.log[0]["status"] == "invalid"
        digest = event.tool("check", source="checked program")["digest"]
        assert event.tool("simulate", choice="retry", rows=5)["ok"]
        assert calls == [("simulate", {}), ("simulate", {"source": "private trial", "blocks": []}),
                         ("check", {"source": "checked program"}), ("simulate", {"choice": "retry", "rows": 5})]
        assert not answer.done() and "private trial" not in json.dumps(session.inspection())
        event.run_program(digest)
        assert answer.result(timeout=1) == {"digest": digest}


def test_simulation_library_validates_both_peers_and_only_commits_in_active_offers():
    calls = []

    def tool(tool_name, **args):
        if tool_name in ("save_simulation", "develop_simulation"):
            with args.pop("commit_guard")():
                calls.append((tool_name, args))
        else:
            calls.append((tool_name, args))
        return {"ok": True, "digest": "simulator"}

    with (
        continuous_offer(tool=tool, designs=True, simulation_library=True,
                         simulation_coders=("codex",)) as (session, answer),
        Session.attach(session.channel.path, timeout_s=2) as client,
    ):
        event = next(client.events())
        project = {"name": "Tilted", "summary": "sample", "files": {"simulator.py": "# private\n" * 12000}}
        edit = {"name": "Tilted", "agent": "codex", "instruction": "Add roll", "revision": 1}
        invalid = [
            ("list_simulations", {"scope": "other"}),
            ("inspect_simulation", {"name": "Tilted", "filename": "../private"}),
            ("save_simulation", {**project, "commit_guard": "forged"}),
            ("develop_simulation", {**edit, "agent": "fable"}),
            ("develop_simulation", {**edit, "source": "x", "choice": "retry"}),
            ("simulation_job", {"job_id": "a" * 32, "wait_s": 20}),
            ("simulate", {}),  # No default on this profile
            ("simulate", {"simulation": "Tilted", "revision": True}),
        ]
        for i, (name, args) in enumerate(invalid):
            with pytest.raises(ValueError):
                event.tool(name, **args)
            client._ws.send(json.dumps({"type": "tool", "name": name, "call_id": str(i),
                                        "id": event.data["id"], "arguments": args}))
            assert "error" in client._receive(call_id=str(i))["result"]
        assert not calls
        expected = [
            ("save_simulation", project),
            ("list_simulations", {}),
            ("inspect_simulation", {"name": "Tilted", "revision": 1, "filename": "simulator.py"}),
            ("develop_simulation", edit),
            ("simulation_job", {"job_id": "a" * 32, "wait_s": 15}),
            ("simulate", {"simulation": "Tilted", "revision": 2, "choice": "retry",
                          "blocks": [[0, 0, .02, .5, .5, .5, .5]]}),
        ]
        for name, args in expected:
            assert event.tool(name, **args)["ok"]
        assert calls == expected and not answer.done()
        assert "private" not in json.dumps(session.inspection())
        assert "Add roll" not in json.dumps(client.history())
        assert event.data["choices"] == ["inspect", "retry"]
        with pytest.raises(ValueError, match="successful check"):
            event.run_program("simulator")
        event.respond("retry")
        assert answer.result(timeout=1) == "retry"


def test_simulation_coder_availability_is_refreshed_for_each_offer():
    coders = []
    with (
        continuous_offer(tool=lambda *_: {}, designs=True, simulation_library=True,
                         simulation_coders=("codex",),
                         snapshot=lambda: {"context": {"simulation_coders": list(coders)}}) as (session, answer),
        Session.attach(session.channel.path, timeout_s=2) as client,
    ):
        event = next(client.events())
        assert "simulation_job" in event.data["tools"] and "develop_simulation" not in event.data["tools"]
        coders.append("fable")
        client._ws.send(json.dumps({"type": "choice", "id": event.data["id"], "choice": "invalid"}))
        event.discard()
        event = next(client.events())
        assert "develop_simulation" in event.data["tools"]
        assert event.data["context"]["simulation_coders"] == ["fable"]
        event.respond("retry")
        assert answer.result(timeout=1) == "retry"


def test_remember_validates_both_peers_and_never_trusts_a_supplied_scope_or_guard():
    calls = []

    def tool(name, key, text, commit_guard):
        with commit_guard():
            calls.append((name, key, text))
        return {"ok": True, "key": key}

    with (
        continuous_offer(tool=tool, designs=True) as (session, answer),
        Session.attach(session.channel.path, timeout_s=2, memories=True) as client,
    ):
        event = next(client.events())
        valid = {"key": "A" * 64, "text": "é" * 512}
        invalid = [{}, {"text": "only"}, {"key": "only"}]
        invalid += [{**valid, "key": k} for k in ("", "_a", "1", "a/b", "é", "a" * 65, 1)]
        invalid += [{**valid, "text": t} for t in ("", "  ", False, "é" * 513)]
        invalid += [{**valid, k: "forged"} for k in ("scope", "launch_id", "commit_guard", "source")]
        for i, args in enumerate(invalid):
            with pytest.raises(ValueError):
                event.tool("remember", **args)
            client._ws.send(json.dumps({"type": "tool", "name": "remember", "call_id": str(i),
                                        "id": event.data["id"], "arguments": args}))
            assert "error" in client._receive(call_id=str(i))["result"]
        assert not calls
        assert event.tool("remember", **valid) == {"ok": True, "key": valid["key"]}
        assert calls == [("remember", valid["key"], valid["text"])]
        assert not answer.done()
        event.respond("retry")
        assert answer.result(timeout=1) == "retry"


def test_designs_and_compositions_are_available_without_a_new_offer():
    calls = []

    def tool(tool_name, **args):
        calls.append((tool_name, args))
        if tool_name == "inspect":
            return {"source": "private code"} if "skill" in args else {"output": "private output"}
        if tool_name == "check":
            choice = args["choice"]
            return {"ok": True, "checked": choice if isinstance(choice, str) else choice[0],
                    "rows": args.get("rows", 1), "stage": "checked", "output": "private output"}
        assert tool_name == "design"
        payload = args["source"] if "source" in args else json.dumps(args["steps"])
        result = {"ok": True, "name": args["name"], "revision": args.get("revision", 0) + 1,
                  "summary": args.get("summary", ""), "digest": hashlib.sha256(payload.encode()).hexdigest()}
        if "steps" in args:
            result["steps"] = args["steps"]
        else:
            result["source"] = args["source"]
        return result

    choices = ["hold", "retry", "resume"]
    context = {"options": {"retry": {"summary": "Try again"}}, "skills": ["retry"]}
    with continuous_offer(tool=tool, designs=True, choices=choices, context=context) as (session, answer):
        with Session.attach(session.channel.path, timeout_s=2) as client:
            event = next(client.events())
            assert event.data["tools"] == ["python", "check", "run", "design", "inspect", "docs",
                                           "compose", "check_wiring"]
            assert event.tool("inspect", skill="retry") == {"source": "private code"}
            assert event.tool("inspect", code="private code") == {"output": "private output"}
            event.tool("design", name="take", source="private code")
            assert "take" in event.data["choices"]
            revision = event.tool("design", name="take", revision=1,
                                  source="private edit", summary="Take one")
            assert revision["revision"] == 2 and "source" not in revision
            assert event.tool("check", choice="take")["checked"] == "take"
            steps = ["take", "retry", "take"]
            event.tool("design", name="many", steps=steps)
            assert event.tool("check", choice=steps, rows=10)["checked"] == "take"
            assert calls[-1] == ("check", {"choice": steps, "rows": 10})
            assert event.data == client.observe()
            row, = session.inspection()["decisions"]
            assert row["choices"] == event.data["choices"] == [*choices, "take", "many"]
            assert row["context"] == event.data["context"]
            assert row["context"]["skills"] == ["retry", "take", "many"]
            options = row["context"]["options"]
            assert options["retry"] == {"summary": "Try again"}
            assert options["take"] == {"summary": "Take one", "arguments": {}, "designed": True,
                                       "revision": 2, "digest": revision["digest"]}
            assert options["many"]["steps"] == steps
            trace = row["tool_calls"][-1]
            assert trace == {"name": "check", "status": "ok", "latency_ms": trace["latency_ms"],
                             "skill": "take", "rows": 10, "stage": "checked"}
            assert "private" not in json.dumps([session.log, row, client.history()])
            assert not answer.done()
            event.respond(["take", "many", "take"], model="fixture")
            assert answer.result(timeout=1) == ["take", "many", "take"]
            assert session.log[0]["selected"] == ["take", "many", "take"]


@pytest.mark.parametrize("name,args", [
    ("check", {"choice": "retry"}),
    ("design", {"name": "take", "source": "private code"}),
    ("design", {"name": "take", "steps": ["retry"], "source": "private code"}),
])
def test_design_or_diagnostic_check_revokes_raw_program_permission(name, args):
    digest = hashlib.sha256(b"private code").hexdigest()

    def tool(tool_name, **kwargs):
        return {"ok": True, "digest": digest, "name": "take", "revision": 1, "summary": "Take"}

    with continuous_offer(tool=tool, designs=True) as (session, answer):
        with Session.attach(session.channel.path, timeout_s=2) as client:
            events = client.events()
            event = next(events)
            assert event.tool("check", source="private code")["digest"] == digest
            result = event.tool(name, **args)
            if "steps" in args:
                assert "error" in result
            else:
                assert result["ok"]
            with pytest.raises(ValueError, match="digest"):
                event.run_program(digest)
            client._ws.send(json.dumps({"type": "run", "id": event.data["id"], "digest": digest}))
            event.discard()
            next(events).respond("retry")
            assert answer.result(timeout=1) == "retry"
            assert session.log[0]["status"] == "invalid"


def test_design_capabilities_are_opt_in_and_sequences_checked_on_both_peers():
    calls = []

    def tool(tool_name, **args):
        calls.append(tool_name)
        return {"ok": True}

    choices = ["hold", "retry", "resume"]
    for enabled in (False, True):
        with continuous_offer(tool=tool, designs=enabled, choices=choices) as (session, answer):
            with Session.attach(session.channel.path, timeout_s=2) as client:
                events = client.events()
                invalid = [[], ["hold"], ["resume"], ["retry"] * 9, ["invalid"], [1]]
                if not enabled:
                    invalid.append(["retry"])
                for steps in invalid:
                    event = next(events)
                    if enabled:
                        assert "error" in event.tool("design", name="take", steps=steps)
                        assert "error" in event.tool("check", choice=steps)
                    else:
                        with pytest.raises(ValueError, match="not offered"):
                            event.tool("design", name="take", source="private code")
                        with pytest.raises(ValueError, match="not offered"):
                            event.tool("check", choice="retry")
                    with pytest.raises(ValueError):
                        event.respond(steps)
                    client._ws.send(json.dumps({"type": "choice", "id": event.data["id"],
                                                "choice": steps}))
                    event.discard()
                current = next(events)
                assert not calls and all(row["status"] == "invalid" for row in session.log[:-1])
                expected = ["retry"] * 8 if enabled else "retry"
                current.respond(expected)
                assert answer.result(timeout=1) == expected


def test_tools_share_the_offer_and_only_a_checked_digest_can_run():
    owner, calls = [], []

    def snapshot():
        owner.append(threading.get_ident())
        return {}

    def tool(name, **args):
        calls.append((threading.get_ident(), name, args))
        if name == "python":
            return {"output": "private output", "image": "private jpeg"}
        return {"ok": True, "digest": hashlib.sha256(args["source"].encode()).hexdigest()}

    with continuous_offer(snapshot=snapshot, tool=tool) as (session, answer):
        with Session.attach(session.channel.path, timeout_s=2) as client:
            event = next(client.events())
            assert event.data["tools"] == ["python", "check", "run"]
            result = event.tool("python", code="private code")
            assert result == {"output": "private output", "image": "private jpeg"}
            first = event.tool("check", source="private source", rows=10)["digest"]
            last = event.tool("check", source="next source")["digest"]
            with pytest.raises(ValueError, match="digest"):
                event.run_program(first)
            assert not answer.done() and client.observe()["id"] == event.data["id"]
            event.run_program(last, model="fixture")
            assert answer.result(timeout=1) == {"digest": last}
            assert calls == [(owner[0], "python", {"code": "private code"}),
                             (owner[0], "check", {"source": "private source", "rows": 10}),
                             (owner[0], "check", {"source": "next source"})]
            row, = session.inspection()["decisions"]
            assert row["selected"] == "run" and row["digest"] == last and row["model"] == "fixture"
            assert [c["name"] for c in row["tool_calls"]] == ["python", "check", "check"]
            assert "private" not in json.dumps([row, session.log, client.history()])


def test_tools_are_opt_in_and_only_for_the_current_continuous_decision():
    with continuous_offer(tools=["python", "check", "run"]) as (session, answer):
        with Session.attach(session.channel.path, timeout_s=2) as client:
            event = next(client.events())
            assert "tools" not in event.data
            event.data["tools"] = ["python", "run"]
            with pytest.raises(ValueError, match="not offered"):
                event.tool("python", code="no")
            client._ws.send(json.dumps({"type": "run", "id": event.data["id"], "digest": "0" * 64}))
            event.respond("inspect")
            assert answer.result(timeout=1) == "inspect"
    with run() as (client, _, _, report):
        event = next(client.events())
        with pytest.raises(ValueError, match="not offered"):
            event.tool("check", source="no")
        event.respond("abort")
        assert report.result(timeout=1)["results"]["answer"] == "abort"


def test_server_rejects_stale_and_unchecked_programs_even_with_a_custom_peer():
    def check(name, source):
        return {"ok": True, "digest": hashlib.sha256(source.encode()).hexdigest()}

    with continuous_offer(tool=check) as (session, answer):
        with Session.attach(session.channel.path, timeout_s=2) as client:
            first = next(client.events())
            digest = first.tool("check", source="test")["digest"]
            client._ws.send(json.dumps({"type": "run", "id": first.data["id"], "digest": "0" * 64}))
            first.discard()
            second = next(client.events())
            for old in [first, second]:
                client._ws.send(json.dumps({"type": "run", "id": old.data["id"], "digest": digest}))
            second.discard()
            third = next(client.events())
            third.respond("inspect")
            assert answer.result(timeout=1) == "inspect"
            assert [item["status"] for item in session.log] == ["invalid", "invalid", "accepted"]


@pytest.mark.parametrize("bad", [{"source": "broken"}, {"source": "valid", "rows": 0}, {}])
def test_failed_or_malformed_recheck_revokes_the_previous_digest(bad):
    def check(name, source):
        if source == "broken":
            return {"ok": False, "error": "invalid source"}
        return {"ok": True, "digest": hashlib.sha256(source.encode()).hexdigest()}

    with continuous_offer(tool=check) as (session, answer):
        with Session.attach(session.channel.path, timeout_s=2) as client:
            events = client.events()
            event = next(events)
            digest = event.tool("check", source="valid")["digest"]
            assert "error" in event.tool("check", **bad)
            with pytest.raises(ValueError, match="digest"):
                event.run_program(digest)
            client._ws.send(json.dumps({"type": "run", "id": event.data["id"], "digest": digest}))
            event.discard()
            next(events).respond("inspect")
            assert answer.result(timeout=1) == "inspect"
            assert session.log[0]["status"] == "invalid"


def test_tool_finishing_after_deadline_cannot_authorize_the_next_decision():
    def check(name, source):
        time.sleep(0.25)
        return {"ok": True, "digest": hashlib.sha256(source.encode()).hexdigest()}

    with continuous_offer(tool=check, timeout_s=0.15) as (session, answer):
        with Session.attach(session.channel.path, timeout_s=2) as client:
            events = client.events()
            event = next(events)
            with pytest.raises(TimeoutError):
                event.tool("check", source="old source")
            event.discard()
            next(events).respond("inspect")
            assert answer.result(timeout=1) == "inspect"
            assert session.log[0]["status"] == "timeout" and "digest" not in session.log[0]


@pytest.mark.parametrize("invalidate", ["timeout", "disconnect", "stop"])
@pytest.mark.parametrize("operation", ["design", "remember"])
def test_blocked_save_revalidates_the_offer_before_commit(tmp_path, invalidate, operation):
    store = DesignStore(tmp_path / "private", {"profile": "demo"}, set())
    entered, finished = threading.Event(), threading.Event()

    def tool(tool_name, **args):
        try:
            entered.set()
            if tool_name == "remember":
                return {"ok": True, **store.remember(**args, launch_id="test")}
            assert tool_name == "design"
            return {"ok": True, **store.save(**args)}
        finally:
            finished.set()

    with continuous_offer(tool=tool, designs=True, timeout_s=0.5) as (session, _):
        with Session.attach(session.channel.path, timeout_s=2, memories=True) as client:
            event = next(client.events())
            assert event.tool("design", name="scan", source="original")["revision"] == 1
            entered.clear()
            finished.clear()
            with closing(sqlite3.connect(store.path)) as blocker:
                if invalidate == "disconnect":
                    # Readers can otherwise delay COMMIT while the channel lock blocks detach.
                    blocker.execute("BEGIN")
                    blocker.execute("SELECT name FROM designs").fetchall()
                else:
                    blocker.execute("BEGIN IMMEDIATE")
                client._ws.send(json.dumps({
                    "type": "tool", "id": event.data["id"], "call_id": "blocked", "name": operation,
                    "arguments": ({"name": "scan", "revision": 1, "source": "expired"} if operation == "design"
                                  else {"key": "scan", "text": "expired"}),
                }))
                assert entered.wait(1)
                if invalidate == "timeout":
                    wait_for(lambda: time.monotonic_ns() >= event.data["deadline_ns"])
                elif invalidate == "disconnect":
                    client.close()
                    wait_for(lambda: session.channel.peer is None)
                else:
                    session.cancel.set()
                assert not finished.is_set()
            assert finished.wait(1)
            assert not store.memories()
            assert store.get("scan")["source"] == "original"
            assert store.save("scan", revision=1, source="later")["revision"] == 2


def test_tool_errors_do_not_end_or_authorize_the_offer(monkeypatch):
    monkeypatch.setattr("dfc_skill_server.decisions._MAX_EVENT_BYTES", 4096)
    calls = []

    def tool(name, **args):
        calls.append(name)
        if name == "check":
            return {"ok": True, "digest": "0" * 64}
        if args["code"] == "bad":
            raise ValueError("private exception")
        return {"image": "x" * 8000}

    with continuous_offer(tool=tool) as (session, answer):
        with Session.attach(session.channel.path, timeout_s=2) as client:
            event = next(client.events())
            for rows in [True, -1, 10001]:
                assert "error" in event.tool("check", source="test", rows=rows)
            assert "error" in event.tool("check", source="a" * 50000)
            assert not calls
            assert "error" in event.tool("check", source="test")
            assert "error" in event.tool("python", code="bad")
            assert "error" in event.tool("python", code="big")
            assert "private" not in json.dumps(session.inspection())
            with pytest.raises(ValueError, match="digest"):
                event.run_program("0" * 64)
            event.respond("inspect")
            assert answer.result(timeout=1) == "inspect"


def test_disconnect_during_tool_does_not_lock_channel_or_deliver_into_a_new_offer():
    entered, release = threading.Event(), threading.Event()

    def tool(name, **args):
        entered.set()
        release.wait(2)
        return {"output": "old"}

    with continuous_offer(tool=tool) as (session, answer):
        with Session.attach(session.channel.path, timeout_s=2) as client:
            first = client.observe()
            client._ws.send(json.dumps({"type": "tool", "id": first["id"], "name": "python",
                                        "call_id": "test", "arguments": {"code": "test"}}))
            assert entered.wait(1)
        try:
            wait_for(lambda: session.channel.peer is None)
            with Session.attach(session.channel.path, timeout_s=2) as second:
                wait_for(lambda: session.channel.peer is not None)
                release.set()
                event = next(second.events())
                assert event.data["id"] != first["id"]
                event.respond("inspect")
                assert answer.result(timeout=1) == "inspect"
        finally:
            release.set()


def test_auto_agent_cannot_take_another_rollout_or_displace_a_manual_peer():
    with continuous_offer() as (session, answer):
        channel = session.channel
        with Session.attach(channel.path, timeout_s=2, launch_id="earlier") as client:
            with pytest.raises(ConnectionError):
                client.observe()
        assert channel.peer is None and not session.log
        with Session.attach(channel.path, timeout_s=2, model="manual") as manual:
            manual.observe()
            with Session.attach(channel.path, timeout_s=2, launch_id="launch-1") as auto:
                with pytest.raises(ConnectionError):
                    auto.observe()
            assert channel.model == "manual" and not answer.done()
            next(manual.events()).respond("inspect")
            assert answer.result(timeout=1) == "inspect"


def test_continuous_agent_can_join_and_rejoin_but_never_stop_the_rollout():
    with continuous_offer() as (session, answer):
        channel = session.channel
        assert channel.metadata() == {"mode": "continuous", "skill": None,
                                      "attached": False, "model": None}
        with Session.attach(channel.path, timeout_s=2, model="one") as client:
            first = client.observe()
            assert first["default"] is None and first["mode"] == "continuous"
        wait_for(lambda: channel.peer is None)
        assert not answer.done() and not session.cancel.is_set()
        with Session.attach(channel.path, timeout_s=2, model="two") as client:
            second = client.observe()
            assert second["id"] != first["id"]
            client.cancel()
            wait_for(lambda: channel.peer is None)
        assert not answer.done() and not session.cancel.is_set()
        with Session.attach(channel.path, timeout_s=2, model="three") as client:
            last = next(client.events())
            assert last.data["run_id"] == first["run_id"]
            assert channel.metadata()["model"] == "three"
            client._ws.send(json.dumps({"type": "choice", "id": first["id"], "choice": "retry"}))
            last.respond("inspect")
            assert answer.result(timeout=1) == "inspect"
        assert [r["status"] for r in session.log] == ["disconnected", "disconnected", "accepted"]
        assert not session.pending


def test_continuous_offers_are_fresh_for_the_peer_that_receives_them():
    snapshots = []
    release = threading.Event()

    def snapshot():
        snapshots.append(len(snapshots) + 1)
        if len(snapshots) == 1:
            release.wait(1)
        return {"context": {"frame": snapshots[-1]}, "choices": ["hold", "resume"]}

    with continuous_offer(snapshot=snapshot) as (session, answer):
        channel = session.channel
        wait_for(answer.running)
        assert not snapshots
        with Session.attach(channel.path, timeout_s=2):
            wait_for(lambda: snapshots)
        wait_for(lambda: channel.peer is None)
        with Session.attach(channel.path, timeout_s=2) as client:
            wait_for(lambda: channel.peer is not None)
            release.set()
            event = next(client.events())
            assert event.data["context"] == {"frame": 2}
            event.respond("hold")
            assert answer.result(timeout=1) == "hold"


def test_continuous_expired_or_invalid_replies_never_select_the_default(monkeypatch):
    monkeypatch.setattr("dfc_skill_server.decisions._MAX_EVENTS", 2)
    monkeypatch.setattr("dfc_policy_client.session._CONTINUOUS_HISTORY_ENTRIES", 2)
    with continuous_offer(timeout_s=0.2, context={"data": "x" * 5000}) as (session, answer):
        with Session.attach(session.channel.path, timeout_s=2) as client:
            offers = client.events()
            old = next(offers)
            wait_for(lambda: session.log[0]["status"] == "timeout")
            old.respond("retry")  # Valid skill, expired id.
            invalid = next(offers)
            client._ws.send(json.dumps({"type": "choice", "id": invalid.data["id"],
                                        "choice": "unlisted"}))
            invalid.discard()
            current = next(offers)
            history = session.inspection()["decisions"]
            assert [e["id"] for e in client.history()] == [invalid.data["id"], current.data["id"]]
            assert old.data["id"] not in client._seen
            assert [entry["status"] for entry in history] == ["invalid", "pending"]
            assert all(entry["selected"] is None and entry["truncated"] for entry in history)
            assert not answer.done()
            current.respond("inspect")
            assert answer.result(timeout=1) == "inspect"
            assert len(session._large) == len(session.log) == 2


def test_continuous_operator_can_interrupt_while_waiting_for_peer_or_reply():
    with continuous_offer() as (session, answer):
        session.cancel.set()
        assert answer.result(timeout=1) is None
    with continuous_offer() as (session, answer):
        with Session.attach(session.channel.path, timeout_s=2) as client:
            client.observe()
            session.cancel.set()
            assert answer.result(timeout=1) is None
            assert session.log[-1]["status"] == "cancelled" and not session.pending


def test_directed_jenga_wrapper_can_finish_after_inspection_without_moving():
    from dfc_skill_server.catalog import Catalog

    wrapper = Path(__file__).resolve().parents[3] / "examples/refinement/jenga_directed.py"
    library = SkillLibrary(load=False)
    library.add_source(wrapper.read_text(), str(wrapper))
    library.add_source('''
def wood_observe(*args):
    """Synthetic tower."""
    return {"layers": 7}

def wood_play_plan(*args):
    """Synthetic decision."""
    return {"status": "push"}

def wooden_jenga_handoff(*args):
    """Fail on any accidental handoff."""
    raise ValueError("a handoff was not requested")
''', "helpers.py")
    entry = Catalog.build(library).get("jenga_directed")
    robot = rig().robot()
    robot.agent.mode = "directed"
    robot.stream = lambda *_: np.ones((1, 1))
    robot.stream_age = lambda *_: 0.2
    robot.camera = lambda *_: np.ones((1, 1, 3), dtype=np.uint8)
    steps = library.jenga_directed(robot, {"block_size_m": [0.15, 0.05, 0.03]})
    assert entry.task == "wooden_jenga_handoff"
    assert next(steps).choices == ["inspect_tower", "finish", "abort"]
    offered = steps.send("inspect_tower")
    assert "wooden_jenga_handoff" in offered.choices
    assert offered.context["history"][0]["result"]["layers"] == 7
    import pytest
    with pytest.raises(StopIteration):
        steps.send("finish")
    assert robot.results["jenga"]["status"] == "no_handoff"
