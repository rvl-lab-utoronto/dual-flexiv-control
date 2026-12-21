"""Continuous Claude tool use, without a provider connection or robot."""

import hashlib
import json
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dfc_agent import attach, persistent
from dfc_agent.model import ModelError
from dfc_policy_client import session


class Block(SimpleNamespace):
    def model_dump(self, mode):
        return vars(self)


def use(tool, **kwargs):
    return SimpleNamespace(stop_reason="tool_use", content=[
        Block(type="thinking", signature="signed", thinking="example"),
        Block(type="tool_use", id=f"id-{tool}", name=tool, input=kwargs)])


def offer(**kwargs):
    data = dict(type="decision", mode="continuous", run_id="launch", id="first",
                tools=["python", "check", "run"], choices=["hold", "look"], timeout_s=60,
                context={"task": "Look at the blocks", "options": {"look": {}}},
                question="What next?", images={"static": "CAMERA"}, deadline_ns=time.monotonic_ns() + 60_000_000_000)
    return {**data, **kwargs}


@pytest.mark.parametrize("images", [False, True])
def test_opus_attach_reuses_context_and_runs_only_the_checked_source(monkeypatch, images, dashboard_prompt):
    sdk = MagicMock()
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=sdk))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    ws = MagicMock()
    monkeypatch.setattr(session, "unix_connect", MagicMock(return_value=ws))
    create = sdk.return_value.with_options.return_value.messages.create
    source = "def run(robot):\n    yield from robot.handoff('look again')"
    digest = hashlib.sha256(source.encode()).hexdigest()
    calls = [use("python", code="before = streams.last('right/q', 5)"),
             use("check", source=source, rows=5), use("run"), use("choose", choice="resume")]
    create.side_effect = calls
    inbox = [offer()]

    def sent(raw):
        reply = json.loads(raw)
        if reply["type"] == "tool":
            result = ({"output": "measured", "image": "PYTHONJPEG"} if reply["name"] == "python"
                      else {"ok": True, "digest": digest})
            inbox.append({"type": "tool_result", "id": "first", "run_id": "launch",
                          "call_id": reply["call_id"], "result": result})
        elif reply["type"] == "run":
            assert reply["digest"] == digest and reply["id"] == "first"
            inbox.append(offer(id="second", choices=["hold", "look", "resume"],
                               context={"task": "Look at the blocks", "skill": "program",
                                        "reason": "look again", "results": {"pixels": 52}}))
        else:
            assert reply["id"] == "second" and reply["choice"] == "resume"
            inbox.append({"type": "end", "run_id": "launch", "reason": "stopped"})

    ws.send.side_effect = sent
    ws.recv.side_effect = lambda timeout: json.dumps(inbox.pop(0))
    assert attach.main(["--agent", "opus"] + (["--send-images"] if images else [])) == 0
    headers = session.unix_connect.call_args.kwargs["additional_headers"]
    assert headers["X-DFC-Agent-Memories"] == "1"
    assert headers.get("X-DFC-Agent-Replay") == ("1" if images else None)
    sdk.return_value.with_options.assert_called_once_with(max_retries=2)
    assert [json.loads(item.args[0])["type"] for item in ws.send.call_args_list] == [
        "tool", "tool", "run", "choice"]
    requests = [c.kwargs for c in create.call_args_list]
    assert [len(r["messages"]) for r in requests] == [1, 3, 5, 7]
    assert all(r["system"] == dashboard_prompt.read_text() and 0 < r["timeout"] <= 60 for r in requests)
    assert [t["name"] for t in requests[0]["tools"]] == ["choose", "python", "check", "run"]
    history = requests[-1]["messages"]
    assert requests[1]["messages"][1]["content"] is calls[0].content
    # The legacy schema gained "resume", invalidating the earlier signatures.
    assert requests[-1]["tools"] != requests[0]["tools"]
    assert history[1]["content"] == [calls[0].content[-1]]
    assert history[2]["content"][0]["tool_use_id"] == "id-python"
    assert "look again" in history[-1]["content"][1]["text"]
    assert "pixels" in history[-1]["content"][1]["text"]
    assert "measured" in str(history) and "before =" in str(history)
    assert ("CAMERA" in str(history)) == images
    assert ("PYTHONJPEG" in str(history)) == images


AGENT_PROMPT = "Shared dashboard instructions with operator_steering."


def make_conversation(*replies):
    client = MagicMock()
    client.messages.create.side_effect = replies
    peer = persistent.Conversation(client, "claude-opus-5-5", False, system_prompt=AGENT_PROMPT)
    request = MagicMock(data=offer())
    return peer, request


DESIGN_TOOLS = ["python", "check", "run", "design", "inspect", "compose"]


def test_dashboard_prompt_is_snapshotted_once_across_tool_changes(dashboard_prompt):
    client = MagicMock()
    saved = attach.read_prompt(dashboard_prompt.parent)
    peer = persistent.Conversation(client, "opus", False, system_prompt=saved)
    dashboard_prompt.write_text("new instructions")
    for tools in ([{"name": "design"}], []):
        peer._reply(tools, [], time.monotonic_ns() + 10**9, 100)
        assert client.messages.create.call_args.kwargs["system"] == saved
    assert attach.read_prompt(dashboard_prompt.parent) == "new instructions"


SOURCE = "def run(robot):\n    yield from robot.handoff('inspect')"


def test_queue_sysid_is_local_and_leaves_the_same_offer_open(monkeypatch, tmp_path, dashboard_prompt):
    launch = "a" * 32
    outbox = tmp_path / "outbox"
    sdk, ws = MagicMock(), MagicMock()
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=sdk))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    monkeypatch.setattr(session, "unix_connect", MagicMock(return_value=ws))
    ws.recv.side_effect = [
        json.dumps(offer(run_id=launch, tools=DESIGN_TOOLS)),
        json.dumps({"type": "end", "run_id": launch, "reason": "stopped"}),
    ]
    create = sdk.return_value.with_options.return_value.messages.create
    hypotheses = {"impact": "First touch has a larger peak.", "release": "Release decays slowly."}
    requests = [use("queue_sysid", focus=k, hypothesis=v, decision_note="Flag the contact discrepancy.")
                for k, v in hypotheses.items()]
    create.side_effect = requests + [use("choose", choice="hold")]
    assert attach.main(["--agent", "opus", "--sysid-outbox", str(outbox),
                        "--socket", str(dashboard_prompt.parent / "agent.sock"), "--send-images"]) == 0
    ws.send.assert_called_once()
    assert json.loads(ws.send.call_args.args[0]) == {
        "type": "choice", "choice": "hold", "id": "first", "model": "anthropic:claude-opus-5-5"}
    files = list(outbox.iterdir())
    assert len(files) == 2
    for path in files:
        assert path.match(f"{launch}-*.json") and not path.stat().st_mode & 0o077
    notes = {note["focus"]: note for note in (json.loads(p.read_text()) for p in files)}
    for k, v in hypotheses.items():
        assert notes[k] == {"version": 1, "launch_id": launch, "decision_id": "first",
                            "focus": k, "hypothesis": v}
    first, second, last = [c.kwargs for c in create.call_args_list]
    assert first["tools"] == second["tools"] == last["tools"]
    tool = next(t for t in first["tools"] if t["name"] == "queue_sysid")
    assert tool["input_schema"]["required"] == ["decision_note", "focus", "hypothesis"]
    assert str(outbox) not in str(last)
    for call in (second, last):
        result = call["messages"][-1]["content"][0]
        assert not result["is_error"] and json.loads(result["content"][0]["text"])["queued"]


def test_queue_sysid_requires_opt_in_and_a_design_offer(tmp_path):
    assert attach.main(["--model", "human", "--sysid-outbox", str(tmp_path)]) == 2
    for configured, tools in [(None, DESIGN_TOOLS), (tmp_path, ["python", "check", "run"])]:
        peer, request = make_conversation(
            use("queue_sysid", focus="general", hypothesis="Poor fit"), use("choose", choice="hold"))
        peer.sysid_outbox = configured
        request.data = offer(run_id="b" * 32, tools=tools)
        assert peer.respond(request) == "hold"
        request.tool.assert_not_called()
        assert peer.history[0][0][2][0]["is_error"]
        assert "queue_sysid" not in {t["name"] for t in peer.client.messages.create.call_args.kwargs["tools"]}
    assert not list(tmp_path.iterdir())


def test_queue_sysid_rejects_malformed_arguments_without_publishing(tmp_path):
    peer, request = make_conversation(
        use("queue_sysid", focus="general", hypothesis="Mismatch", task="force"),
        use("queue_sysid", focus="general", hypothesis={"image": "private"}),
        use("queue_sysid", focus="unknown", hypothesis="Mismatch"),
        use("queue_sysid", focus="sliding", hypothesis=" "),
        use("queue_sysid", focus="impact", hypothesis="a" * 501),
        use("choose", choice="hold"))
    peer.sysid_outbox = tmp_path
    request.data = offer(run_id="b" * 32, tools=DESIGN_TOOLS)
    assert peer.respond(request) == "hold"
    request.tool.assert_not_called()
    assert all(entry[0][2][0]["is_error"] for entry in list(peer.history)[:-1])
    assert not list(tmp_path.iterdir())


def test_queue_sysid_recovers_from_io_failure(tmp_path):
    outbox = tmp_path / "private-name"
    outbox.write_text("occupied")
    peer, request = make_conversation(
        use("queue_sysid", focus="release", hypothesis="Force decays slowly."),
        use("choose", choice="hold"))
    peer.sysid_outbox = outbox
    request.data = offer(run_id="b" * 32, tools=DESIGN_TOOLS)
    assert peer.respond(request) == "hold"
    request.tool.assert_not_called()
    assert peer.history[0][0][2][0]["is_error"]
    assert str(outbox) not in str(peer.client.messages.create.call_args)
    assert outbox.read_text() == "occupied"


def design_offer(*results, tools=DESIGN_TOOLS, **context):
    """Use the real session SDK with an in-memory rollout peer."""
    inbox = [offer(tools=tools)]
    inbox[0]["context"].update(context)
    sent = []
    results = iter(results)

    def send(raw):
        frame = json.loads(raw)
        sent.append(frame)
        if frame["type"] == "tool":
            inbox.append({"type": "tool_result", "run_id": "launch", "id": frame["id"],
                          "call_id": frame["call_id"], "result": next(results)})

    ws = MagicMock()
    ws.send.side_effect = send
    ws.recv.side_effect = lambda timeout: json.dumps(inbox.pop(0))
    return next(session.Session(ws, 60).events()), sent


def test_review_is_optional_and_bound_to_the_newly_saved_revision(monkeypatch):
    run = MagicMock(return_value=SimpleNamespace(stdout=b'{"advice":"Verify the second end."}'))
    monkeypatch.setattr(subprocess, "run", run)
    saved = dict(ok=True, name="align", summary="Align", revision=1, digest=hashlib.sha256(SOURCE.encode()).hexdigest())
    request, sent = design_offer(saved, {**saved, "source": SOURCE, "extra": "private"})
    peer, _ = make_conversation(use("design", name="align", source=SOURCE),
                                use("request_review", question="Any gaps?", skill="align", evidence="One test."),
                                use("choose", choice="hold"))
    peer.design_reviewer = "/opt/dfc/scripts/dfc-reflect"
    assert peer.respond(request) == "hold"
    assert [f.get("name", f["type"]) for f in sent] == ["design", "inspect", "choice"]
    run.assert_called_once()
    command, = run.call_args.args
    assert command[:3] == [peer.design_reviewer, "--codex", "--design"]
    assert 0 < int(command[3]) < run.call_args.kwargs["timeout"] < 60
    calls = peer.client.messages.create.call_args_list
    assert json.loads(run.call_args.kwargs["input"]) == {
        "acting_tools": {t["name"]: t["description"] for t in calls[1].kwargs["tools"]},
        "task": "Look at the blocks",
        "question": "Any gaps?", "designer_evidence": "One test.",
        "skill": {"name": "align", "revision": 1, "source": SOURCE}}
    assert calls[0].kwargs["tools"] == calls[-1].kwargs["tools"]
    result = calls[-1].kwargs["messages"][-1]["content"][0]
    assert json.loads(result["content"][0]["text"]) == {
        "advice": "Verify the second end.", "skill": "align", "revision": 1}


def test_review_requires_opt_in_and_rejects_stale_or_invalid_requests(monkeypatch):
    run = MagicMock()
    monkeypatch.setattr(subprocess, "run", run)
    request, sent = design_offer(dict(ok=True, name="look", revision=1, digest="old", source=SOURCE),
                                 options={"look": {"revision": 2, "digest": "new"}})
    assert "request_review" not in {t["name"] for t in persistent._tools(request.data, False)}
    assert "request_review" not in {t["name"] for t in persistent._tools(offer(), False, review=True)}
    peer, _ = make_conversation(use("request_review", question=" "), use("request_review", question="?", path="x"),
                                use("request_review", question="?", skill="look"), use("choose", choice="hold"))
    peer.design_reviewer = "/review"
    assert peer.respond(request) == "hold"
    assert [f["type"] for f in sent] == ["tool", "choice"]
    assert "verify the offered" in str(peer.client.messages.create.call_args.kwargs["messages"])
    run.assert_not_called()


@pytest.mark.parametrize("outcome", [subprocess.TimeoutExpired("review", 10), FileNotFoundError("private"),
                                     SimpleNamespace(stdout=b'{"choice":"look"}')])
def test_failed_review_leaves_decision_open(monkeypatch, outcome):
    run = MagicMock(side_effect=[outcome])
    monkeypatch.setattr(subprocess, "run", run)
    request, sent = design_offer()
    peer, _ = make_conversation(use("request_review", question="How could this fail?"),
                                use("choose", choice="hold"))
    peer.design_reviewer = "/review"
    assert peer.respond(request) == "hold"
    run.assert_called_once()
    assert len(sent) == 1 and sent[0]["choice"] == "hold"
    calls = peer.client.messages.create.call_args_list
    assert calls[1].kwargs["messages"][-1]["content"][0]["is_error"]
    assert "private" not in str(calls[1].kwargs["messages"][-1])


def graded_offer(marks, **kwargs):
    data = offer(tools=[*DESIGN_TOOLS, "remember"], **kwargs)
    header = f"Episode 12 was unscored. Codex review with follow-up ({marks})"
    data["context"]["memories"] = [
        {"key": "system.last_review", "updated_at": 12, "text": header + "\n\nGenerality is important."}]
    return data


def test_a_design_session_checkpoint_carries_the_test_set_result():
    """With no rig under the session, the host's own account of it and the last trials reach the model."""
    data = offer(tools=DESIGN_TOOLS)
    assert not {"design_session", "trials"} & json.loads(persistent._checkpoint(data, False)[0]["text"]).keys()
    trials = [{"skill": "build", "status": "finished", "passed": 3, "layouts": 97, "before": {"passed": 1}}]
    data["context"].update(design_session="No robot is under you.", trials=trials)
    prompt = json.loads(persistent._checkpoint(data, False)[0]["text"])
    assert prompt["design_session"] == "No robot is under you." and prompt["trials"] == trials


def test_review_is_its_own_field_and_names_no_priority_or_plan():
    data = graded_offer("correctness 1/5, robustness 4/5")
    note = data["context"]["memories"][0]
    note["text"] = note["text"].splitlines()[0] + " [priority=robustness]\n\nRobustness is important."
    opening = json.loads(persistent._checkpoint(data, False, opening=True)[0]["text"])
    assert opening["last_review"] == {"text": note["text"], "updated_at": 12}
    assert not {"memories", "episode_review", "planning", "planning_priority", "episode_plan"} & opening.keys()
    assert "plan" not in {t["name"] for t in persistent._tools(data, False)}
    # Nothing has to precede a design or a launch.
    peer, req = make_conversation(use("choose", choice="look"))
    req.data = data
    assert peer.respond(req) == "look"


def test_pending_grading_is_delivered_as_a_recap_not_a_review():
    data = offer(tools=[*DESIGN_TOOLS, "remember"])
    data["context"]["memories"] = [{"key": "system.last_review", "updated_at": 3,
                                    "text": "Episode 12 was unscored. The run had 2 attempts and 9 agent calls."}]
    opening = json.loads(persistent._checkpoint(data, False, opening=True)[0]["text"])
    assert opening["last_episode_recap"]["updated_at"] == 3 and "last_review" not in opening


@pytest.mark.parametrize("choice", ["scan", ["look", "scan"]])
def test_design_inspect_check_and_choose_in_one_offer(choice):
    saved = {"ok": True, "name": "scan", "revision": 1, "summary": "Look closely",
             "digest": hashlib.sha256(SOURCE.encode()).hexdigest()}
    req, sent = design_offer(saved, {**saved, "source": SOURCE}, {"output": "streams"},
                             {"ok": True, "rows": 0, "handoff": "inspect"})
    peer, _ = make_conversation(
        use("design", name="scan", source=SOURCE, summary=saved["summary"]),
        use("inspect", skill="scan"), use("inspect", code="streams.names()"),
        use("check", choice=choice, rows=12), use("choose", choice=choice))
    assert peer.respond(req) == choice
    assert [frame["id"] for frame in sent] == ["first"] * 5
    assert [(f["name"], f["arguments"]) for f in sent[:-1]] == [
        ("design", {"name": "scan", "source": SOURCE, "summary": saved["summary"]}),
        ("inspect", {"skill": "scan"}), ("inspect", {"code": "streams.names()"}),
        ("check", {"choice": choice, "rows": 12})]
    assert sent[-1] == {"type": "choice", "choice": choice, "id": "first",
                        "model": "anthropic:claude-opus-5-5"}
    assert req.data["context"]["options"]["scan"]["revision"] == 1
    calls = [item.kwargs for item in peer.client.messages.create.call_args_list]
    for call in calls:
        assert call["cache_control"] == {"type": "ephemeral"}
        assert call["max_tokens"] == 64_000
        assert call["system"] == AGENT_PROMPT and 0 < call["timeout"] <= 60
        assert call["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert "streams.image('cam/static/depth')" in call["tools"][1]["description"]
        for description in (call["tools"][0]["description"], call["tools"][1]["description"]):
            assert "robot.sensors" in description and "robot.model" in description
        assert "tools.sam3" in call["tools"][1]["description"]
        assert "tools.foundationstereo_fast" in call["tools"][1]["description"]
        assert "Look at the blocks" not in call["system"]
        assert [tool["name"] for tool in call["tools"]] == ["design", "inspect", "check", "choose"]
        schema = {tool["name"]: tool["input_schema"]["properties"] for tool in call["tools"]}
        assert call["tools"] == calls[0]["tools"]
        assert json.loads(call["messages"][0]["content"][0]["text"])["choices"] == ["hold", "look"]
        assert "source" not in schema["check"]
    assert calls[1]["messages"][1]["content"][0].type == "thinking"
    for before, after in zip(calls, calls[1:]):
        assert before["messages"] == after["messages"][:-2]
    assert json.loads(calls[1]["messages"][-1]["content"][0]["content"][0]["text"]) == saved
    assert all(not exchange[0][2][0]["is_error"] for exchange in peer.history)


def test_edits_require_current_revision_and_failed_edits_keep_saved_skill():
    saved = {"ok": True, "name": "scan", "revision": 1, "summary": "Inspect",
             "digest": "a" * 64, "steps": ["look"]}
    edited = {**saved, "revision": 2, "digest": "b" * 64, "steps": ["look", "look"]}
    req, sent = design_offer(saved, edited, {"ok": False, "error": "invalid definition"},
                             {"ok": False, "error": "check failed"})
    peer, _ = make_conversation(
        use("design", name="scan", steps=["look"]),
        use("design", name="scan", steps=["look", "look"]),
        use("design", name="scan", steps=["look", "look"], revision=1),
        use("design", name="scan", source=SOURCE, revision=1),
        use("design", name="scan", source=SOURCE, revision=2),
        use("check", choice="scan"), use("choose", choice="hold"))
    assert peer.respond(req) == "hold"
    assert [frame.get("name") for frame in sent] == ["design", "design", "design", "check", None]
    assert sent[1]["arguments"] == {"name": "scan", "steps": edited["steps"], "revision": 1}
    assert sent[2]["arguments"]["revision"] == 2
    assert req.data["choices"].count("scan") == 1
    public = req.data["context"]["options"]["scan"]
    assert public["revision"] == 2 and public["steps"] == edited["steps"]
    results = [ex[0][2][0] for ex in peer.history]
    errors = [json.loads(r["content"][0]["text"])["error"] for r in results if r["is_error"]]
    assert errors == ["editing scan requires revision 1", "editing scan requires revision 2",
                      "invalid definition", "check failed"]


def edit_offer(*results, **inspection):
    saved = {"revision": 2, "digest": hashlib.sha256(SOURCE.encode()).hexdigest(), "summary": "Inspect"}
    inspected = {"ok": True, "name": "look", "source": SOURCE, **saved, **inspection}
    return design_offer(inspected, *results, options={"look": {**saved, "designed": True, "arguments": {}}})


def test_design_edits_expand_locally_without_replaying_source_to_claude():
    replacement = SOURCE.replace("inspect", "verify")
    saved = {"ok": True, "name": "look", "revision": 3, "summary": "Inspect",
             "digest": hashlib.sha256(replacement.encode()).hexdigest()}
    req, sent = edit_offer(saved)
    edits = [{"old": "inspect", "new": "verify"}]
    peer, _ = make_conversation(use("design", name="look", revision=2, edits=edits),
                                use("choose", choice="look"))
    assert peer.respond(req) == "look"
    assert [(f["name"], f["arguments"]) for f in sent[:-1]] == [
        ("inspect", {"skill": "look"}),
        ("design", {"name": "look", "revision": 2, "source": replacement})]
    assert req.data["context"]["options"]["look"]["revision"] == 3
    first, second = [call.kwargs for call in peer.client.messages.create.call_args_list]
    assert first["tools"] == second["tools"]
    assert "edits" in first["tools"][0]["input_schema"]["properties"]
    history = second["messages"]
    assert history[-2]["content"][-1].input == {"name": "look", "revision": 2, "edits": edits}
    assert "yield from robot.handoff" not in str(history)
    assert not history[-1]["content"][0]["is_error"]


def test_malformed_or_stale_design_edits_stay_local():
    req, sent = edit_offer()
    edits = [{"old": "inspect", "new": "verify"}]
    peer, _ = make_conversation(
        use("design", name="new_skill", edits=edits),
        use("design", name="look", edits=edits),
        use("design", name="look", revision=1, edits=edits),
        use("design", name="look", revision=2, edits=edits, source=SOURCE),
        use("design", name="look", revision=2, edits=edits, steps=["look"]),
        use("design", name="look", revision=2, edits=[{"old": "inspect"}]),
        use("choose", choice="hold"))
    assert peer.respond(req) == "hold"
    assert [frame["type"] for frame in sent] == ["choice"]
    assert all(ex[0][2][0]["is_error"] for ex in list(peer.history)[:-1])


@pytest.mark.parametrize("inspection,old", [
    ({"revision": 3}, "handoff"), ({"digest": "a" * 64}, "handoff"),
    ({"read_only": True}, "handoff"), ({"name": "other"}, "handoff"),
    ({"source": SOURCE + "\n"}, "handoff"), ({}, "missing"), ({}, "o"),
])
def test_invalid_design_edit_batch_never_saves_a_partial_revision(inspection, old):
    req, sent = edit_offer(**inspection)
    edits = [{"old": "inspect", "new": "verify"}, {"old": old, "new": "updated"}]
    peer, _ = make_conversation(use("design", name="look", revision=2, edits=edits),
                                use("choose", choice="hold"))
    assert peer.respond(req) == "hold"
    assert [f.get("name") for f in sent] == ["inspect", None]
    assert peer.history[0][0][2][0]["is_error"]
    assert req.data["context"]["options"]["look"]["revision"] == 2


def test_long_design_summary_saves_once_and_keeps_original_model_input():
    summary = "a" * 508 + "été" * 30
    clipped = "a" * 508 + "…"
    saved = {"ok": True, "name": "scan", "revision": 1, "summary": clipped,
             "digest": hashlib.sha256(SOURCE.encode()).hexdigest()}
    req, sent = design_offer(saved)
    peer, _ = make_conversation(use("design", name="scan", source=SOURCE, summary=summary),
                                use("choose", choice="hold"))
    assert peer.respond(req) == "hold"
    assert [f.get("name") for f in sent] == ["design", None]
    assert sent[0]["arguments"] == {"name": "scan", "source": SOURCE, "summary": clipped}
    history = peer.client.messages.create.call_args.kwargs["messages"]
    assert history[-2]["content"][-1].input["summary"] == summary
    result = history[-1]["content"][0]
    assert not result["is_error"]
    assert json.loads(result["content"][0]["text"])["summary_truncated"] is True
    assert req.data["context"]["options"]["scan"]["summary"] == clipped


def test_remember_is_optional_and_never_a_skill_or_action():
    note = {"key": "camera_view", "text": "Tall objects can obscure the far edge."}
    req, sent = design_offer({"ok": True, "key": note["key"]}, tools=[*DESIGN_TOOLS, "remember"])
    req.data["context"]["memories"] = [{**note, "updated_at": 123.0, "launch_id": "previous"}]
    peer, _ = make_conversation(use("remember", key="../path", text="invalid"),
                                use("remember", **note), use("choose", choice="hold"))
    assert peer.respond(req) == "hold"
    assert [frame["type"] for frame in sent] == ["tool", "choice"]
    assert sent[0]["name"] == "remember" and sent[0]["arguments"] == note
    assert req.data["choices"] == ["hold", "look"]
    calls = [call.kwargs for call in peer.client.messages.create.call_args_list]
    assert "remember" in {t["name"] for t in calls[0]["tools"]}
    assert all(call["tools"] == calls[0]["tools"] for call in calls)
    prompt = json.loads(calls[0]["messages"][0]["content"][0]["text"])
    assert prompt["memory_index"] == ["camera_view"]
    assert "memories" not in prompt and note["text"] not in str(calls[0])
    assert calls[1]["messages"][-1]["content"][0]["is_error"]
    legacy = {**req.data, "tools": DESIGN_TOOLS}
    assert not {"recall", "remember"}.intersection(t["name"] for t in persistent._tools(legacy, False))
    assert "memory_index" not in json.loads(persistent._checkpoint(legacy, False)[0]["text"])


def test_indexed_failure_and_legacy_snapshot_recall_only_selected_notes():
    note = {"key": "system.last_failure", "text": "Workspace gate rejected a target.", "updated_at": 100}
    req, sent = design_offer({"ok": True, "key": "clearance"}, tools=[*DESIGN_TOOLS, "remember"])
    req.data["context"].update(attempt=0, memories=[note, {"key": "other", "text": "Unrelated", "updated_at": 2}])
    peer, _ = make_conversation(use("recall", keys=["missing"]), use("recall", keys=["system.last_failure"]),
                                use("remember", key="clearance", text="The previous target was rejected."),
                                use("choose", choice="hold"))
    assert peer.respond(req) == "hold"
    assert sent[0]["name"] == "remember" and sent[1]["type"] == "choice"
    first = peer.client.messages.create.call_args_list[0].kwargs["messages"][0]
    prompt = json.loads(first["content"][0]["text"])
    assert prompt["memory_index"] == ["system.last_failure", "other"]
    assert "failure_review" not in prompt and "memories" not in prompt
    calls = peer.client.messages.create.call_args_list
    assert calls[1].kwargs["messages"][-1]["content"][0]["is_error"]
    assert note["text"] not in str(calls[0]) and "Unrelated" not in str(calls)
    result = calls[2].kwargs["messages"][-1]["content"][0]
    assert json.loads(result["content"][0]["text"])["memories"] == [note]
    req.data["context"]["attempt"] = 1
    assert "failure_review" not in json.loads(persistent._checkpoint(req.data, False)[0]["text"])
    req.data["context"]["attempt"] = 0
    legacy = json.loads(persistent._checkpoint({**req.data, "tools": DESIGN_TOOLS}, False)[0]["text"])
    assert "memory_index" not in legacy and "memories" not in legacy


def test_agent_reads_indexed_memories_only_on_request():
    note = {"key": "lighting", "text": "Lamp reflects in glass", "updated_at": 10}
    req, sent = design_offer({"ok": True, "memories": [note]}, tools=[*DESIGN_TOOLS, "remember", "recall"],
                             memories=[{"key": "lighting"}, {"key": "other"}])
    peer, _ = make_conversation(use("recall", keys=["lighting"]), use("choose", choice="hold"))
    assert peer.respond(req) == "hold"
    assert sent[0]["name"] == "recall" and sent[0]["arguments"] == {"keys": ["lighting"]}
    first, second = [call.kwargs for call in peer.client.messages.create.call_args_list]
    assert note["text"] not in str(first)
    assert note["text"] in str(second["messages"][-1]) and sent[1]["type"] == "choice"


def test_agent_can_search_and_open_another_tasks_skill_on_demand():
    hit = {"profile": "single_layer", "name": "packEdges", "revision": 5}
    req, sent = design_offer({"ok": True, "skills": [hit]}, {"ok": True, **hit, "source": "reference code"},
                             tools=[*DESIGN_TOOLS, "skill_bank"])
    peer, _ = make_conversation(use("skill_bank", query="pack"),
                                use("skill_bank", profile="single_layer", skill="packEdges", revision=5),
                                use("choose", choice="hold"))
    assert peer.respond(req) == "hold"
    assert [f.get("name", f["type"]) for f in sent] == ["skill_bank", "skill_bank", "choice"]
    assert "packEdges" not in req.data["choices"]
    first, second, third = [c.kwargs for c in peer.client.messages.create.call_args_list]
    assert "skill_bank()" in str(first["messages"]) and "packEdges" not in str(first)
    assert "packEdges" in str(second) and "reference code" not in str(second)
    assert "reference code" in str(third)


def test_agent_can_open_old_experiments_without_repeating_reviews():
    latest = "Episode 3 was unscored. Codex review (correctness 4/5, generality 3/5, efficiency 3/5, smoothness 3/5)"
    older = "Previous (correctness 5/5, generality 2/5, efficiency 3/5, smoothness 3/5)"
    note = {"key": "system.last_review", "text": latest, "updated_at": 4,
            "earlier_reviews": [{"text": text, "updated_at": i, "launch_id": f"{i:032x}"}
                                for i, text in [(3, older), (2, "Third review"), (1, "Older review")]]}
    req, sent = design_offer({"ok": True, "experiment": {"review": "Older review"}},
                             tools=[*DESIGN_TOOLS, "remember", "recall", "experiments"], memories=[note])
    peer, _ = make_conversation(use("experiments", launch_id=f"{1:032x}"), use("choose", choice="hold"))
    assert peer.respond(req) == "hold"
    assert sent[0]["name"] == "experiments"
    first, second = [c.kwargs for c in peer.client.messages.create.call_args_list]
    opening = json.loads(first["messages"][0]["content"][0]["text"])
    assert "planning_priority" not in opening and "experiment_history" in opening
    assert "memories" not in opening and "episode_review" not in opening
    assert opening["last_review"]["text"] == latest
    assert [m["text"] for m in opening["earlier_reviews"]] == [older, "Third review"]
    assert "Older review" not in str(first) and "Older review" in str(second["messages"][-1])
    req.data["context"]["memories"][0]["text"] = "Updated assessment"
    updated = persistent._checkpoint(req.data, False)
    messages = str(peer._messages(updated, updated, []))
    assert messages.count("Third review") == messages.count("Updated assessment") == 1


def test_review_is_once_per_retained_window_and_updates_when_grading_finishes():
    peer, _ = make_conversation()
    req, _ = design_offer(tools=[*DESIGN_TOOLS, "remember", "recall"])
    note = {"key": "system.last_review", "text": "Preliminary recap", "updated_at": 123}
    req.data["context"]["memories"] = [note, {"key": "calibration"}]
    first = persistent._checkpoint(req.data, False)
    peer._remember(first, [], [])
    req.data["context"]["attempt"] = 1
    second = persistent._checkpoint(req.data, False)
    assert str(peer._messages(second, second, [])).count("Preliminary recap") == 1
    peer._remember(second, [], [])
    peer._trim()
    note["text"] = "Full assessment"
    third = persistent._checkpoint(req.data, False)
    messages = peer._messages(third, third, [])
    assert "Preliminary recap" in str(messages[0]) and "Full assessment" in str(messages[-1])


def test_offline_review_reaches_next_memory_enabled_checkpoint():
    req, _ = design_offer({}, tools=[*DESIGN_TOOLS, "remember"])
    req.data["context"].update(attempt=0, memories=[{"key": "system.last_review", "text": "1 gap.",
                                                   "updated_at": 111.0}])
    prompt = json.loads(persistent._checkpoint(req.data, False)[0]["text"])
    assert prompt["last_episode_recap"]["text"] == "1 gap." and "failure_review" not in prompt
    assert "episode_review" not in prompt and "memories" not in prompt
    req.data["tools"] = DESIGN_TOOLS
    assert "last_episode_recap" not in json.loads(persistent._checkpoint(req.data, False)[0]["text"])


def test_docs_and_reserved_controls_stay_out_of_skills():
    peer, req = make_conversation(
        use("docs", topic="robot.tools"), use("check", choice="exit"),
        use("design", name="exit", source=SOURCE), use("design", name="stop", steps=["exit"]),
        use("choose", choice=["look", "exit"]), use("choose", choice="hold"))
    req.data = offer(tools=[*DESIGN_TOOLS, "docs"], choices=["hold", "look", "exit"])
    req.tool.return_value = {"ok": True, "members": ["robot.tools.sam3"]}
    assert peer.respond(req) == "hold"
    req.respond.assert_called_once_with("hold", model="anthropic:claude-opus-5-5")
    req.tool.assert_called_once_with("docs", topic="robot.tools")
    tools = {t["name"]: t for t in peer.client.messages.create.call_args.kwargs["tools"]}
    assert "docs" in tools and "exit" not in str(tools)
    assert "source" not in tools


def test_planning_capabilities_are_visible_before_any_docs_lookup():
    req, _ = design_offer(tools=[*DESIGN_TOOLS, "docs", "source"])
    peer, _ = make_conversation(use("choose", choice="hold"))
    assert peer.respond(req) == "hold"
    first = peer.client.messages.create.call_args_list[0].kwargs
    descriptions = {tool["name"]: tool["description"] for tool in first["tools"]}
    for name in ("joint_path", "pose_path", "cartesian_path", "bimanual_path"):
        assert f"robot.planning.{name}" in descriptions["inspect"]
    for helper in ("clear", "path_cost", "gripper_touches", "gripper_vertices"):
        assert helper in descriptions["inspect"]
    for tool in ("design", "docs", "source"):
        assert "robot.planning.bimanual_path" in descriptions[tool]
    assert "plan.actions(" in descriptions["design"]
    assert "BimanualPlan.actions" in descriptions["source"]


def test_source_returns_related_helpers_on_demand_and_keeps_the_prompt_prefix():
    topic, helper = "robot.kinematics.ik", "ArmKinematics.ik"
    result = {"ok": True, "topic": topic, "source": "def ik(self): ...", "related": [helper]}
    related = {"ok": True, "topic": helper, "source": "def ik(self): pass", "related": []}
    req, sent = design_offer(result, related, tools=[*DESIGN_TOOLS, "docs", "source"])
    peer, _ = make_conversation(use("source", topic=topic), use("source", topic=helper),
                                use("choose", choice="hold"))
    assert peer.respond(req) == "hold"
    assert [(f["name"], f["arguments"]) for f in sent[:-1]] == [
        ("source", {"topic": topic}), ("source", {"topic": helper})]
    assert sent[-1]["type"] == "choice" and req.data["choices"] == ["hold", "look"]
    first, second, third = [call.kwargs for call in peer.client.messages.create.call_args_list]
    source = next(t for t in first["tools"] if t["name"] == "source")
    schema = source["input_schema"]
    assert schema["required"] == ["topic"] and set(schema["properties"]) == {"topic"}
    assert schema["additionalProperties"] is False
    assert result["source"] not in str(first)
    assert first["tools"] == second["tools"] == third["tools"]
    assert first["system"] == second["system"] == third["system"] == AGENT_PROMPT
    for before, after, expected in ((first, second, result), (second, third, related)):
        assert before["messages"] == after["messages"][:-2]
        assert after["messages"][-2]["content"][0].type == "thinking"
        body = after["messages"][-1]["content"][0]
        assert not body["is_error"] and json.loads(body["content"][0]["text"]) == expected


def test_claude_can_request_a_model_change_poll_the_coder_and_test_the_revision_on_one_offer():
    queue = {"ok": True, "job_id": "a" * 32, "status": "queued"}
    ready = {**queue, "status": "completed", "revision": 2, "summary": "Included tilted objects."}
    request, sent = design_offer(
        {"ok": True}, {"ok": True, "revision": 1}, queue, ready, {"ok": True}, {"ok": True},
        {**queue, "job_id": "b" * 32},
        tools=[*DESIGN_TOOLS, *session.SIMULATION_TOOLS], simulation_coders=["codex"], simulation_default=None)
    edit = {"name": "Lab", "instruction": "Model tilt", "revision": 1}
    peer, _ = make_conversation(
        use("list_simulations"),
        use("save_simulation", name="Lab", summary="new", files={"simulator.py": "pass"}),
        use("develop_simulation", agent="fable", **edit),  # Disabled agent stays local
        use("develop_simulation", agent="codex", **edit, choice="look"),
        use("simulation_job", job_id=queue["job_id"], wait_s=10),
        use("inspect_simulation", name="Lab", revision=2),
        use("simulate", choice="look"),  # No default on this profile
        use("simulate", simulation="Lab", revision=2, choice="look"),
        use("develop_simulation", agent="codex", name="Lab", revision=2, instruction="Compare forces"),
        use("choose", choice="hold"))
    assert peer.respond(request) == "hold"
    assert [x["name"] for x in sent[:-1]] == [
        "list_simulations", "save_simulation", "develop_simulation", "simulation_job",
        "inspect_simulation", "simulate", "develop_simulation"]
    assert sent[-3]["arguments"] == {"simulation": "Lab", "revision": 2, "choice": "look"}
    assert sent[-2]["arguments"]["revision"] == 2
    assert sent[-1]["type"] == "choice" and request.data["choices"] == ["hold", "look"]
    calls = [entry.kwargs for entry in peer.client.messages.create.call_args_list]
    schema = {tool["name"]: tool["input_schema"] for tool in calls[0]["tools"]}
    assert schema["develop_simulation"]["properties"]["agent"]["enum"] == ["codex"]
    assert schema["simulate"]["required"] == ["simulation"]
    result = calls[5]["messages"][-1]["content"][0]
    assert result["tool_use_id"] == "id-simulation_job" and json.loads(result["content"][0]["text"]) == ready


def test_simulation_agent_tools_follow_worker_capabilities():
    data = offer(tools=[*DESIGN_TOOLS, "simulate"])
    tools = {tool["name"]: tool for tool in persistent._tools(data, False)}
    assert "simulation" not in tools["simulate"]["input_schema"]["properties"]
    assert not set(session.SIMULATION_LIBRARY_TOOLS).intersection(tools)
    data["tools"].extend(session.SIMULATION_LIBRARY_TOOLS)
    tools = {tool["name"]: tool for tool in persistent._tools(data, False)}
    assert "simulation" in tools["simulate"]["input_schema"]["properties"]
    assert tools["simulate"]["input_schema"]["required"] == []
    assert "develop_simulation" not in tools
    assert "simulation_job" in tools


def test_replay_reads_metadata_and_frames_without_choosing_or_editing():
    meta = {"cameras": ["cam/static/left"], "now_s": 82,
            "latest_attempt": {"attempt": 3, "skill": "look", "revision": 2, "start_s": 20, "end_s": 80}}
    args = {"attempt": 3, "camera": "cam/static/left", "timestamps_s": [3.25, 3.5]}
    frames = {"ok": True, "frames": [{"time_s": 3.24}, {"time_s": 3.51}], "image": "REPLAYJPEG"}
    req, sent = design_offer({"ok": True, **meta}, frames, tools=[*DESIGN_TOOLS, "replay"], replay=meta)
    peer, _ = make_conversation(use("replay"), use("replay", **args), use("choose", choice="hold"))
    peer.send_images = True
    assert peer.respond(req) == "hold"
    assert [(f["name"], f["arguments"]) for f in sent[:-1]] == [("replay", {}), ("replay", args)]
    assert sent[-1]["type"] == "choice" and req.data["choices"] == ["hold", "look"]
    calls = [call.kwargs for call in peer.client.messages.create.call_args_list]
    assert all(call["tools"] == calls[0]["tools"] for call in calls)
    schema = next(t["input_schema"] for t in calls[0]["tools"] if t["name"] == "replay")
    assert schema["required"] == [] and schema["additionalProperties"] is False
    assert schema["properties"]["timestamps_s"]["maxItems"] == 8
    assert schema["properties"]["count"]["default"] == 6
    assert json.loads(calls[0]["messages"][0]["content"][0]["text"])["replay"] == meta
    result, = calls[-1]["messages"][-1]["content"]
    assert result["tool_use_id"] == "id-replay" and not result["is_error"]
    status, picture = result["content"]
    assert json.loads(status["text"]) == {"ok": True, "frames": frames["frames"]}
    assert picture["source"]["data"] == "REPLAYJPEG"


@pytest.mark.parametrize("images,tools,mode", [
    (False, [*DESIGN_TOOLS, "replay"], "continuous"),
    (True, DESIGN_TOOLS, "continuous"),
    (True, ["replay"], "continuous"),
    (True, [*DESIGN_TOOLS, "replay"], "shadow"),
])
def test_replay_requires_image_consent_and_a_continuous_design_offer(images, tools, mode):
    peer, req = make_conversation(use("replay", attempt=1), use("choose", choice="hold"))
    peer.send_images = images
    req.data = offer(tools=tools, mode=mode, context={"attempt": 1, "replay": {"now_s": 6}})
    assert peer.respond(req) == "hold"
    req.tool.assert_not_called()
    first = peer.client.messages.create.call_args_list[0].kwargs
    assert "replay" not in {t["name"] for t in first["tools"]}
    assert "replay" not in json.loads(first["messages"][0]["content"][0]["text"])


def test_replay_rejects_paths_and_invalid_samples_before_contacting_the_server():
    peer, req = make_conversation(use("replay", path="/tmp/video.mp4"), use("replay", count=1),
                                  use("replay", timestamps_s=[-5]), use("choose", choice="hold"))
    peer.send_images = True
    req.data = offer(tools=[*DESIGN_TOOLS, "replay"], context={"attempt": 2})
    assert peer.respond(req) == "hold"
    req.tool.assert_not_called()
    assert sum(turn[0][2][0]["is_error"] for turn in peer.history) == 3
    assert json.loads(peer.history[0][0][0][0]["text"])["replay"] == {"attempt": 2}


def test_simulate_previews_scene_and_motion_without_saving_or_selecting_a_skill():
    preview = {"ok": True, "blocks": [[0.1, 0, 0.015, 0.2]], "image": "SIMJPEG"}
    req, sent = design_offer(preview, {"ok": True}, {"ok": True}, tools=[*DESIGN_TOOLS, "simulate"])
    peer, _ = make_conversation(use("simulate"), use("simulate", source=SOURCE, blocks=[]),
                                use("simulate", choice="look", rows=20, blocks=preview["blocks"]),
                                use("choose", choice="hold"))
    peer.send_images = True
    assert peer.respond(req) == "hold"
    assert [(f["name"], f["arguments"]) for f in sent[:-1]] == [
        ("simulate", {}), ("simulate", {"source": SOURCE, "blocks": []}),
        ("simulate", {"choice": "look", "rows": 20, "blocks": preview["blocks"]})]
    assert sent[-1]["type"] == "choice" and req.data["choices"] == ["hold", "look"]
    calls = [call.kwargs for call in peer.client.messages.create.call_args_list]
    assert all(call["tools"] == calls[0]["tools"] for call in calls)
    sim = next(t for t in calls[0]["tools"] if t["name"] == "simulate")
    schema = sim["input_schema"]
    assert schema["required"] == [] and schema["additionalProperties"] is False
    assert schema["properties"]["rows"]["default"] == 10000
    assert schema["properties"]["blocks"]["maxItems"] == 64
    body = calls[1]["messages"][-1]["content"][0]["content"]
    assert json.loads(body[0]["text"])["blocks"] == preview["blocks"]
    assert body[1]["source"]["data"] == "SIMJPEG"


@pytest.mark.parametrize("failure", [{"ok": False}, {"error": "PlanningError: path in collision"}])
def test_failed_simulation_replays_as_text_only_even_with_images_enabled(failure):
    report = {**failure, "stage": "run", "rows": 1864}
    req, _ = design_offer({**report, "image": "SIMJPEG"}, {"ok": True},
                          tools=[*DESIGN_TOOLS, "simulate"])
    peer, _ = make_conversation(use("simulate", choice="look"), use("inspect", skill="look"),
                                use("choose", choice="hold"))
    peer.send_images = True
    assert peer.respond(req) == "hold"
    for call in peer.client.messages.create.call_args_list[1:]:
        messages = call.kwargs["messages"]
        result, = messages[2]["content"]
        assert result["is_error"] and result["tool_use_id"] == "id-simulate"
        block, = result["content"]
        assert block["type"] == "text"
        assert json.loads(block["text"]) == {**report, "image_omitted": True}
        assert "SIMJPEG" not in str(messages)


@pytest.mark.parametrize("tools", [DESIGN_TOOLS, ["simulate"], [*DESIGN_TOOLS, "simulate"]])
def test_invalid_or_unavailable_simulation_stays_local(tools):
    peer, req = make_conversation(
        use("simulate", choice="look", source=SOURCE), use("simulate", choice="hold"),
        use("simulate", choice="missing"), use("simulate", blocks=[[1, 2]]), use("choose", choice="hold"))
    req.data = offer(tools=tools)
    assert peer.respond(req) == "hold"
    req.tool.assert_not_called()
    advertised = [t["name"] for t in peer.client.messages.create.call_args.kwargs["tools"]]
    assert ("simulate" in advertised) == ("design" in tools and "simulate" in tools)
    assert sum(turn[0][2][0]["is_error"] for turn in peer.history) == 4


def test_source_rejects_malformed_topics_before_requesting_the_tool():
    peer, req = make_conversation(
        use("source"), use("source", topic="  "), use("source", topic=42),
        use("source", topic="/tmp/code.py"), use("source", topic="JointPlan.sample", extra=True),
        use("choose", choice="hold"))
    req.data = offer(tools=[*DESIGN_TOOLS, "docs", "source"])
    assert peer.respond(req) == "hold"
    req.tool.assert_not_called()
    assert sum(turn[0][2][0]["is_error"] for turn in peer.history) == 5


@pytest.mark.parametrize("tools", [DESIGN_TOOLS, ["python", "check", "run"], []])
def test_exit_is_hidden_and_rejected_even_if_offered_by_older_server(tools):
    peer, req = make_conversation(use("choose", choice="exit"), use("choose", choice="resume"))
    req.data = offer(tools=tools, choices=["hold", "look", "resume", "exit"])
    req.data["context"]["options"]["exit"] = {}
    assert peer.respond(req) == "resume"
    req.respond.assert_called_once_with("resume", model="anthropic:claude-opus-5-5")
    req.tool.assert_not_called()
    first, second = (call.kwargs for call in peer.client.messages.create.call_args_list)
    prompt = json.loads(first["messages"][0]["content"][0]["text"])
    assert prompt["choices"] == ["hold", "look", "resume"] and prompt["skills"] == {"look": {}}
    assert "exit" not in str(first["tools"]) and first["tools"] == second["tools"]
    assert second["messages"][-1]["content"][0]["is_error"]
    assert "exit" in req.data["choices"]  # The original SDK offer is unchanged.


def test_exit_only_offer_is_left_unanswered():
    peer, req = make_conversation()
    req.data = offer(tools=[], choices=["exit"])
    assert peer.respond(req) is None
    req.discard.assert_called_once_with()
    req.respond.assert_not_called()
    peer.client.messages.create.assert_not_called()


def test_only_choose_can_act_and_malformed_calls_stay_local():
    peer, req = make_conversation(
        use("design", name="x", source=SOURCE, steps=["look"]),
        use("design", name="x", steps=["hold"]), use("design", name="x", steps=[]),
        use("inspect", skill="look", code="1"), use("check", source=SOURCE),
        use("choose", choice=["resume"]), use("choose", choice=["look"] * 9),
        use("choose", choice=["unknown"]), use("python", code="1"), use("compose", steps=["look"]),
        use("check", choice="look"), use("run"),
        SimpleNamespace(stop_reason="end_turn", content=[Block(type="text", text="done")]))
    req.data = offer(tools=DESIGN_TOOLS, choices=["hold", "look", "resume"])
    req.tool.return_value = {"ok": True, "digest": "f" * 64}
    assert peer.respond(req) is None
    req.tool.assert_called_once_with("check", choice="look")
    req.run_program.assert_not_called()
    req.respond.assert_not_called()
    req.discard.assert_called_once()


def test_dashboard_prompt_is_shared_across_all_tasks_and_tool_sets():
    def system_for(task, tools):
        peer, req = make_conversation(use("choose", choice="hold"))
        req.data = offer(tools=tools, context={"task": task, "options": {}})
        assert peer.respond(req) == "hold"
        call = peer.client.messages.create.call_args.kwargs
        assert json.loads(call["messages"][0]["content"][0]["text"])["task"] == task
        assert task not in call["system"]
        return call["system"]

    prompt = system_for("Restore the tower", DESIGN_TOOLS)
    assert prompt == system_for("Sort the parts", [*DESIGN_TOOLS, "simulate"])
    assert prompt == system_for("Sort the parts", []) == AGENT_PROMPT


def test_first_request_with_no_skills_includes_task_arguments_and_design_tools():
    peer, req = make_conversation(use("choose", choice="hold"))
    req.data = offer(tools=DESIGN_TOOLS, choices=["hold"],
                     context={"task": "Build a tower", "task_arguments": {"layers": 7}, "options": {}})
    assert peer.respond(req) == "hold"
    call = peer.client.messages.create.call_args.kwargs
    assert call["system"] == AGENT_PROMPT
    assert "design" in [t["name"] for t in call["tools"]]
    message, = call["messages"]
    assert json.loads(message["content"][0]["text"]) == {
        "task": "Build a tower", "task_arguments": {"layers": 7}, "choices": ["hold"], "skills": {}}


def test_checkpoint_includes_remaining_steps_and_initial_check_errors():
    data = offer(tools=DESIGN_TOOLS, context={"task": "Inspect", "check_error": "invalid action"})
    first = json.loads(persistent._checkpoint(data, False)[0]["text"])
    assert first["check_error"] == "invalid action" and "last_skill" not in first
    data["context"] = {"skill": "scan", "reason": "paused", "remaining": ["look", "scan"]}
    second = json.loads(persistent._checkpoint(data, False)[0]["text"])
    assert second["remaining"] == ["look", "scan"] and second["result"] == "paused"
    data["context"].update(results={"scan": {"status": "blocked"}}, results_truncated=True)
    report = json.loads(persistent._checkpoint(data, False)[0]["text"])
    assert report["results_truncated"] and report["results"]["scan"]["status"] == "blocked"


def test_truncated_design_is_regenerated_without_repeating_previous_tools():
    cut = use("design", name="partial", source="def run(robot):")
    cut.stop_reason = "max_tokens"
    peer, req = make_conversation(use("inspect", skill="look"), cut,
                                  use("design", name="scan", source=SOURCE),
                                  use("choose", choice="hold"))
    req.data = offer(tools=DESIGN_TOOLS)
    req.tool.side_effect = [{"source": SOURCE}, {"ok": True}]
    assert peer.respond(req) == "hold"
    calls = [call.kwargs for call in peer.client.messages.create.call_args_list]
    assert calls[1]["messages"] == calls[2]["messages"]
    assert calls[1]["max_tokens"] < calls[2]["max_tokens"] == 128_000
    assert "partial" not in str(calls[3]["messages"])
    assert [call.args[0] for call in req.tool.call_args_list] == ["inspect", "design"]
    req.respond.assert_called_once_with("hold", model="anthropic:claude-opus-5-5")


def test_repeated_cutoff_never_acts_and_connection_can_take_a_fresh_offer():
    cut = use("choose", choice="look")
    cut.stop_reason = "max_tokens"
    peer, req = make_conversation(cut, cut, use("choose", choice="hold"))
    assert peer.respond(req) is None
    req.discard.assert_called_once()
    req.respond.assert_not_called()
    assert not peer.history
    req.data = offer(id="second")
    assert peer.respond(req) == "hold"
    req.respond.assert_called_once_with("hold", model="anthropic:claude-opus-5-5")


def test_context_budget_counts_cache_reads_and_preserves_earlier_outcomes():
    last = use("inspect", code="3")
    last.usage = SimpleNamespace(cache_read_input_tokens=750_000,
                                 cache_creation_input_tokens=50_000, input_tokens=10)
    peer, req = make_conversation(use("inspect", code="1"), use("inspect", code="2"), last,
                                  use("inspect", code="4"), use("choose", choice="hold"))
    req.data = offer(tools=DESIGN_TOOLS, context={"task": "Look again", "skill": "scan",
                                                  "reason": "blocked", "options": {}})
    req.tool.return_value = {"output": "done"}
    assert peer.respond(req) == "hold"
    calls = peer.client.messages.create.call_args_list
    messages = calls[3].kwargs["messages"]
    assert len(messages) == 3
    summary = json.loads(messages[0]["content"][0]["text"])
    assert summary == {"omitted_exchanges": 2, "earlier_outcomes": [{"skill": "scan", "result": "blocked"}]}
    assert "Look again" in messages[0]["content"][1]["text"]
    assert messages[1]["content"][0].type == "tool_use"
    assert messages[2]["content"][0]["tool_use_id"] == messages[1]["content"][0].id
    assert calls[4].kwargs["messages"][:-2] == messages


def test_run_permission_lasts_for_one_offer_and_failed_checks_revoke_it():
    peer, req = make_conversation(
        use("check", source="valid"), use("choose", choice="look"), use("run"),
        use("check", source="valid"), use("check", source="invalid"), use("run"),
        use("choose", choice="look"))
    valid = {"ok": True, "digest": "f" * 64}
    req.tool.side_effect = [valid, valid, {"ok": False, "error": "bad target"}]
    assert peer.respond(req) == "look"
    req.data = offer(id="next")
    assert peer.respond(req) == "look"
    req.run_program.assert_not_called()
    assert sum(t[0][2][0]["is_error"] for t in peer.history) == 3
    req.data = offer(run_id="different")
    with pytest.raises(ModelError, match="between rollouts"):
        peer.respond(req)


def test_unavailable_tools_invalid_selection_and_text_never_send_a_response():
    peer, req = make_conversation(use("python", code="1"), use("choose", choice="invalid"),
                                  SimpleNamespace(stop_reason="end_turn", content=[Block(type="text", text="ok")]))
    req.data = offer(tools=[])
    assert peer.respond(req) is None
    req.tool.assert_not_called()
    req.respond.assert_not_called()
    req.run_program.assert_not_called()
    req.discard.assert_called_once()
    assert [t["name"] for t in peer.client.messages.create.call_args.kwargs["tools"]] == ["choose"]


def test_provider_error_and_late_completion_do_not_act(monkeypatch):
    peer, req = make_conversation(RuntimeError("private provider error"))
    with pytest.raises(ModelError) as error:
        peer.respond(req)
    assert "private" not in str(error.value)
    now = 10
    monkeypatch.setattr(persistent.time, "monotonic_ns", lambda: now)
    req.data = offer()

    def late(**kwargs):
        nonlocal now
        now = req.data["deadline_ns"]
        return use("choose", choice="look")

    peer.client.messages.create.side_effect = late
    with pytest.raises(TimeoutError):
        peer.respond(req)
    req.respond.assert_not_called()


def test_many_small_exchanges_keep_their_cacheable_prefix():
    peer, req = make_conversation(*[use("python", code=str(i)) for i in range(60)],
                                  use("choose", choice="look"))
    req.tool.return_value = {"output": "data"}
    assert peer.respond(req) == "look"
    messages = peer.client.messages.create.call_args.kwargs["messages"]
    assert len(messages) == 121
    assert "Look at the blocks" in messages[0]["content"][0]["text"]
    for sent, received in zip(messages[1::2], messages[2::2]):
        assert [block.type for block in sent["content"]] == ["thinking", "tool_use"]
        assert sent["content"][-1].id == received["content"][0]["tool_use_id"]


def test_native_images_and_signed_replay_after_image_budget_trim(monkeypatch):
    monkeypatch.setattr(persistent, "_HISTORY_BYTES", 6 << 20)
    peer, req = make_conversation(use("choose", choice="look"), use("inspect", code="show(rgb)"),
                                  use("inspect", skill="look"), use("choose", choice="look"))
    peer.send_images = True
    req.data = offer(tools=DESIGN_TOOLS, images={"left": "A" * (4 << 20)})
    assert peer.respond(req) == "look"
    req.data = offer(tools=DESIGN_TOOLS, id="second", images={"left": "B" * (3 << 20)})
    req.tool.side_effect = [{"image": "WORKSPACE"}, {"source": SOURCE}]
    assert peer.respond(req) == "look"
    calls = [call.kwargs for call in peer.client.messages.create.call_args_list]
    assert calls[1]["messages"][-1]["content"][-1]["source"]["data"] == req.data["images"]["left"]
    messages = calls[-1]["messages"]
    assert [b.type for b in messages[1]["content"]] == ["tool_use"]
    assert messages[2]["content"][0]["content"][1] == persistent._image("WORKSPACE")
    assert [b.type for b in messages[3]["content"]] == ["thinking", "tool_use"]


def test_declaration_aware_agent_validates_and_forwards_contract():
    declaration = {"inputs": {}, "outputs": {"image": {"type": "RGBImage"}},
                   "parameters": {}, "preconditions": ["camera available"]}
    saved = dict(ok=True, name="scan", summary="", revision=1, digest=hashlib.sha256(SOURCE.encode()).hexdigest())
    req, sent = design_offer(saved, {"ok": True, "compatible": True}, tools=[*DESIGN_TOOLS, "check_wiring"])
    req.data["declaration_schema"] = "dfc.morsl.v1"
    peer, _ = make_conversation(use("design", name="scan", source=SOURCE),
                                use("design", name="scan", source=SOURCE, declaration=declaration),
                                use("check_wiring", producer="skill:scan", output="image",
                                    consumer="robot.tools.sam3", input="image"),
                                use("choose", choice="hold"))
    assert peer.respond(req) == "hold"
    assert [f.get("name", f["type"]) for f in sent] == ["design", "check_wiring", "choice"]
    assert sent[0]["arguments"]["declaration"] == declaration
