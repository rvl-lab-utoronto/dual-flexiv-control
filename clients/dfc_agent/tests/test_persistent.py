"""Continuous Claude tool use, without a provider connection or robot."""

import hashlib
import json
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
def test_opus_attach_reuses_context_and_runs_only_the_checked_source(monkeypatch, images):
    sdk = MagicMock()
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=sdk))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    ws = MagicMock()
    monkeypatch.setattr(session, "unix_connect", MagicMock(return_value=ws))
    create = sdk.return_value.messages.create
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
    assert [json.loads(item.args[0])["type"] for item in ws.send.call_args_list] == [
        "tool", "tool", "run", "choice"]
    requests = [c.kwargs for c in create.call_args_list]
    assert [len(r["messages"]) for r in requests] == [1, 3, 5, 7]
    assert all("physical robot" in r["system"] and 0 < r["timeout"] <= 60 for r in requests)
    assert all("save and combine skills" not in r["system"] for r in requests)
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


def make_conversation(*replies):
    client = MagicMock()
    client.messages.create.side_effect = replies
    peer = persistent.Conversation(client, "claude-opus-5-5", False)
    request = MagicMock(data=offer())
    return peer, request


DESIGN_TOOLS = ["python", "check", "run", "design", "inspect", "compose"]
SOURCE = "def run(robot):\n    yield from robot.handoff('inspect')"


def design_offer(*results):
    """Use the real session SDK with an in-memory rollout peer."""
    inbox = [offer(tools=DESIGN_TOOLS)]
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
        assert call["system"] == persistent.SYSTEM_PROMPT and 0 < call["timeout"] <= 60
        assert call["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert "streams.image('cam/static/depth')" in call["tools"][1]["description"]
        assert "tools.sam3" in call["tools"][1]["description"]
        assert "tools.foundationstereo_fast" in call["tools"][1]["description"]
        assert "Do not hold for extended periods of time." in call["system"]
        assert ("Sensor data, as well as rig calibration given to you, is authoritative "
                "and you should assume it is correct.") in call["system"]
        assert "custom motions, or any behaviours" in call["system"]
        assert call["system"].endswith("is completable with the tools you have been given.")
        assert "Look at the blocks" not in call["system"]
        assert [tool["name"] for tool in call["tools"]] == ["design", "inspect", "check", "choose"]
        schema = {tool["name"]: tool["input_schema"]["properties"] for tool in call["tools"]}
        assert call["tools"] == calls[0]["tools"]
        assert json.loads(call["messages"][0]["content"][0]["text"])["choices"] == ["hold", "look"]
        assert "source" not in schema["check"]
    assert calls[1]["messages"][1]["content"][0].type == "thinking"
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


def test_docs_and_standalone_exit():
    peer, req = make_conversation(
        use("docs", topic="robot.tools"), use("check", choice="exit"),
        use("design", name="exit", source=SOURCE), use("choose", choice=["look", "exit"]),
        use("choose", choice="exit"))
    req.data = offer(tools=[*DESIGN_TOOLS, "docs"], choices=["hold", "look", "exit"])
    req.tool.return_value = {"ok": True, "members": ["robot.tools.sam3"]}
    assert peer.respond(req) == "exit"
    req.respond.assert_called_once_with("exit", model="anthropic:claude-opus-5-5")
    req.tool.assert_called_once_with("docs", topic="robot.tools")
    tools = {t["name"]: t for t in peer.client.messages.create.call_args.kwargs["tools"]}
    assert "exit" in tools["choose"]["description"] and "docs" in tools
    assert "exit" not in str(tools["design"]["input_schema"])
    assert "exit" not in str(tools["check"]["input_schema"])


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


def test_checkpoint_includes_remaining_steps_and_initial_check_errors():
    data = offer(tools=DESIGN_TOOLS, context={"task": "Inspect", "check_error": "invalid action"})
    first = json.loads(persistent._checkpoint(data, False)[0]["text"])
    assert first["check_error"] == "invalid action" and "last_skill" not in first
    data["context"] = {"skill": "scan", "reason": "paused", "remaining": ["look", "scan"]}
    second = json.loads(persistent._checkpoint(data, False)[0]["text"])
    assert second["remaining"] == ["look", "scan"] and second["result"] == "paused"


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
    assert len(peer.client.messages.create.call_args.kwargs["tools"]) == 1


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


def test_history_trims_complete_exchanges():
    peer, req = make_conversation(*[use("python", code=str(i)) for i in range(60)],
                                  use("choose", choice="look"))
    req.tool.return_value = {"output": "data"}
    assert peer.respond(req) == "look"
    messages = peer.client.messages.create.call_args.kwargs["messages"]
    assert len(messages) == 97
    assert "Look at the blocks" in messages[0]["content"][0]["text"]
    for sent, received in zip(messages[1::2], messages[2::2]):
        assert [block.type for block in sent["content"]] == ["tool_use"]
        assert sent["content"][-1].id == received["content"][0]["tool_use_id"]


def test_native_images_and_signed_replay_after_image_budget_trim():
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
