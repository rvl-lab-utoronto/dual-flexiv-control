"""Exercise the Responses API adapter through the real attachment and session loop."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dfc_agent import cli, persistent, transcript
from dfc_policy_client import session
from test_persistent import offer
from test_steering import enqueue, query


class Item(SimpleNamespace):
    def model_dump(self, **kwargs):
        return json.loads(json.dumps(self, default=vars))


def call(number, name, **arguments):
    return Item(type="function_call", id=f"fc_{number}", call_id=f"call_{number}",
                name=name, arguments=json.dumps(arguments), status="completed")


def response(*items):
    return Item(status="completed", output=list(items), usage=None, error=None, incomplete_details=None)


@pytest.fixture
def astra(monkeypatch, tmp_path):
    prompt = tmp_path / "system_prompt.txt"
    prompt.write_text("Shared dashboard prompt")
    prompt.chmod(0o600)
    sdk, ws = MagicMock(), MagicMock()
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=sdk))
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    monkeypatch.setattr(session, "unix_connect", MagicMock(return_value=ws))
    socket = tmp_path / "agent.sock"
    launch = "a" * 32
    ws.recv.side_effect = [json.dumps(offer(run_id=launch)), '{"type":"end","reason":"done"}']
    argv = ["attach", "--agent", "astra63", "--socket", str(socket), "--launch-id", launch]
    return SimpleNamespace(argv=argv, launch=launch, ws=ws,
                           create=sdk.return_value.with_options.return_value.responses.create)


def test_astra_can_ask_for_advice_before_planning(astra, tmp_path):
    reviewer = tmp_path / "review"
    reviewer.write_text('#!/bin/sh\necho \'{"advice":"Check the corner case."}\'\n')
    reviewer.chmod(0o700)
    astra.ws.recv.side_effect = [
        json.dumps(offer(run_id=astra.launch, tools=["design", "inspect"])),
        '{"type":"end","reason":"done"}']
    astra.create.side_effect = [
        response(call(1, "request_review", question="What is missing?", decision_note="Check assumptions.")),
        response(call(2, "choose", choice="hold"))]
    assert cli.main([*astra.argv, "--design-reviewer", str(reviewer)]) == 0
    astra.ws.send.assert_called_once()
    assert json.loads(astra.ws.send.call_args.args[0])["choice"] == "hold"
    result = astra.create.call_args.kwargs["input"][-1]
    assert result["call_id"] == "call_1"
    assert json.loads(result["output"][0]["text"]) == {"advice": "Check the corner case."}


@pytest.mark.parametrize("images", [False, True])
def test_astra_shares_tools_and_replays_check_before_choice(astra, tmp_path, images):
    tools = [*session.DECISION_TOOLS, "compose"]
    first = offer(run_id=astra.launch, tools=tools)
    first["context"]["simulation_coders"] = ["codex"]
    first["context"]["memories"] = [
        {"key": "system.last_review", "text": "Complete previous assessment", "updated_at": 123},
        {"key": "lighting", "text": "Unrequested memory body", "updated_at": 456}]
    inbox = [first]
    sent = []

    def send(raw):
        frame = json.loads(raw)
        sent.append(frame)
        if frame["type"] == "tool":
            inbox.append({"type": "tool_result", "run_id": astra.launch, "id": frame["id"],
                          "call_id": frame["call_id"], "result": {"ok": True, "image": "PREVIEW"}})
        elif frame["id"] == "first":
            inbox.append(offer(run_id=astra.launch, id="second", tools=tools,
                               context={**first["context"], "skill": "look", "reason": "done"}))
        else:
            inbox.append({"type": "end", "reason": "finished"})

    astra.ws.send.side_effect = send
    astra.ws.recv.side_effect = lambda timeout: json.dumps(inbox.pop(0))
    reasoning = Item(type="reasoning", id="rs_1", encrypted_content="opaque-state",
                     content=[Item(type="reasoning_text", text="private-content")],
                     summary=[Item(type="summary_text", text="Check the scene."),
                              Item(type="summary_text", text="Verify the result.")])
    commentary = Item(type="message", id="msg_1", role="assistant", phase="commentary", status="completed",
                      content=[Item(type="output_text", text="Checking look.", annotations=[])])
    astra.create.side_effect = [
        response(reasoning, commentary, call(1, "check", choice="look", rows=5,
                                             decision_note="Check that the skill starts at this pose.")),
        response(call(2, "choose", choice="look", decision_note="The check passed. Inspect the table.")),
        response(call(3, "choose", choice="hold")),
    ]
    (tmp_path / "system_prompt.txt").write_text("Local design prompt")
    argv = astra.argv + ["--sysid-outbox", str(tmp_path / "outbox")]
    assert cli.main(argv + (["--send-images"] if images else [])) == 0
    headers = session.unix_connect.call_args.kwargs["additional_headers"]
    assert headers["X-DFC-Agent-Model"] == "openai%3Agpt-6.3-astra"
    assert headers["X-DFC-Agent-Memories"] == "1"
    assert headers["X-DFC-Memory-Index"] == "1"
    assert headers.get("X-DFC-Agent-Replay") == ("1" if images else None)
    assert sent[0]["name"] == "check" and sent[0]["arguments"] == {"choice": "look", "rows": 5}
    assert sent[1:] == [{"type": "choice", "id": key, "choice": choice, "model": "openai:gpt-6.3-astra"}
                        for key, choice in (("first", "look"), ("second", "hold"))]

    requests = [request.kwargs for request in astra.create.call_args_list]
    expected = {t["name"] for t in persistent._tools(first, images, sysid=True)}
    assert "queue_sysid" in expected and ("replay" in expected) == images
    for request in requests:
        assert "Unrequested memory body" not in str(request)
        assert str(request["input"]).count("Complete previous assessment") == 1
        assert json.loads(request["input"][0]["content"][0]["text"])["memory_index"] == ["lighting"]
        assert request["model"] == "gpt-6.3-astra" and request["instructions"] == "Local design prompt"
        assert request["store"] is False and request["parallel_tool_calls"] is False
        assert request["reasoning"] == {"summary": "detailed"}
        assert request["include"] == ["reasoning.encrypted_content"]
        assert {tool["name"] for tool in request["tools"]} == expected
        opening = json.loads(request["input"][0]["content"][0]["text"])
        assert "plan" not in expected and not {"planning", "planning_priority"} & opening.keys()
        assert all("decision_note" in tool["parameters"]["required"] for tool in request["tools"])
        assert all(tool["type"] == "function" and tool["strict"] is False
                   and "parameters" in tool for tool in request["tools"])
    history = requests[-1]["input"]
    assert "The check passed. Inspect the table." in str(history)
    results = [item for item in history if item.get("type") == "function_call_output"]
    assert [item["call_id"] for item in results] == ["call_1", "call_2"]
    assert json.loads(results[0]["output"][0]["text"])["ok"] is True
    assert json.loads(results[1]["output"][0]["text"]) == {"submitted": "look"}
    assert next(item for item in history if item.get("role") == "assistant")["phase"] == "commentary"
    assert "opaque-state" in str(history) and "last_skill" in str(history)
    for image in ("CAMERA", "PREVIEW"):
        assert (f"data:image/jpeg;base64,{image}" in str(history)) == images
    path = tmp_path / "transcripts" / f"{astra.launch}.sqlite3"
    saved = path.read_bytes()
    assert b"Unrequested memory body" not in saved
    assert b"The check passed. Inspect the table." in saved
    assert b"opaque-state" not in saved and b"offline-test-key" not in saved
    assert b"private-content" not in saved
    log = SimpleNamespace(path=path)
    assert query(log, "SELECT label FROM calls WHERE id=2") == [("look",)]
    expected_summary = {"type": "thinking", "thinking": "Check the scene.\n\nVerify the result."}
    first = json.loads(query(log, "SELECT response FROM calls WHERE id=1")[0][0])
    assert first["content"][0] == expected_summary
    history = [json.loads(body) for body, in query(log, "SELECT body FROM messages")]
    assert next(m for m in history if m["role"] == "assistant")["content"][0] == expected_summary


def test_astra_receives_operator_correction_before_submitting(monkeypatch, tmp_path, astra):
    log = transcript.Transcript(tmp_path / "agent.sock")
    monkeypatch.setattr(transcript, "Transcript", lambda path: log)

    def answer(**kwargs):
        if astra.create.call_count == 1:
            enqueue(log, "Please wait")
            return response(call(1, "choose", choice="look"))
        return response(call(2, "choose", choice="hold"))

    astra.create.side_effect = answer
    assert cli.main(astra.argv) == 0
    astra.ws.send.assert_called_once()
    assert json.loads(astra.ws.send.call_args.args[0])["choice"] == "hold"
    result, correction = astra.create.call_args.kwargs["input"][-2:]
    assert result["call_id"] == "call_1" and "Skipped" in str(result)
    assert correction["role"] == "user" and "Please wait" in str(correction)
    assert query(log, "SELECT call_id FROM steering") == [(2,)]


def test_astra_retries_truncated_response_without_replaying_the_action(astra):
    partial = response(call(1, "choose", choice="look"))
    partial.status = "incomplete"
    partial.incomplete_details = Item(reason="max_output_tokens")
    astra.create.side_effect = [partial, response(call(2, "choose", choice="hold"))]
    assert cli.main(astra.argv) == 0
    first, retry = [request.kwargs for request in astra.create.call_args_list]
    assert first["input"] == retry["input"]
    assert retry["max_output_tokens"] > first["max_output_tokens"]
    astra.ws.send.assert_called_once()
    assert json.loads(astra.ws.send.call_args.args[0])["choice"] == "hold"


@pytest.mark.parametrize("failure,reason", [
    ("incomplete", "Incomplete response item"),
    ("multiple", "Multiple tool calls in one decision"),
    ("duplicate_argument", "Duplicate tool argument"),
    ("bad_json", "Invalid tool argument JSON"),
    ("empty", "No message or tool call in the response"),
])
def test_astra_never_submits_partial_or_ambiguous_actions(astra, tmp_path, failure, reason):
    action = call(1, "choose", choice="look")
    reply = response(action)
    if failure == "incomplete":
        action.status = "incomplete"
    elif failure == "multiple":
        reply.output.append(call(2, "choose", choice="hold"))
    elif failure == "bad_json":
        action.arguments = '{"secret":"sensitive-value"'
    elif failure == "empty":
        reply.output = []
    else:
        action.arguments = '{"choice":"hold","choice":"look"}'
    astra.create.return_value = reply
    assert cli.main(astra.argv) == 0
    assert astra.create.call_count == 2
    astra.ws.send.assert_not_called()
    path = tmp_path / "transcripts" / f"{astra.launch}.sqlite3"
    failures = query(SimpleNamespace(path=path), "SELECT failure, response FROM calls ORDER BY id")
    assert failures == [(reason, None), (reason, None)]
    assert b"sensitive-value" not in path.read_bytes()


def test_malformed_reply_following_tool_result_retries_only_the_model(astra):
    inbox = [offer(run_id=astra.launch, tools=["design", "inspect"])]
    sent = []

    def send(raw):
        frame = json.loads(raw)
        sent.append(frame)
        if frame["type"] == "tool":
            inbox.append({"type": "tool_result", "run_id": astra.launch, "id": frame["id"],
                          "call_id": frame["call_id"], "result": {"ok": True, "output": "measured"}})
        else:
            inbox.append({"type": "end", "reason": "finished"})

    astra.ws.send.side_effect = send
    astra.ws.recv.side_effect = lambda timeout: json.dumps(inbox.pop(0))
    astra.create.side_effect = [
        response(call(1, "inspect", code="42")),
        response(call(2, "choose", choice="look"), call(3, "choose", choice="hold")),
        response(call(4, "choose", choice="hold")),
    ]
    assert cli.main(astra.argv) == 0
    assert [frame["type"] for frame in sent] == ["tool", "choice"]
    assert sent[0]["name"] == "inspect" and sent[1]["choice"] == "hold"
    retry = astra.create.call_args.kwargs["input"]
    assert "measured" in str(retry) and "decision_error" in str(retry)
    assert "call_2" not in str(retry) and "call_3" not in str(retry)


def test_two_rejected_replies_wait_for_operator_on_the_same_offer(astra, tmp_path, monkeypatch):
    log = transcript.Transcript(tmp_path / "agent.sock")
    monkeypatch.setattr(transcript, "Transcript", lambda path: log)
    rejected = response(call(1, "choose", choice="look"), call(2, "choose", choice="hold"))
    astra.create.side_effect = [rejected, rejected, response(call(3, "choose", choice="hold"))]
    inbox = iter(astra.ws.recv.side_effect)

    def receive(timeout):
        if astra.create.call_count == 2:
            astra.ws.send.assert_not_called()
            enqueue(log, "Stay still")
            raise TimeoutError
        return next(inbox)

    astra.ws.recv.side_effect = receive
    assert cli.main(astra.argv) == 0
    astra.ws.send.assert_called_once()
    assert json.loads(astra.ws.send.call_args.args[0])["choice"] == "hold"
    wake = astra.create.call_args.kwargs["input"][-1]["content"]
    assert "task" in wake[0]["text"] and "observation_age" in wake[-2]["text"]
    assert "Stay still" in wake[-1]["text"] and "operator_steering" in wake[-1]["text"]
    assert query(log, "SELECT call_id FROM steering") == [(3,)]


def test_declined_decision_waits_without_automatic_retry(astra, tmp_path):
    refusal = Item(type="message", content=[Item(type="refusal", refusal="sensitive-value")])
    astra.create.return_value = response(refusal)
    assert cli.main(astra.argv) == 0
    astra.create.assert_called_once()
    astra.ws.send.assert_not_called()
    path = tmp_path / "transcripts" / f"{astra.launch}.sqlite3"
    assert query(SimpleNamespace(path=path), "SELECT failure FROM calls") == [("Provider declined the decision",)]
    assert b"sensitive-value" not in path.read_bytes()
