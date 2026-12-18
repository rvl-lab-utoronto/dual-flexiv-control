"""Offline post-episode review with scripted provider replies."""

import io
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dfc_agent import reflection


EVIDENCE = {"call_ids": [7], "attempt_count": 1, "telemetry": {"matched": True}, "memories": []}
NOTE = {"key": "timing", "text": "Queue expired.", "evidence": ["report", "call:7", "attempt:1", "telemetry"]}
FINAL = ("finish_review", {"summary": "Timed out."})
READ = ("read_exchange", {"call_id": 7})


def reply(*calls, reason="tool_use"):
    blocks = [SimpleNamespace(type="tool_use", id=str(i), name=name, input=args)
              for i, (name, args) in enumerate(calls)]
    return SimpleNamespace(stop_reason=reason, content=blocks, usage=SimpleNamespace(input_tokens=12))


def provider(*responses):
    client = MagicMock()
    client.messages.create.side_effect = responses
    return client


def test_review_reads_archives_and_returns_only_assessment_and_audit():
    transcript = MagicMock()
    transcript.read.return_value = {"result": "expired"}
    transcript.image.return_value = {"type": "image", "source": {"data": "YWJj"}}
    attempts = [{"source": "x" * 8010}]
    client = provider(reply(READ, ("read_image", {"call_id": 7, "index": 0}),
                            ("read_attempt", {"attempt": 1}), ("read_attempt", {"attempt": 1, "offset": 8000})),
                      reply(FINAL))
    result = reflection.review(client, EVIDENCE, transcript, attempts)
    request = client.messages.create.call_args.kwargs
    assert {t["name"] for t in request["tools"]} == {"read_exchange", "read_image", "read_attempt", "finish_review"}
    assert "call_ids" not in json.loads(request["messages"][0]["content"])
    exchange, image, first, last = [r["content"][0] for r in request["messages"][-1]["content"]]
    assert json.loads(exchange["text"]) == {"result": "expired"}
    assert image == transcript.image.return_value
    transcript.read.assert_called_once_with(7, offset=0)
    transcript.image.assert_called_once_with(7, 0)
    pages = [json.loads(block["text"]) for block in (first, last)]
    assert [page["next_offset"] for page in pages] == [8000, None]
    assert json.loads("".join(page["text"] for page in pages)) == attempts[0]
    assert result["review"] == FINAL[1]
    reads, finish = result["requests"]
    assert len(reads["reads"]) == 4 and reads["usage"]["input_tokens"] == 12
    assert finish["tools"] == ["finish_review"] and "YWJj" not in json.dumps(result)


def test_unavailable_tools_and_invalid_reads_are_generic_errors():
    transcript = MagicMock()
    transcript.read.side_effect = KeyError("private detail")
    client = provider(reply(("run_skill", {}), ("remember", {}), ("read_attempt", {"attempt": 0}),
                            ("read_image", {"call_id": 7, "index": True}), READ), reply(FINAL))
    result = reflection.review(client, EVIDENCE, transcript, [])
    errors = client.messages.create.call_args.kwargs["messages"][-1]["content"]
    assert len(errors) == 5 and all(e["is_error"] for e in errors)
    assert "private detail" not in json.dumps(errors)
    assert not result["requests"][0].get("reads")
    assert [call[0] for call in transcript.mock_calls] == ["read"]


@pytest.mark.parametrize("response", [
    reply(), reply(FINAL, reason="max_tokens"), reply(READ, FINAL), reply(*[READ] * 6),
    reply(("finish_review", {"summary": " "})),
    reply(("finish_review", {"summary": "é" * 3001})),
    reply(("finish_review", dict(FINAL[1], action="run_skill"))),
])
def test_incomplete_or_mixed_review_fails_without_reads_or_retry(response):
    client, transcript = provider(response), MagicMock()
    with pytest.raises(ValueError):
        reflection.review(client, EVIDENCE, transcript, [])
    client.messages.create.assert_called_once()
    assert not transcript.mock_calls


@pytest.mark.parametrize("extra", [{"notes": [NOTE]}, {"skill_summary": "edit"}, {"simulation_summary": "edit"}])
def test_review_rejects_writes(extra):
    with pytest.raises(ValueError):
        reflection.validate_review({**FINAL[1], **extra}, EVIDENCE)


def test_reviewer_does_not_receive_memory_bank():
    client = provider(reply(FINAL))
    reflection.review(client, dict(EVIDENCE, memories=[NOTE]), None, [])
    request = client.messages.create.call_args.kwargs
    assert "memories" not in json.loads(request["messages"][0]["content"])
    assert "notes" not in request["tools"][-1]["input_schema"]["properties"]


def test_sixth_request_requires_finish_and_cannot_read():
    transcript = MagicMock()
    transcript.read.return_value = {}
    client = provider(*[reply(READ)] * 6)
    with pytest.raises(ValueError):
        reflection.review(client, EVIDENCE, transcript, [])
    assert client.messages.create.call_count == 6 and transcript.read.call_count == 5
    assert client.messages.create.call_args.kwargs["tool_choice"] == {"type": "tool", "name": "finish_review"}


def test_astra_reviews_stay_on_the_recorded_model_with_read_only_tools(monkeypatch, capsys):
    from test_astra import call, response

    spec = "openai:gpt-6.3-astra"
    data = {"agent_model": spec, "transcript": "unused", "evidence": EVIDENCE, "attempts": [],
            "reviewer_prompt": "Focus on the result."}
    client = MagicMock()
    create = client.responses.create
    create.side_effect = [response(call(i, READ[0], **READ[1])) for i in range(5)] + [
        response(call(5, FINAL[0], **FINAL[1]))]
    transcript = MagicMock()
    transcript.read.return_value = {"result": "expired"}
    monkeypatch.setattr(reflection, "TranscriptEvidence", lambda path: transcript)
    monkeypatch.setattr(reflection.sys, "stdin", io.StringIO(json.dumps(data)))
    backend = MagicMock(return_value=nullcontext((None, client)))
    monkeypatch.setattr(reflection, "_backend", backend)
    assert reflection.main() == 0
    backend.assert_called_once_with(spec, "OPENAI_API_KEY", bundled=True)
    client.messages.create.assert_not_called()
    assert json.loads(capsys.readouterr().out)["review"] == FINAL[1]
    request = create.call_args.kwargs
    assert request["model"] == "gpt-6.3-astra" and request["store"] is False
    assert request["instructions"].startswith("Focus on the result.")
    assert reflection.REVIEWER_PROMPT not in request["instructions"]
    assert request["tool_choice"] == {"type": "function", "name": "finish_review"}
    assert {t["name"] for t in request["tools"]} == {"read_exchange", "read_image", "read_attempt", "finish_review"}
    results = [item for item in request["input"] if item.get("type") == "function_call_output"]
    assert len(results) == 5 and json.loads(results[-1]["output"][0]["text"]) == {"result": "expired"}


def test_deadline_bounds_request_timeout_and_stops_new_requests(monkeypatch):
    monkeypatch.setattr(reflection, "time", SimpleNamespace(monotonic=iter([0, 350, 361]).__next__))
    client = provider(reply(("read_attempt", {"attempt": 1})))
    with pytest.raises(TimeoutError):
        reflection.review(client, EVIDENCE, None, [{}])
    client.messages.create.assert_called_once()
    assert client.messages.create.call_args.kwargs["timeout"] == 10


def test_main_redacts_provider_errors_and_never_retries(monkeypatch, capsys):
    client = provider(RuntimeError("private provider details"))
    data = {"transcript": "unused", "evidence": EVIDENCE, "attempts": []}
    agent = SimpleNamespace(spec="anthropic:" + reflection.MODEL, api_key_env="FAKE")
    monkeypatch.setattr(reflection, "load_registry", lambda: {"opus": agent})
    monkeypatch.setattr(reflection.sys, "stdin", io.StringIO(json.dumps(data)))
    monkeypatch.setattr(reflection, "TranscriptEvidence", MagicMock())
    monkeypatch.setattr(reflection, "_backend", lambda *args, **kwargs: nullcontext((None, client)))
    assert reflection.main() == 1
    client.messages.create.assert_called_once()
    out, err = capsys.readouterr()
    assert json.loads(out) == {"error": "RuntimeError"} and not err


def test_single_layer_api_requires_evidence_and_does_not_change_other_tasks():
    from dfc_agent import layer_review as layer

    graded = dict(FINAL[1], hands="unknown", offset_mm="unknown", completion_s="unknown",
                  correctness="unknown", correctness_evidence="Final frame occluded.",
                  generality="unknown", generality_evidence="No executed strategy.", smoothness="unknown",
                  efficiency_evidence="No verified completion.", smoothness_evidence="No motion data.")
    graded.update(recommendation_axis="correctness",
                  recommendation="The final layer was hidden. Its alignment still needs confirmation.")
    evidence = dict(EVIDENCE, report={"task": layer.TASK})
    client = provider(reply(("finish_review", graded)), reply(FINAL))
    assert reflection.review(client, evidence, None, [])["review"] == graded
    request = client.messages.create.call_args.kwargs
    assert layer.RUBRIC in request["system"]
    assert reflection.REVIEWER_PROMPT in request["system"]
    assert "Use plain language" in request["system"] and "Do not prescribe" in request["system"]
    assert "counterexample" in request["system"] and "goal for the next experiment" in request["system"]
    assert set(layer.FIELDS) <= set(request["tools"][-1]["input_schema"]["required"])
    props = request["tools"][-1]["input_schema"]["properties"]
    assert props["summary"]["maxLength"] == 6000
    assert props["generality_evidence"]["maxLength"] == 600
    assert "Leave the method open" in props["recommendation"]["description"]
    assert props["recommendation_axis"]["enum"] == [*layer.PRIORITY, "none"]
    assert "only the first grade" in request["system"]
    assert "One or two short sentences" in props["summary"]["description"]
    assert "600 UTF-8 bytes" in props["correctness_evidence"]["description"]
    assert reflection.review(client, EVIDENCE, None, [])["review"] == FINAL[1]
    request = client.messages.create.call_args.kwargs
    assert layer.RUBRIC not in request["system"]
    assert set(request["tools"][-1]["input_schema"]["required"]) == {"summary"}
