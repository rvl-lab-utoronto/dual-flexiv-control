"""Offline post-episode review with scripted provider replies."""

import io
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dfc_agent import reflection


PROMPT = "Review this run."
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
    result = reflection.review(client, EVIDENCE, transcript, attempts, reviewer_prompt=PROMPT)
    request = client.messages.create.call_args.kwargs
    assert {t["name"] for t in request["tools"]} == {"read_exchange", "read_image", "read_attempt", "finish_review"}
    assert "call_ids" not in json.loads(request["messages"][0]["content"][1]["text"])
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


def test_api_reference_stays_local_until_an_exact_topic_is_requested():
    topic = "robot.planning.bimanual_path"
    reference = {"docs": {"": {"topics": ["robot.planning"]}},
                 "source": {topic: {"source": "selected implementation"},
                            "robot.hold": {"source": "other implementation"}}}
    client = provider(reply(("docs", {}), ("source", {"topic": topic}),
                            ("source", {"topic": "/tmp/secret"}), ("docs", {"filename": "file"})),
                      reply(FINAL))
    result = reflection.review(client, {**EVIDENCE, "acting_tools": {"inspect": "Use " + topic}},
                               None, [], reviewer_prompt=PROMPT, api_reference=reference)
    request = client.messages.create.call_args.kwargs
    assert {t["name"] for t in request["tools"]}.intersection({"docs", "source", "inspect"}) == {"docs", "source"}
    assert topic in request["messages"][0]["content"][1]["text"]
    assert "implementation" not in request["messages"][0]["content"][1]["text"]
    docs, source, path, extra = request["messages"][-1]["content"]
    assert json.loads(docs["content"][0]["text"]) == reference["docs"][""]
    assert json.loads(source["content"][0]["text"]) == reference["source"][topic]
    assert path["is_error"] and extra["is_error"]
    assert "other implementation" not in str(request)
    assert "implementation" not in str(result)
    assert [t["name"] for t in reflection.api_tools({"docs": reference["docs"]})] == ["docs"]


def test_unavailable_tools_and_invalid_reads_are_generic_errors():
    transcript = MagicMock()
    transcript.read.side_effect = KeyError("private detail")
    client = provider(reply(("run_skill", {}), ("remember", {}), ("read_attempt", {"attempt": 0}),
                            ("read_image", {"call_id": 7, "index": True}), READ), reply(FINAL))
    result = reflection.review(client, EVIDENCE, transcript, [], reviewer_prompt=PROMPT)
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
        reflection.review(client, EVIDENCE, transcript, [], reviewer_prompt=PROMPT)
    client.messages.create.assert_called_once()
    assert not transcript.mock_calls


@pytest.mark.parametrize("extra", [{"notes": [NOTE]}, {"skill_summary": "edit"}, {"simulation_summary": "edit"}])
def test_review_rejects_writes(extra):
    with pytest.raises(ValueError):
        reflection.validate_review({**FINAL[1], **extra})


def test_reviewer_does_not_receive_memory_bank():
    client = provider(reply(FINAL))
    reflection.review(client, dict(EVIDENCE, memories=[NOTE]), None, [], reviewer_prompt=PROMPT)
    request = client.messages.create.call_args.kwargs
    assert "memories" not in json.loads(request["messages"][0]["content"][1]["text"])
    assert "notes" not in request["tools"][-1]["input_schema"]["properties"]


def test_sixth_request_requires_finish_and_cannot_read():
    transcript = MagicMock()
    transcript.read.return_value = {}
    client = provider(*[reply(READ)] * 6)
    with pytest.raises(ValueError):
        reflection.review(client, EVIDENCE, transcript, [], reviewer_prompt=PROMPT)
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
    assert request["instructions"] == data["reviewer_prompt"]
    assert request["input"][0]["content"][0]["text"] == reflection.REVIEW_PROTOCOL
    assert request["tool_choice"] == {"type": "function", "name": "finish_review"}
    assert {t["name"] for t in request["tools"]} == {"read_exchange", "read_image", "read_attempt", "finish_review"}
    results = [item for item in request["input"] if item.get("type") == "function_call_output"]
    assert len(results) == 5 and json.loads(results[-1]["output"][0]["text"]) == {"result": "expired"}


def test_deadline_bounds_request_timeout_and_stops_new_requests(monkeypatch):
    monkeypatch.setattr(reflection, "time", SimpleNamespace(monotonic=iter([0, 350, 361]).__next__))
    client = provider(reply(("read_attempt", {"attempt": 1})))
    with pytest.raises(TimeoutError):
        reflection.review(client, EVIDENCE, None, [{}], reviewer_prompt=PROMPT)
    client.messages.create.assert_called_once()
    assert client.messages.create.call_args.kwargs["timeout"] == 10


def test_main_redacts_provider_errors_and_never_retries(monkeypatch, capsys):
    client = provider(RuntimeError("private provider details"))
    data = {"transcript": "unused", "evidence": EVIDENCE, "attempts": [], "reviewer_prompt": PROMPT}
    agent = SimpleNamespace(spec="anthropic:" + reflection.MODEL, api_key_env="FAKE")
    monkeypatch.setattr(reflection, "load_registry", lambda: {"opus": agent})
    monkeypatch.setattr(reflection.sys, "stdin", io.StringIO(json.dumps(data)))
    monkeypatch.setattr(reflection, "TranscriptEvidence", MagicMock())
    monkeypatch.setattr(reflection, "_backend", lambda *args, **kwargs: nullcontext((None, client)))
    assert reflection.main() == 1
    client.messages.create.assert_called_once()
    out, err = capsys.readouterr()
    assert json.loads(out) == {"error": "RuntimeError"} and not err


@pytest.mark.parametrize("task", ["jenga_layer_bimanual", "jenga_tower_bimanual", "other"])
def test_api_uses_only_the_supplied_grading_prompt(task):
    grades = {"robustness": {"score": 8.5, "out_of": 10, "evidence": "One intervention."},
              "efficiency": {"score": 5, "out_of": 5, "evidence": "No wasted movements."}}
    evidence = dict(EVIDENCE, report={"task": task, "seconds": 2000})
    client = provider(reply(("finish_review", dict(FINAL[1], grades=json.dumps(grades)))))
    prompt = "Grade robustness out of ten and efficiency out of five."
    result = reflection.review(client, evidence, None, [], reviewer_prompt=prompt)
    assert result["review"] == dict(FINAL[1], grades=grades)
    request = client.messages.create.call_args.kwargs
    assert "priority" not in request["tools"][-1]["input_schema"]["properties"]
    assert request["system"] == prompt
    assert request["messages"][0]["content"][0]["text"] == reflection.REVIEW_PROTOCOL
    assert "generality" not in str(request["tools"]).lower()
    assert request["tools"][-1]["input_schema"]["required"] == ["summary"]


@pytest.mark.parametrize("bad", [
    {"grades": "not json"}, {"grades": "[]"},
    {"grades": '{"x":{}, "x":{}}'}, {"grades": {"x": {"score": True, "out_of": 5, "evidence": "ok"}}},
    {"grades": {"x": {"score": 10, "out_of": 4, "evidence": "out of range"}}},
    {"grades": {"x": {"score": float("nan"), "out_of": 5, "evidence": "bad score"}}},
    {"grades": {"x": {"score": 4, "out_of": 5, "evidence": "a" * 12000}}},
])
def test_bad_grade_format_rejected(bad):
    with pytest.raises(reflection.ReviewInputError):
        reflection.submission({**FINAL[1], **bad})
