"""Offline transcript projection. The live recorder provides the storage fixture."""

import base64
from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace

import pytest

from dfc_agent.reflection_transcript import TranscriptEvidence, clean_evidence
from dfc_agent.transcript import Transcript


def text(value):
    return {"type": "text", "text": value if isinstance(value, str) else json.dumps(value)}


def picture(value):
    image = base64.b64encode(b"\xff\xd8" + value + b"\xff\xd9").decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image}}


def record(log, messages, content, result=None, stop="tool_use"):
    request = {"system": "hidden-system", "headers": {"authorization": "hidden-header"},
               "messages": messages, "api_key": "hidden-request-key"}
    log.request(SimpleNamespace(method="POST", url=SimpleNamespace(path="/v1/messages"),
                                content=json.dumps(request).encode()))
    if content is not None:
        response = {"content": content, "stop_reason": stop, "model": "hidden-model"}
        log.response(SimpleNamespace(is_success=True, read=lambda: json.dumps(response).encode()))
    if result:
        log.result(result)


def exchange(t, key, limit=8000):
    chunk = t.read(key, limit=limit)
    page = chunk["text"]
    while chunk["next_offset"] is not None:
        chunk = t.read(key, offset=chunk["next_offset"], limit=limit)
        assert 0 < len(chunk["text"]) <= limit
        page += chunk["text"]
    return json.loads(page)


@pytest.fixture
def transcript(tmp_path):
    log = Transcript(tmp_path / "agent.sock")
    log.begin("a" * 32, "hidden-decision")
    context = {"role": "user", "content": [text({"task": "place", "headers": {"x": "hidden"}}),
                                            picture(b"first")]}
    assistant = [
        {"type": "thinking", "thinking": "hidden-reasoning", "signature": "hidden-signature"},
        {"type": "redacted_thinking", "data": "hidden-ciphertext"},
        text("visible report"),
        {"type": "tool_use", "name": "inspect", "id": "t1",
         "input": {"code": "measure pin width", "api_key": "hidden-tool-key"}},
    ]
    answer = {"type": "tool_result", "tool_use_id": "t1", "is_error": False,
              "content": [text({"output": "offset 3 mm", "authorization": "hidden-result-key"}),
                          picture(b"second")]}
    record(log, [context], assistant, answer)
    history = [context, {"role": "assistant", "content": assistant}, {"role": "user", "content": [answer]}]
    choose = {"type": "tool_use", "name": "choose", "input": {"choice": "grasp"}}
    record(log, history, [choose], {"type": "tool_result", "tool_use_id": "t2", "is_error": False,
                                    "content": [text({"submitted": "grasp"})]})
    log.begin("a" * 32, "hidden-second-decision")
    post_trim = [{"role": "user", "content": [text({"last_skill": "grasp", "result": "slipped"}),
                                               picture(b"first")]}]
    record(log, post_trim, [text("slipped"), {"type": "tool_use", "name": "check",
                                             "input": {"choice": "retry"}}],
           {"type": "tool_result", "tool_use_id": "t3", "is_error": True,
            "content": [text({"error": "unreachable", "reasoning": "hidden"}), picture(b"third")]})
    old_path = log.path
    log.begin("b" * 32, "other")
    record(log, [{"role": "user", "content": [text("unrelated launch")]}], [text("hidden")], stop="end_turn")
    return old_path


def test_visible_delta_order_disjoint_launches_and_camera_handles(transcript):
    before = transcript.read_bytes()
    t = TranscriptEvidence(transcript)
    handles = t.call_ids
    assert handles == [1, 2, 3]
    handles.clear()
    assert t.call_ids == [1, 2, 3]
    overview = t.overview()
    assert overview["calls"] == 3 and overview["history_trims"] == 1
    assert overview["images"] == 4 and overview["unique_images"] == 3
    assert overview["errors"] == 1 and overview["partial_calls"] == overview["omitted_calls"] == 0
    assert [r["decision"] for r in overview["timeline"]] == [1, 1, 2]
    assert [r["tool"] for r in overview["timeline"]] == ["inspect", "choose", "check"]
    assert t.interventions == {
        "first_launch": {"call_id": 2, "skill": "grasp"}, "skill_edits_before_first_launch": 0,
        "interventions": 0, "relaunches": 0, "resumes": 0, "skill_edits_after_first_launch": 0,
        "agent_calls_after_first_launch": {"check": 1}}
    assert "unreachable" in overview["timeline"][2]["detail"]
    pages = [exchange(t, key, 13) for key in (1, 2, 3)]
    rendered = json.dumps([pages, overview])
    assert all(forbidden not in rendered for forbidden in (
        "hidden", "thinking", "unrelated", "headers", transcript.name, "base64"))
    first, second, third = pages
    assert first["text"] == ["visible report"] and first["user"][0] == {"task": "place"}
    assert first["tools"] == [{"name": "inspect", "input": {"code": "measure pin width"}}]
    assert first["result"][0] == {"output": "offset 3 mm"}
    assert second["user"] == [] and second["images"] == 0
    assert third["user"][0]["last_skill"] == "grasp" and third["outcome"] == "error"
    assert t.image(1, 0) == t.image(3, 0) == picture(b"first")
    assert t.image(1, 1) == picture(b"second") and t.image(3, 1) == picture(b"third")
    assert transcript.read_bytes() == before


def test_bounded_pages_and_timeline_include_duplicates_and_gaps(tmp_path):
    log = Transcript(tmp_path / "agent.sock")
    log.begin("1" * 32, "d")
    item = {"role": "user", "content": [text({"task": "測量" * 5000})]}
    for i in range(100):
        record(log, [item], [text(f"report {i}")], stop="end_turn")
    with closing(sqlite3.connect(log.path)) as db, db:
        db.execute("DELETE FROM calls WHERE id=10")
        db.execute("UPDATE calls SET response=NULL, failure='hidden API credential' WHERE id=12")
        db.execute("UPDATE calls SET request='broken' WHERE id=13")
    t = TranscriptEvidence(log.path)
    assert exchange(t, 1)["user"][0]["task"] == "測量" * 5000
    assert exchange(t, 2)["user"][0]["same_as_call"] == 1
    assert exchange(t, 12)["outcome"] == "provider_failure"
    assert exchange(t, 13)["issues"] == ["missing_checkpoint"]
    summary = t.overview(1000)
    assert summary["missing_call_ids"] == 1 and summary["partial_calls"] == 1
    assert summary["omitted_calls"] + len(summary["timeline"]) == 99
    assert summary["timeline"][0]["call_id"] == 1 and summary["timeline"][-1]["call_id"] == 100
    assert "hidden" not in json.dumps(t.overview())
    for budget in (2, 100, 1000, 10000, 60000):
        assert len(json.dumps(t.overview(budget)).encode()) <= budget


def test_incomplete_and_missing_results_and_invalid_images(tmp_path):
    log = Transcript(tmp_path / "agent.sock")
    log.begin("c" * 32, "first")
    user = {"role": "user", "content": [text("Authorization: Bearer hidden"), picture(b"good"),
                                        {"type": "image", "source": {"url": "hidden"}}]}
    record(log, [user], None)
    record(log, [user], [text("cut short")], stop="max_tokens")
    record(log, [user], [{"type": "tool_use", "name": "inspect", "input": {}}])
    t = TranscriptEvidence(log.path)
    assert [row["outcome"] for row in t.overview()["timeline"]] == [
        "retry", "incomplete", "missing_result"]
    assert "hidden" not in t.read(1)["text"]
    assert exchange(t, 1)["issues"] == ["invalid_image"]
    assert t.read(1)["images"] == 1


def test_no_path_or_unbound_handles(transcript):
    t = TranscriptEvidence(transcript)
    for args in [(0,), (True,), ("file",), (1, -1), (1, 10**12), (1, 0, 8001), (1, 0, 0)]:
        with pytest.raises(ValueError):
            t.read(*args)
    for args in [(0, 0), (True, 0), (1, False), (1, -1), (1, 2), (2, 0), (1, "../file")]:
        with pytest.raises(ValueError):
            t.image(*args)
    link = transcript.with_name("d" * 32 + ".sqlite3")
    link.symlink_to(transcript)
    invalid = transcript.with_name("not-a-launch.sqlite3")
    invalid.write_bytes(transcript.read_bytes())
    for path in (link, invalid, transcript.with_name("missing")):
        with pytest.raises(ValueError):
            TranscriptEvidence(path)


def test_shared_attempt_redaction():
    value = {"name": "trial", "headers": {"key": "hidden"}, "creds": [{"API_KEY": "hidden"}],
             "source": 'token = {"Authorization": "Bearer hidden"}', "password": "hidden",
             "result": {"type": "thinking", "data": "hidden"}, "private_key": "sk-ant-hidden-secret"}
    result = clean_evidence(value)
    assert result["name"] == "trial" and "hidden" not in json.dumps(result)
