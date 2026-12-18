"""Normalized Astra transcripts on the local decision and steering database."""

from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace

from dfc_agent.transcript import Transcript


def test_visible_astra_turns_and_steering_share_one_transcript(tmp_path):
    log = Transcript(tmp_path / "agent.sock")
    log.begin("a" * 32, "offer")
    setup = dict(model="gpt-6.3-astra", system="Instructions", max_tokens=100,
                 tools=[{"name": "inspect"}, {"name": "choose"}])
    prompt = {"role": "user", "content": [{"type": "text", "text": "Look"}]}
    log.record_request(messages=[prompt], **setup)
    with closing(sqlite3.connect(log.path)) as db, db:
        db.execute("INSERT INTO steering(session, created, message) VALUES (?, 0, 'Wait')", (log.session,))
    assert log.pending_steering() == [{"id": 1, "message": "Wait"}]
    shown = [{"type": "text", "text": "Checking."},
             {"type": "tool_use", "id": "i", "name": "inspect", "input": {"code": "1"}}]
    content = [SimpleNamespace(type="reasoning", item={"encrypted_content": "hidden-ciphertext",
                     "summary": [{"type": "summary_text", "text": "   "},
                                 {"type": "reasoning_text", "text": "hidden-content"}]}),
               *(SimpleNamespace(**block, raw="hidden-metadata") for block in shown)]
    usage = SimpleNamespace(input_tokens=95, output_tokens=20, private="hidden-usage",
                            output_tokens_details=SimpleNamespace(reasoning_tokens=12, extra="hidden-detail"),
                            input_tokens_details=SimpleNamespace(cached_tokens=80, cache_write_tokens=10,
                                cache_write_tokens_details={"ttl_30m_tokens": 7, "ttl_12h_tokens": 3,
                                                            "unknown": "hidden-cache"}))
    log.record_response(SimpleNamespace(content=content, stop_reason="tool_use", usage=usage,
                                        headers={"Authorization": "hidden-credential"}))
    result = {"type": "tool_result", "tool_use_id": "i", "content": [{"type": "text", "text": "1"}]}
    log.result(result)
    steering = {"type": "text", "text": json.dumps({"operator_steering": log.pending_steering()})}
    history = [prompt, {"role": "assistant", "content": content, "internal": "hidden-turn"},
               {"role": "user", "content": [result, steering]}]
    log.record_request(messages=history, **setup)
    assert not log.pending_steering()
    assert history[1]["content"] is content  # the provider still needs the original history
    log.record_response(SimpleNamespace(content=[SimpleNamespace(
        type="tool_use", id="c", name="choose", input={"choice": "hold"})], stop_reason="tool_use"))
    with closing(sqlite3.connect(log.path)) as db:
        first, second = db.execute("SELECT request, response, label, result FROM calls ORDER BY id")
        assert db.execute("SELECT call_id FROM steering").fetchone() == (2,)
        messages = dict(db.execute("SELECT digest, body FROM messages"))
    assert len(messages) == 3
    request = json.loads(second[0])
    assert [json.loads(messages[key]) for key in request.pop("messages")] == [
        prompt, {"role": "assistant", "content": shown}, history[-1]]
    assert request == setup
    response = json.loads(first[1])
    assert response["content"] == shown
    assert response["usage"] == {"input_tokens": 95, "output_tokens": 20,
                                 "output_tokens_details": {"reasoning_tokens": 12},
                                 "input_tokens_details": {
                                     "cached_tokens": 80, "cache_write_tokens": 10,
                                     "cache_write_tokens_details": {"ttl_30m_tokens": 7, "ttl_12h_tokens": 3}}}
    assert first[2] == "inspect" and json.loads(first[3]) == result and second[2] == "hold"
    assert b"hidden-" not in log.path.read_bytes()


def test_astra_failure_does_not_record_exception_text(tmp_path):
    log = Transcript(tmp_path / "agent.sock")
    log.begin("b" * 32, "offer")
    log.record_request(model="gpt-6.3-astra", system="", messages=[], tools=[], max_tokens=400)
    log.failure(RuntimeError("hidden-token"))
    with closing(sqlite3.connect(log.path)) as db:
        assert db.execute("SELECT failure, response FROM calls").fetchone() == ("RuntimeError", None)
    assert b"hidden-token" not in log.path.read_bytes()
