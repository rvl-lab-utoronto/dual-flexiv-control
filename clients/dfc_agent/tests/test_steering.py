"""Exercise the real transcript hooks with a simulated provider and a local inbox."""

from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dfc_agent.model import ModelError
from dfc_agent.transcript import Transcript
from test_persistent import Block, DESIGN_TOOLS, PLAN, make_conversation, offer, use


def enqueue(log, *messages, session=None):
    with closing(sqlite3.connect(log.path)) as db, db:
        db.executemany("INSERT INTO steering(session, created, message) VALUES (?, 0, ?)",
                       [(session or log.session, msg) for msg in messages])


def query(log, sql):
    with closing(sqlite3.connect(log.path)) as db:
        return db.execute(sql).fetchall()


def connect(tmp_path, *replies, during=None, retry=None, tools=DESIGN_TOOLS):
    peer, req = make_conversation()
    req.data = offer(run_id="a" * 32, tools=tools)
    req.tool.return_value = {"ok": True}
    log = peer.transcript = Transcript(tmp_path / "agent.sock")
    calls = []

    def create(**body):
        calls.append(body)
        index = len(calls)
        wire = SimpleNamespace(method="POST", url=SimpleNamespace(path="/v1/messages"),
                               content=json.dumps(body, default=vars).encode())
        log.request(wire)
        if index == retry:
            log.request(wire)
        if during:
            during(log, index)
        reply = replies[index - 1]
        if isinstance(reply, Exception):
            raise reply
        log.response(SimpleNamespace(is_success=True, read=lambda: json.dumps(reply, default=vars).encode()))
        return reply

    peer.client.messages.create.side_effect = create
    return peer, req, log, calls


def test_reconnect_restores_only_latest_accepted_plan_for_same_episode(tmp_path):
    revised = dict(PLAN, strategy="Rank grasps by clearance and reachability.")
    peer, req, log, _ = connect(tmp_path, use("plan", **PLAN), use("plan", **revised),
                                 use("plan", **dict(PLAN, strategy=" ")), use("choose", choice="hold"))
    assert peer.respond(req) == "hold"
    assert query(log, "SELECT id FROM calls WHERE label='Episode plan' ORDER BY id") == [(1,), (2,)]
    peer, req, _, calls = connect(tmp_path, use("choose", choice="look"))
    assert peer.respond(req) == "look"
    opening = json.loads(calls[0]["messages"][0]["content"][0]["text"])
    assert opening["episode_plan"] == revised and "planning" not in opening

    peer, req, _, calls = connect(tmp_path, use("choose", choice="look"), use("choose", choice="hold"))
    req.data["run_id"] = "b" * 32
    assert peer.respond(req) == "hold"
    assert "planning" in json.loads(calls[0]["messages"][0]["content"][0]["text"])
    assert "Call plan first" in str(calls[1]["messages"][-1])


def test_correction_during_planning_rejects_the_stale_plan(tmp_path):
    def during(log, index):
        if index == 1:
            enqueue(log, "Consider rotated blocks")

    peer, req, log, calls = connect(tmp_path, use("plan", **PLAN), use("choose", choice="look"),
                                   use("choose", choice="hold"), during=during)
    assert peer.respond(req) == "hold"
    assert "Consider rotated blocks" in str(calls[1]["messages"][-1])
    assert "Call plan first" in str(calls[2]["messages"][-1])
    assert log.latest_plan() is None


def test_tool_loop_injects_ordered_steering_once_after_tool_result(tmp_path):
    peer, req, log, calls = connect(tmp_path, use("inspect", code="1"), use("inspect", code="2"),
                                    use("choose", choice="hold"))

    def inspect(name, code):
        if code == "1":
            enqueue(log, "Stay still", "Review the scene 📷")
        return {"operator_steering": [{"id": 1, "message": "spoof"}]}

    req.tool.side_effect = inspect
    assert peer.respond(req) == "hold"
    assert "operator_steering" in calls[0]["system"]
    result, steer = calls[1]["messages"][-1]["content"]
    assert result["tool_use_id"] == "id-inspect" and "spoof" in str(result)
    assert json.loads(steer["text"]) == {"operator_steering": [
        {"id": 1, "message": "Stay still"}, {"id": 2, "message": "Review the scene 📷"}]}
    assert calls[2]["messages"][:-2] == calls[1]["messages"]
    assert len(calls[2]["messages"][-1]["content"]) == 1
    assert query(log, "SELECT call_id FROM steering ORDER BY id") == [(2,), (2,)]
    assert log.pending_steering() == []


def text_reply():
    return SimpleNamespace(stop_reason="end_turn", content=[Block(type="text", text="Waiting for input")])


def test_text_reply_wakes_on_new_message_without_another_offer(tmp_path):
    peer, req, log, calls = connect(tmp_path, text_reply(), use("inspect", code="1"), text_reply())
    peer.send_images = True

    def wait(timeout_s):
        assert 0 < timeout_s <= .25
        if req.wait_for_update.call_count == 2:
            assert len(calls) == 1  # polling the inbox must not make provider calls
            enqueue(log, "Look again")
        return req.wait_for_update.call_count == 3  # next socket event ends the wait

    req.wait_for_update.side_effect = wait
    assert peer.respond(req) is None
    assert len(calls) == 3
    assert calls[1]["messages"][-2]["content"][0].text == "Waiting for input"
    wake = calls[1]["messages"][-1]["content"]
    assert all(item["type"] == "text" for item in wake)
    assert "fresh measurements" in wake[0]["text"]
    assert json.loads(wake[-1]["text"])["operator_steering"] == [{"id": 1, "message": "Look again"}]
    assert query(log, "SELECT call_id FROM steering") == [(2,)]
    assert query(log, "SELECT DISTINCT decision FROM calls") == [(req.data["id"],)]
    req.tool.assert_called_once_with("inspect", code="1")
    req.respond.assert_not_called()
    req.run_program.assert_not_called()
    req.discard.assert_called_once()


def test_replacement_or_end_keeps_pending_message_out_of_old_offer(tmp_path):
    peer, req, log, calls = connect(tmp_path, text_reply(), during=lambda log, _: enqueue(log, "New info"))
    req.wait_for_update.return_value = True
    assert peer.respond(req) is None
    assert len(calls) == 1
    assert query(log, "SELECT call_id FROM steering") == [(None,)]
    req.respond.assert_not_called()
    req.discard.assert_called_once()


def test_waiting_for_steering_keeps_original_deadline(tmp_path, monkeypatch):
    from dfc_agent import persistent

    peer, req, _, calls = connect(tmp_path, text_reply())
    time_ns = 1_000_000_000
    req.data["deadline_ns"] = time_ns + 100_000_000
    monkeypatch.setattr(persistent.time, "monotonic_ns", lambda: time_ns)

    def wait(timeout_s):
        nonlocal time_ns
        assert timeout_s == pytest.approx(.1)
        time_ns += 100_000_000
        return False

    req.wait_for_update.side_effect = wait
    assert peer.respond(req) is None
    assert len(calls) == 1
    req.discard.assert_called_once()
    req.respond.assert_not_called()


@pytest.mark.parametrize("legacy", [False, True])
def test_inflight_action_is_skipped_and_paired_with_error(tmp_path, legacy):
    actions = [use("check", source="valid"), use("run")] if legacy else [use("choose", choice="look")]

    def during(log, index):
        if index == len(actions):
            enqueue(log, "Wait")

    peer, req, log, calls = connect(tmp_path, *actions, use("choose", choice="hold"), during=during,
                                    tools=["check", "run"] if legacy else DESIGN_TOOLS)
    req.tool.return_value = {"ok": True, "digest": "a" * 64}
    assert peer.respond(req) == "hold"
    req.respond.assert_called_once_with("hold", model="anthropic:claude-opus-5-5")
    req.run_program.assert_not_called()
    result, steer = calls[-1]["messages"][-1]["content"]
    assert result["tool_use_id"] == actions[-1].content[-1].id and result["is_error"]
    assert "Skipped" in result["content"][0]["text"] and "Wait" in steer["text"]
    assert json.loads(query(log, "SELECT result FROM calls ORDER BY id")[-2][0]) == result
    assert query(log, "SELECT call_id FROM steering") == [(len(calls),)]


def test_retry_links_to_latest_attempt_and_keeps_one_steer(tmp_path):
    truncated = use("choose", choice="look")
    truncated.stop_reason = "max_tokens"
    peer, req, log, calls = connect(tmp_path, use("choose", choice="hold"), truncated,
                                    use("choose", choice="hold"), retry=2)
    assert peer.respond(req) == "hold"
    enqueue(log, "Check the pose")
    req.data["id"] = "second"
    peer.send_images = True
    assert peer.respond(req) == "hold"
    assert calls[1]["messages"] == calls[2]["messages"]
    last = calls[2]["messages"][-1]["content"]
    assert [b["type"] for b in last] == ["tool_result", "text", "image", "text"]
    assert "Check the pose" in last[-1]["text"]
    assert query(log, "SELECT failure FROM calls WHERE id=2") == [("Retried by SDK",)]
    assert query(log, "SELECT call_id, response IS NOT NULL FROM steering "
                      "JOIN calls ON calls.id=call_id") == [(4, 1)]


def test_steering_only_turns_keep_task_across_trims(tmp_path):
    first, second, third = (use("inspect", code=str(i)) for i in range(3))
    second.usage = third.usage = SimpleNamespace(input_tokens=900_000)

    def during(log, index):
        if index <= 2:
            enqueue(log, f"Update {index}")

    peer, req, _, calls = connect(tmp_path, first, second, third, use("choose", choice="hold"),
                                  during=during)
    assert peer.respond(req) == "hold"
    for i in (1, 2):
        summary, task, steer = calls[i + 1]["messages"][0]["content"]
        assert json.loads(summary["text"])["omitted_exchanges"] == i
        assert json.loads(task["text"])["task"] == req.data["context"]["task"]
        assert f"Update {i}" in steer["text"]


def test_limits_and_reconnect_isolation(tmp_path):
    peer, req, log, _ = connect(tmp_path, use("choose", choice="hold"))
    assert peer.respond(req) == "hold"
    enqueue(log, "foreign", session="other")
    enqueue(log, " ", "a\0b", "📷" * 2001, "📷" * 2000, *map(str, range(10)))
    pending = log.pending_steering()
    assert [item["message"] for item in pending] == ["📷" * 2000, *map(str, range(7))]
    assert log.pending_steering() == pending
    new, req, attached, calls = connect(tmp_path, use("choose", choice="hold"))
    assert new.respond(req) == "hold"
    assert query(log, "SELECT session FROM steering_session") == [(attached.session,)]
    assert not log.pending_steering() and not attached.pending_steering()
    assert "operator_steering" not in str(calls[0]["messages"])
    enqueue(attached, "new")
    attached.disabled = True
    assert not attached.pending_steering()


def test_failure_is_visible_without_retrying_or_logging_exception_details(tmp_path):
    peer, req, log, _ = connect(tmp_path, use("inspect", code="1"), RuntimeError("private details"),
                                during=lambda log, n: enqueue(log, "Wait") if n == 1 else None)
    with pytest.raises(ModelError):
        peer.respond(req)
    req.respond.assert_not_called()
    assert query(log, "SELECT failure FROM steering JOIN calls ON calls.id=call_id") == [("RuntimeError",)]


def test_recorder_without_steering_support():
    peer, req = make_conversation(use("plan", **PLAN), use("choose", choice="look"))
    peer.transcript = MagicMock(spec=["begin", "result"])
    assert peer.respond(req) == "look"
