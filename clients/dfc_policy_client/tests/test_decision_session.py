"""The agent interface against a local skill-server stand-in."""

import json
import queue
import tempfile
import threading
import time
from uuid import UUID

import pytest
from websockets.sync.server import unix_serve

from dfc_policy_client import ProtocolError, Session

DECISION = {
    "type": "decision", "run_id": "run", "id": "first", "question": "Next step?",
    "choices": ["look", "finish"], "images": {"left": "YWJj"},
    "context": {"attempt": 1}, "timeout_s": 1.0,
}
END = {"type": "end", "reason": "finished"}


@pytest.fixture
def pair():
    peers = queue.Queue()
    done = threading.Event()

    def handle(ws):
        peers.put(ws)
        done.wait(5)

    with tempfile.TemporaryDirectory() as folder:
        path = folder + "/session.sock"
        with unix_serve(handle, path, compression=None) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with Session.attach(path, timeout_s=1) as client:
                    yield client, peers.get(timeout=1)
            finally:
                done.set()
                server.shutdown()
                thread.join(timeout=2)


def test_launch_id_also_pins_first_offer_from_a_legacy_server(monkeypatch):
    from unittest.mock import MagicMock

    ws = MagicMock()
    ws.recv.return_value = json.dumps(DECISION)
    monkeypatch.setattr("dfc_policy_client.session.unix_connect", lambda *a, **kw: ws)
    with Session.attach("/test", launch_id="different") as client:
        with pytest.raises(ProtocolError, match="run_id"):
            next(client.events())
        assert not client.history()
        ws.send.assert_not_called()


def test_observe_and_run_only_use_the_current_offered_steps(pair):
    client, peer = pair
    peer.send(json.dumps(DECISION))
    observed = client.observe()
    observed["choices"].append("invented")
    assert client.observe() == DECISION
    with pytest.raises(ValueError, match="choice"):
        client.run("invented")
    second = dict(DECISION, id="second", choices=["finish"])
    peer.send(json.dumps(second))
    assert client.run("look", model="local") == second
    assert json.loads(peer.recv(timeout=1)) == {
        "type": "choice", "id": "first", "choice": "look", "model": "local",
    }
    peer.send(json.dumps(END))
    assert client.run("finish") == client.observe() == END
    assert json.loads(peer.recv(timeout=1)) == {"type": "choice", "id": "second", "choice": "finish"}
    assert list(client.events()) == []
    with pytest.raises(RuntimeError, match="ended"):
        client.run("finish")
    history = client.history()
    assert [e["type"] for e in history] == ["decision", "choice", "decision", "choice", "end"]
    assert "images" not in history[0]


def test_event_reply_is_bound_to_one_decision(pair):
    client, peer = pair
    peer.send(json.dumps(DECISION))
    events = client.events()
    first = next(events)
    assert first.data == DECISION
    first.respond("look")
    peer.send(json.dumps(dict(DECISION, id="second")))
    second = next(events)
    with pytest.raises(RuntimeError, match="no longer pending"):
        first.respond("look")
    second.respond("finish")
    peer.send(json.dumps(END))
    assert list(events) == []
    assert [json.loads(peer.recv(timeout=1))["id"] for _ in range(2)] == ["first", "second"]


def test_cancel_at_checkpoint_does_not_send_a_choice(pair):
    client, peer = pair
    peer.send(json.dumps(DECISION))
    events = client.events()
    decision = next(events)
    client.cancel()
    assert json.loads(peer.recv(timeout=1)) == {"type": "cancel"}
    assert list(events) == []
    with pytest.raises(RuntimeError):
        decision.respond("look")


def test_discard_only_releases_the_pending_request(pair):
    client, peer = pair
    peer.send(json.dumps(DECISION))
    peer.send(json.dumps(dict(DECISION, id="second")))
    events = client.events()
    first = next(events)
    first.discard()
    second = next(events)
    with pytest.raises(RuntimeError, match="no longer pending"):
        first.discard()
    second.respond("finish")
    assert json.loads(peer.recv(timeout=1))["id"] == "second"


def test_shadow_event_backlog_can_be_read_after_late_replies(pair):
    client, peer = pair
    for key in ["first", "second"]:
        peer.send(json.dumps(dict(DECISION, id=key, shadow=True)))
    peer.send(json.dumps(END))
    peer.close()
    for decision in client.events():
        decision.respond("look")
    assert [e["type"] for e in client.history()] == ["decision", "decision", "end"]
    assert client.observe() == END


def test_shadow_can_skip_a_decision(pair):
    client, peer = pair
    peer.send(json.dumps(dict(DECISION, shadow=True)))
    peer.send(json.dumps(END))
    assert [request.data["id"] for request in client.events()] == ["first"]


@pytest.mark.parametrize("bad", [
    b"binary", "not-json", "{}", json.dumps(dict(DECISION, choices=[])),
    json.dumps(dict(DECISION, timeout_s=float("nan"))),
    json.dumps(dict(DECISION, deadline_ns=True)),
])
def test_invalid_event_closes_session(pair, bad):
    client, peer = pair
    peer.send(bad)
    with pytest.raises(ProtocolError):
        client.observe()
    with pytest.raises(RuntimeError, match="closed"):
        client.observe()


@pytest.mark.parametrize("mismatch", [DECISION, dict(DECISION, id="next", run_id="other")])
def test_no_duplicate_decisions_or_run_switches(pair, mismatch):
    client, peer = pair
    peer.send(json.dumps(DECISION))
    peer.send(json.dumps(mismatch))
    with pytest.raises(ProtocolError):
        client.run("look")


def test_disconnect_is_not_an_end_event(pair):
    client, peer = pair
    peer.close()
    with pytest.raises(ConnectionError, match="disconnected"):
        client.observe()


def tool_offer():
    return dict(DECISION, mode="continuous", tools=["python", "check", "run"],
                deadline_ns=time.monotonic_ns() + 2_000_000_000)


@pytest.mark.parametrize("following", [END, dict(DECISION, id="second")])
def test_decision_change_during_rpc_preserves_the_next_event(pair, following):
    client, peer = pair
    peer.send(json.dumps(tool_offer()))
    events = client.events()
    event = next(events)
    peer.send(json.dumps(following))
    with pytest.raises(TimeoutError):
        event.tool("python", code="inspect")
    event.discard()
    assert client.observe() == following
    assert "inspect" not in json.dumps(client.history())
    if following == END:
        assert list(events) == []
    else:
        next(events).respond("finish")


def test_client_rejects_oversize_or_expired_tool_requests_before_sending(pair):
    client, peer = pair
    peer.send(json.dumps(tool_offer()))
    event = next(client.events())
    with pytest.raises(ValueError, match="64 KiB"):
        event.tool("python", code="a" * (64 << 10))
    event.respond("look")
    assert json.loads(peer.recv(timeout=1))["type"] == "choice"
    peer.send(json.dumps(dict(tool_offer(), id="expired", deadline_ns=1)))
    current = next(client.events())
    with pytest.raises(TimeoutError):
        current.tool("python", code="test")
    current.discard()
    with pytest.raises(TimeoutError):
        peer.recv(timeout=0.02)


def test_mismatched_tool_reply_closes_the_connection(pair):
    client, peer = pair
    peer.send(json.dumps(tool_offer()))
    event = next(client.events())
    peer.send(json.dumps({"type": "tool_result", "id": "first", "run_id": "run",
                          "call_id": "different", "result": {"output": "wrong request"}}))
    with pytest.raises(ProtocolError):
        event.tool("python", code="inspect")
    with pytest.raises(RuntimeError, match="closed"):
        client.observe()


@pytest.mark.parametrize("invalid", [
    {"name": "different"}, {"revision": True}, {"steps": ["missing"]}, {"digest": "invalid"},
])
def test_invalid_design_metadata_cannot_authorize_a_choice(pair, monkeypatch, invalid):
    client, peer = pair
    monkeypatch.setattr("dfc_policy_client.session.uuid.uuid4", lambda: UUID(int=0))
    offer = tool_offer()
    offer["tools"] += ["design", "inspect", "compose"]
    peer.send(json.dumps(offer))
    event = next(client.events())
    result = {"ok": True, "name": "new_skill", "revision": 1,
              "summary": "Saved", "digest": "0" * 64, **invalid}
    peer.send(json.dumps({"type": "tool_result", "id": "first", "run_id": "run",
                          "call_id": "0" * 32, "result": result}))
    with pytest.raises(ProtocolError, match="invalid design"):
        event.tool("design", name="new_skill", source="private text")
    assert event.data == offer and "private text" not in json.dumps(client.history())
    with pytest.raises(RuntimeError, match="closed"):
        client.observe()
