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
from dfc_policy_client.session import validate_replay, validate_simulation_call, validate_simulation_files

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


def test_local_wait_timeout_keeps_the_same_offer_and_deadline(pair):
    client, peer = pair
    offer = tool_offer()
    peer.send(json.dumps(offer))
    event = next(client.events())
    assert event.wait_for_update(0.01) is False
    assert client.observe() == event.data == offer
    event.respond("look")
    assert json.loads(peer.recv(timeout=1)) == {"type": "choice", "id": "first", "choice": "look"}


@pytest.mark.parametrize("following", [END, dict(DECISION, id="second")])
def test_wait_for_update_preserves_the_next_event_without_replying(pair, following):
    client, peer = pair
    peer.send(json.dumps(tool_offer()))
    events = client.events()
    event = next(events)
    peer.send(json.dumps(following))
    assert event.wait_for_update(1) is True
    assert event.wait_for_update(0.01) is True
    with pytest.raises(TimeoutError, match="expired"):
        event.respond("look")
    event.discard()
    if following == END:
        assert list(events) == []
    else:
        assert next(events).data == following
    with pytest.raises(RuntimeError, match="no longer pending"):
        event.wait_for_update(0.01)
    with pytest.raises(TimeoutError):
        peer.recv(timeout=0.02)


def test_wait_for_update_validates_timeout_and_incoming_frame(pair):
    client, peer = pair
    peer.send(json.dumps(tool_offer()))
    event = next(client.events())
    peer.send(json.dumps(dict(DECISION, id="second", run_id="another")))
    for value in (True, None, "1", -1, 0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout_s"):
            event.wait_for_update(value)
    with pytest.raises(ProtocolError, match="run_id"):
        event.wait_for_update(1)
    with pytest.raises(RuntimeError, match="closed"):
        client.observe()


def test_source_requires_an_offered_topic_and_leaves_the_decision_pending(pair, monkeypatch):
    client, peer = pair
    monkeypatch.setattr("dfc_policy_client.session.uuid.uuid4", lambda: UUID(int=0))
    topic = "robot.arm().action"
    peer.send(json.dumps(tool_offer()))
    first = next(client.events())
    with pytest.raises(ValueError, match="not offered"):
        first.tool("source", topic=topic)
    first.discard()

    offer = dict(tool_offer(), id="next", tools=["docs", "source"])
    peer.send(json.dumps(offer))
    event = next(client.events())
    for args in ({}, {"topic": None}, {"topic": ""}, {"topic": "  "}, {"topic": "../code.py"},
                 {"path": "code.py"}, {"topic": topic, "path": "code.py"}):
        with pytest.raises(ValueError, match="topic"):
            event.tool("source", **args)
    result = {"ok": True, "topic": topic, "source": "def action(self): pass", "related": []}
    peer.send(json.dumps({"type": "tool_result", "id": "next", "run_id": "run",
                          "call_id": "0" * 32, "result": result}))
    assert event.tool("source", topic=topic) == result
    assert json.loads(peer.recv(timeout=1)) == {
        "type": "tool", "id": "next", "call_id": "0" * 32,
        "name": "source", "arguments": {"topic": topic}}
    assert client.observe() == offer and event.data == offer
    assert result["source"] not in json.dumps(client.history())


def test_replay_is_an_explicit_opt_in(monkeypatch):
    from unittest.mock import MagicMock

    connect = MagicMock()
    monkeypatch.setattr("dfc_policy_client.session.unix_connect", connect)
    for invalid in ("yes", 1, None):
        with pytest.raises(ValueError, match="replay"):
            Session.attach("/test", replay=invalid)
    connect.assert_not_called()
    with Session.attach("/test"):
        assert connect.call_args.kwargs["additional_headers"] is None
    with Session.attach("/test", replay=True):
        assert connect.call_args.kwargs["additional_headers"] == {"X-DFC-Agent-Replay": "1"}


def test_replay_accepts_only_bounded_frame_queries_in_this_launch():
    for args in (
        {}, {"camera": "cam/wrist_right/color"}, {"attempt": 1}, {"attempt": 2, "count": 8},
        {"start_s": 0, "end_s": 0, "count": 1},
        {"camera": "cam/static/left", "attempt": 1, "start_s": 0.5, "end_s": 20},
        {"timestamps_s": [0]}, {"attempt": 2, "timestamps_s": [i / 2 for i in range(8)]},
    ):
        validate_replay(args)
    for bad in (
        None, [], {"path": "/tmp/recording.mp4"}, {"launch_id": "other"}, {"episode": 2},
        {"camera": "cam/../left"}, {"camera": "/cam/static/left"}, {"camera": "cam/left"},
        {"camera": "cam/static/left/extra"}, {"camera": 12}, {"attempt": False}, {"attempt": 0},
        {"attempt": 1.5}, {"count": 6}, {"timestamps_s": 1}, {"timestamps_s": []},
        {"timestamps_s": [0] * 9}, {"attempt": 1, "timestamps_s": [2], "count": 1},
        {"timestamps_s": [2], "start_s": 1, "end_s": 2},
        {"start_s": 1}, {"end_s": 2}, {"start_s": 1, "end_s": 0},
        *({"attempt": 1, "count": count} for count in (False, 0, 9, 1.5)),
    ):
        with pytest.raises(ValueError):
            validate_replay(bad)
    for value in (None, True, "0", -1, float("nan"), float("inf"), 10**400):
        for bad in ({"timestamps_s": [value]}, {"start_s": value, "end_s": 1},
                    {"start_s": 0, "end_s": value}):
            with pytest.raises(ValueError):
                validate_replay(bad)


def test_replay_requires_an_offer_and_leaves_the_decision_pending(pair, monkeypatch):
    client, peer = pair
    monkeypatch.setattr("dfc_policy_client.session.uuid.uuid4", lambda: UUID(int=0))
    peer.send(json.dumps(tool_offer()))
    first = next(client.events())
    with pytest.raises(ValueError, match="not offered"):
        first.tool("replay")
    first.discard()

    offer = dict(tool_offer(), id="next", tools=["design", "replay"])
    peer.send(json.dumps(offer))
    event = next(client.events())
    with pytest.raises(ValueError, match="timestamps_s"):
        event.tool("replay", timestamps_s=[-1])
    result = {"ok": True, "image": "HISTORYJPEG"}
    peer.send(json.dumps({"type": "tool_result", "id": "next", "run_id": "run",
                          "call_id": "0" * 32, "result": result}))
    assert event.tool("replay", attempt=1, timestamps_s=[1.5]) == result
    assert json.loads(peer.recv(timeout=1)) == {
        "type": "tool", "id": "next", "call_id": "0" * 32, "name": "replay",
        "arguments": {"attempt": 1, "timestamps_s": [1.5]}}
    assert client.observe() == event.data == offer
    assert result["image"] not in json.dumps(client.history())


def test_simulation_projects_accept_only_bounded_flat_text_files():
    validate_simulation_files({"simulator.py": "é" * (128 << 10)})
    validate_simulation_files({"simulator.py": "pass", **{f"part_{i}.obj": "" for i in range(31)}})
    for files in [
        None, {}, {"simulator.py": " "}, {"other.py": "pass"}, {"simulator.py": "x\0"},
        {"simulator.py": "pass", "part.csv": 10}, {"simulator.py": "pass", "part.csv": "é" * (128 << 10)},
        {"simulator.py": "pass", **{f"part_{i}.txt": "" for i in range(32)}},
        *({"simulator.py": "pass", path: ""} for path in
          ("../secret.py", "a/b.txt", "x.py\n", ".env", "test.bin", "a" * 64 + ".py")),
    ]:
        with pytest.raises(ValueError):
            validate_simulation_files(files)


def test_simulation_library_request_bounds():
    offer = {**DECISION, "tools": ["simulate", "list_simulations", "develop_simulation"],
             "context": {"simulation_coders": ["fable"]}}
    new = {"name": "Lab", "agent": "fable", "instruction": "é" * 4096}
    validate_simulation_call("develop_simulation", {**new, "template": "empty", "choice": "look"}, offer)
    for bad in [
        {"name": "bad/name"}, {"name": "Lab" * 22}, {"agent": "codex"}, {"agent": None},
        {"template": "other"}, {"template": "empty", "revision": 1}, {"revision": 2**63},
        {"instruction": " "}, {"instruction": "é" * 4097}, {"choice": "hold"}, {"choice": "unknown"},
        {"source": " "}, {"rows": 10001}, {"blocks": [[0] * 6]}, {"scope": "private"},
    ]:
        with pytest.raises(ValueError):
            validate_simulation_call("develop_simulation", {**new, **bad}, offer)
    for bad in [{"job_id": "../path"}, {"wait_s": True}, {"wait_s": -1}, {"wait_s": 15.1}]:
        with pytest.raises(ValueError):
            validate_simulation_call("simulation_job", {"job_id": "a" * 32, **bad}, offer)
    with pytest.raises(ValueError):
        validate_simulation_call("simulate", {"revision": 2}, offer)
    with pytest.raises(ValueError):
        validate_simulation_call("simulate", {"simulation": "Lab"}, {**offer, "tools": ["simulate"]})


def test_simulate_validates_requested_scene_and_motion_before_sending(pair, monkeypatch):
    client, peer = pair
    monkeypatch.setattr("dfc_policy_client.session.uuid.uuid4", lambda: UUID(int=0))
    peer.send(json.dumps(tool_offer()))
    first = next(client.events())
    with pytest.raises(ValueError, match="not offered"):
        first.tool("simulate")
    first.discard()

    offer = dict(tool_offer(), id="next", tools=["design", "simulate"],
                 choices=["look", "hold", "resume", "exit"])
    peer.send(json.dumps(offer))
    event = next(client.events())
    pose = [0, 0.11, 0.015, -1.4]
    invalid = [
        {"choice": c} for c in ("hold", "resume", "exit", "missing", ["look"], None)
    ] + [{"source": s} for s in (" ", False, "é" * 25000)] + [
        {"choice": "look", "source": "x"}, {"other": True}, {"rows": 0}, {"rows": 10001},
        {"rows": True}, {"rows": 1.0}, {"blocks": None}, {"blocks": [pose] * 65},
        {"blocks": [pose[:3]]}, {"blocks": [pose + [0]]}, {"blocks": pose},
    ] + [{"blocks": [[0, 0, 0, x]]} for x in (True, None, "0", float("inf"), float("nan"), 10**500)]
    for args in invalid:
        with pytest.raises(ValueError):
            event.tool("simulate", **args)
    args = {"choice": "look", "blocks": [pose] * 64, "rows": 10000}
    result = {"ok": True, "image": "PREVIEW"}
    peer.send(json.dumps({"type": "tool_result", "id": "next", "run_id": "run",
                          "call_id": "0" * 32, "result": result}))
    assert event.tool("simulate", **args) == result
    assert json.loads(peer.recv(timeout=1)) == {
        "type": "tool", "id": "next", "call_id": "0" * 32, "name": "simulate", "arguments": args}
    assert client.observe() == event.data == offer
    assert "PREVIEW" not in json.dumps(client.history())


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
