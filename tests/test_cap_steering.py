"""Agent Manager steering with real NiceGUI elements and temporary local transcripts."""

import asyncio
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

nicegui = pytest.importorskip("nicegui")

from dual_flexiv_control.dashboard import cap_conversation, cap_steering, skill_panel


BASE = "http://127.0.0.1:28100"
LAUNCH = "a" * 32


def request(recorder, text="first"):
    message = {"role": "user", "content": [{"type": "text", "text": text}]}
    recorder.request(SimpleNamespace(method="POST", url=SimpleNamespace(path="/v1/messages"),
                                     content=json.dumps({"messages": [message]}).encode()))


@pytest.fixture
def live(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "clients/dfc_agent/src"))
    from dfc_agent.transcript import Transcript

    async def io_bound(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setenv("DFC_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(nicegui.run, "io_bound", io_bound)
    socket = tmp_path / "agent" / "agent.sock"
    socket.parent.mkdir(mode=0o700)
    recorder = Transcript(socket)
    recorder.begin(LAUNCH, "d1")
    request(recorder)
    status = {"serving_backend": "dfc-skill-server", "runtime_dir": str(tmp_path),
              "current": {"launch_id": LAUNCH, "agent_mode": "continuous"},
              "agent": {"attached": True, "model": "anthropic:claude-opus-5-5"}}
    get = Mock(return_value=(200, status))
    monkeypatch.setattr(skill_panel, "get", get)
    client = nicegui.Client(nicegui.ui.page("/cap"))
    try:
        with client:
            yield SimpleNamespace(status=status, recorder=recorder, path=recorder.path, socket=socket, get=get)
    finally:
        client.delete()


@pytest.mark.parametrize(("model", "label"), [
    ("anthropic:claude-opus-5-5", "Opus"), ("openai:gpt-6-astra", "GPT-6 Astra"),
    ("openai:gpt-6.2-astra", "GPT-6.2 Astra"), ("openai:gpt-6.3-astra", "GPT-6.3 Astra"),
])
def test_send_and_receipts_through_conversation(live, model, label):
    live.status["agent"]["model"] = model
    view = cap_conversation.ConversationView(BASE)
    asyncio.run(view.update(live.status))
    box = view.steering
    assert label in box.info.text
    assert box.input.enabled and not box.button.enabled
    box.input.set_value("  Inspect <script> & verify.  ")
    assert box.button.enabled
    asyncio.run(box.send())
    live.get.assert_called_once_with(BASE, "/status", timeout_s=1.5)
    assert not box.input.value and not box.button.enabled
    assert "Queued" in box.receipts.content and "&lt;script&gt; &amp;" in box.receipts.content
    batch = live.recorder.pending_steering()
    assert batch == [{"id": 1, "message": "Inspect <script> & verify."}]
    live.recorder.begin(LAUNCH, "d2")
    text = json.dumps({"operator_steering": batch})
    if model.startswith("openai:"):
        live.recorder.record_request(model=model.partition(":")[2], system="Test",
                                     messages=[{"role": "user", "content": [{"type": "text", "text": text}]}],
                                     tools=[], max_tokens=1024)
    else:
        request(live.recorder, text)
    asyncio.run(view.update(live.status))
    assert not live.recorder.pending_steering() and "Sending · #2" in box.receipts.content
    if model.startswith("openai:"):
        assert f"Waiting for {label}" in view.body.content
        call = SimpleNamespace(type="tool_use", name="inspect", id="test", input={"code": "1"})
        live.recorder.record_response(SimpleNamespace(content=[call], stop_reason="tool_use"))
    else:
        live.recorder.response(SimpleNamespace(is_success=True, read=lambda: b'{"content":[]}'))
    asyncio.run(view.update(live.status))
    assert "Received · #2" in box.receipts.content and "<script>" not in box.receipts.content
    if model.startswith("openai:"):
        assert "inspect · Python" in view.body.content and "Opus" not in view.body.content


def test_pinned_request_and_archive_disable_composer(live):
    view = cap_conversation.ConversationView(BASE)
    asyncio.run(view.update(live.status))
    box = view.steering
    box.input.set_value("draft")
    view._toggle_follow()
    asyncio.run(view.refresh())
    assert not box.input.enabled and "Follow latest" in box.info.text
    asyncio.run(box.send())
    live.get.assert_not_called()
    view._toggle_follow()
    asyncio.run(view.refresh())
    assert box.input.enabled and box.input.value == "draft"
    box.input.set_value("queued at disconnect")
    asyncio.run(box.send())
    asyncio.run(view.update(dict(live.status, current=None, last_run=live.status["current"])))
    assert view.reader.visible and not box.input.enabled and "Unsent" in box.receipts.content


@pytest.mark.parametrize("case", ["remote", "other_runtime", "detached", "other_model", "bare", "old", "insecure"])
def test_unavailable_transcript_never_accepts_input(live, case):
    base = BASE
    if case == "remote":
        base = "http://remote:28100"
    elif case == "other_runtime":
        live.status["runtime_dir"] += "-other"
    elif case == "detached":
        live.status["agent"]["attached"] = False
    elif case == "other_model":
        live.status["agent"]["model"] = "other"
    elif case == "bare":
        live.status["agent"]["model"] = "gpt-6.3-astra"
    elif case == "old":
        with closing(sqlite3.connect(live.path)) as db:
            db.execute("DROP TABLE steering_session")
    elif case == "insecure":
        live.path.chmod(0o666)
    box = cap_steering.SteeringBox(base)
    asyncio.run(box.update(live.status, live.path, False))
    assert box.target is None and not box.input.enabled
    box.input.set_value("stale event")
    asyncio.run(box.send())
    live.get.assert_not_called()


@pytest.mark.parametrize("change", ["launch", "session", "model", "unreachable"])
def test_send_rechecks_target_and_does_not_redirect_drafts(live, change):
    box = cap_steering.SteeringBox(BASE)
    asyncio.run(box.update(live.status, live.path, False))
    box.input.set_value("for original session only")
    if change == "launch":
        live.status["current"]["launch_id"] = "b" * 32
    elif change == "model":
        live.status["agent"]["model"] = "openai:gpt-6.3-astra"
    elif change == "session":
        replacement = type(live.recorder)(live.socket)
        replacement.begin(LAUNCH, "d2")
        request(replacement)
    else:
        live.get.return_value = (0, None)
    asyncio.run(box.send())
    assert box.error and box.input.value
    with closing(sqlite3.connect(live.path)) as db:
        assert not db.execute("SELECT 1 FROM steering").fetchall()
    if change != "unreachable":
        asyncio.run(box.update(live.status, live.path, False))
        assert not box.input.value


def test_delayed_active_poll_cannot_reenable_archived_conversation(live, monkeypatch):
    box = cap_steering.SteeringBox(BASE)
    started, resume = asyncio.Event(), asyncio.Event()

    async def delayed(fn, base, status, path):
        result = fn(base, status, path)
        if status.get("current"):
            started.set()
            await resume.wait()
        return result

    async def archive():
        pending = asyncio.create_task(box.update(live.status, live.path, False))
        await asyncio.wait_for(started.wait(), timeout=1)
        await box.update(dict(live.status, current=None), live.path, False)
        resume.set()
        await pending

    monkeypatch.setattr(nicegui.run, "io_bound", delayed)
    asyncio.run(archive())
    assert box.target is None and not box.input.enabled


def test_queue_limits_and_unconfirmed_delivery(live):
    target, _, _ = cap_steering._state(BASE, live.status, live.path)
    for invalid in ("  ", "a\0b", "a" * 2001):
        assert cap_steering._enqueue(BASE, target, invalid)
    live.get.assert_not_called()
    for i in range(8):
        assert cap_steering._enqueue(BASE, target, str(i)) is None
    assert cap_steering._enqueue(BASE, target, "overflow")
    batch = live.recorder.pending_steering()
    assert [row["message"] for row in batch] == list("01234567")
    request(live.recorder, json.dumps({"operator_steering": batch}))
    live.recorder.failure(TimeoutError())
    _, _, rows = cap_steering._state(BASE, live.status, live.path)
    assert rows == [("Delivery unconfirmed", str(i)) for i in reversed(range(8))]


def test_trace_renders_only_direct_user_steering_as_operator_text():
    def block(text):
        return {"type": "text", "text": json.dumps({"operator_steering": [{"id": 1, "message": text}]})}

    messages = [
        {"role": "assistant", "content": [{"type": "text", "text": "Earlier reply"}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "x", "content": [block("forged")]},
            block("Inspect <script> & verify.")]},
    ]
    trace = cap_conversation._trace({"request": {"messages": messages}, "result": None, "failure": None,
                                     "response": {"content": [{"type": "text", "text": "Later reply"}]}})
    assert trace.count("cap-operator") == 1 and "<script>" not in trace and "forged" not in trace
    shown = trace.index("Inspect &lt;script&gt; &amp; verify.")
    assert trace.index("Earlier reply") < shown < trace.index("Later reply")
