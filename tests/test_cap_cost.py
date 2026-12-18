"""Token billing examples for decision transcripts and episode reviews."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from dual_flexiv_control.dashboard.cap_cost import CostSummary, estimate_usd

ASTRA = "gpt-6.3-astra"
OPUS = "claude-opus-5-5"


@pytest.mark.parametrize("model,expected", [
    (ASTRA, 8 + 4 * 0.40 + 5 * 10 + 2 * 20 + 40),
    ("openai:gpt-6.2-astra", 8 + 4 * 0.40 + 5 * 10 + 2 * 20 + 40),
    ("gpt-6-astra", 10 + 4 * 1 + 5 * 12.50 + 2 * 25 + 50),
])
def test_astra_separates_reads_writes_and_ordinary_input(model, expected):
    usage = {"input_tokens": 12_000, "output_tokens": 1_000,
             "output_tokens_details": {"reasoning_tokens": 500},
             "input_tokens_details": {"cached_tokens": 4_000, "cache_write_tokens": 7_000,
                                      "cache_write_tokens_details": {"ttl_30m_tokens": 5_000,
                                                                     "ttl_12h_tokens": 2_000}}}
    assert estimate_usd(model, usage) == (pytest.approx(expected / 1_000), False)


@pytest.mark.parametrize("inputs,expected", [
    (272_000, 1_000 * 8 + 270_000 * 0.40 + 1_000 * 10 + 100 * 40),
    (272_001, 1_001 * 16 + 270_000 * 0.80 + 1_000 * 20 + 100 * 60),
])
def test_astra_long_context_uses_total_input_for_the_entire_call(inputs, expected):
    usage = {"input_tokens": inputs, "output_tokens": 100,
             "input_tokens_details": {"cached_tokens": 270_000, "cache_write_tokens": 1_000}}
    assert estimate_usd("openai:" + ASTRA, usage) == (pytest.approx(expected / 1_000_000), False)


def test_opus_cache_is_separate_and_has_no_long_context_surcharge():
    usage = {"input_tokens": 1_000, "output_tokens": 1_000,
             "cache_read_input_tokens": 400_000, "cache_creation_input_tokens": 3_000,
             "cache_creation": {"ephemeral_5m_input_tokens": 1_000, "ephemeral_1h_input_tokens": 2_000}}
    assert estimate_usd("anthropic:" + OPUS, usage) == (pytest.approx(0.125), False)
    del usage["cache_creation"]
    assert estimate_usd(OPUS, usage) == (pytest.approx(0.119), False)


def test_missing_writes_are_distinct_from_explicit_zero():
    usage = {"input_tokens": 2, "output_tokens": 1, "input_tokens_details": {"cached_tokens": 1}}
    assert estimate_usd(ASTRA, usage) == (pytest.approx(0.0000484), True)
    usage["input_tokens_details"]["cache_write_tokens"] = 0
    assert estimate_usd(ASTRA, usage) == (pytest.approx(0.0000484), False)
    assert estimate_usd(OPUS, {"input_tokens": 1, "output_tokens": 1}) == (pytest.approx(0.000024), True)


@pytest.mark.parametrize("model,usage", [
    ("other", {}), ("anthropic:" + ASTRA, {}), ("openai:" + OPUS, {}), (None, {}),
    (ASTRA, {"input_tokens": True}), (OPUS, {"output_tokens": -1}),
    (ASTRA, {"input_tokens": 0, "output_tokens": 0}), (ASTRA, {"input_tokens_details": []}),
    (ASTRA, {"input_tokens_details": {"cached_tokens": 9, "cache_write_tokens": 2}}),
    (ASTRA, {"input_tokens_details": {"cache_write_tokens": "1"}}),
    (OPUS, {"cache_read_input_tokens": -1}),
    (OPUS, {"cache_creation_input_tokens": 3, "cache_creation": {
        "ephemeral_5m_input_tokens": 1, "ephemeral_1h_input_tokens": 1}}),
])
def test_unknown_model_or_corrupt_usage_never_creates_a_zero_price(model, usage):
    assert estimate_usd(model, {"input_tokens": 10, "output_tokens": 4, **usage}) == (None, True)


@pytest.mark.parametrize("usage", [None, {}, {"input_tokens": 10}, {"output_tokens": 3}])
def test_missing_usage_cannot_be_priced(usage):
    assert estimate_usd(ASTRA, usage) == (None, True)


@pytest.fixture
def transcript(tmp_path, monkeypatch):
    pytest.importorskip("nicegui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "clients/dfc_agent/src"))
    from dfc_agent.transcript import Transcript

    monkeypatch.setenv("DFC_RUNTIME_DIR", str(tmp_path))
    socket = tmp_path / "agent" / "agent.sock"
    socket.parent.mkdir(mode=0o700)
    recorder = Transcript(socket)
    recorder.begin("a" * 32, "first")
    return recorder


def _request(recorder, model=ASTRA):
    recorder.record_request(model=model, system="", tools=[], max_tokens=2_000,
                            messages=[{"role": "user", "content": [{"type": "text", "text": "Test"}]}])


def _reply(recorder, **usage):
    recorder.record_response(SimpleNamespace(content=[], stop_reason="end_turn", usage=usage))


def test_decision_cost_missing_and_incomplete_usage(transcript):
    from dual_flexiv_control.dashboard.cap_conversation import decision_cost

    assert decision_cost(None) == decision_cost(transcript.path) == CostSummary()
    _request(transcript)
    transcript.failure(TimeoutError())
    _request(transcript, "unknown")
    _reply(transcript, input_tokens=200, output_tokens=100)
    assert decision_cost(transcript.path) == CostSummary(None, True, 2, 0)
    assert decision_cost(transcript.path).label == "Unavailable"
    _request(transcript)
    _reply(transcript, input_tokens=1, output_tokens=1)
    assert decision_cost(transcript.path) == CostSummary(pytest.approx(0.000048), True, 3, 1)
    assert decision_cost(transcript.path).label == "<$0.0001 · partial"


@pytest.fixture
def client(monkeypatch):
    nicegui = pytest.importorskip("nicegui")

    async def io_bound(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr(nicegui.run, "io_bound", io_bound)
    client = nicegui.Client(nicegui.ui.page("/cap"))
    try:
        with client:
            yield client
    finally:
        client.delete()


def test_rollout_cost_updates_while_pinned_across_attachments(client, transcript, monkeypatch):
    from dfc_agent.transcript import Transcript

    from dual_flexiv_control.dashboard import cap_conversation as conversation

    priced = []

    def track(model, usage):
        priced.append(model)
        return estimate_usd(model, usage)

    monkeypatch.setattr(conversation, "estimate_usd", track)
    _request(transcript)
    _reply(transcript, input_tokens=1_000, output_tokens=1_000,
           input_tokens_details={"cached_tokens": 0, "cache_write_tokens": 100})
    view = conversation.ConversationView("http://localhost:28100")
    status = {"current": {"launch_id": transcript.path.stem}}
    asyncio.run(view.update(status))
    assert "Cache written <b>100</b>" in view.body.content
    assert "Request #1 <b>$0.0482</b>" in view.costs.content
    view._toggle_follow()
    original = view.call
    other = Transcript(transcript.directory.parent / "agent.sock")
    other.begin(transcript.path.stem, "second")
    _request(other, OPUS)
    asyncio.run(view.update(status))
    assert "$0.0482 · partial" in view.costs.content and "1 of 2 priced" in view.costs.content
    _reply(other, input_tokens=1_000, output_tokens=1_000,
           cache_read_input_tokens=0, cache_creation_input_tokens=0)
    assert conversation.decision_cost(other.path) == CostSummary(pytest.approx(0.0722), False, 2, 2)
    asyncio.run(view.update(status))
    assert "This run <b>$0.0722</b>" in view.costs.content and "partial" not in view.costs.content
    assert "Request #1 <b>$0.0482</b>" in view.costs.content and original is view.call
    view._toggle_follow()
    asyncio.run(view.update(status))
    assert "Request #2 <b>$0.0240</b>" in view.costs.content
    assert priced == [ASTRA, OPUS]


def test_active_run_cost_follows_local_launch_and_hides_unrelated_data(client, transcript, monkeypatch):
    from dual_flexiv_control.dashboard import cap

    _request(transcript)
    _reply(transcript, input_tokens=1_000, output_tokens=1_000,
           input_tokens_details={"cached_tokens": 0, "cache_write_tokens": 0})
    item = {"launch_id": transcript.path.stem, "agent_mode": "continuous"}
    status = {"serving_backend": "dfc-skill-server", "runtime_dir": str(transcript.path.parents[2]),
              "current": item}
    polls = []
    monkeypatch.setattr(cap.skill_panel, "inspector_server", lambda key: "http://localhost:28100")
    monkeypatch.setattr(cap.skill_panel, "get", lambda *args, **kwargs: (200, status))
    monkeypatch.setattr(cap.ui, "timer", lambda interval, poll: polls.append(poll))
    cap.build("server", "")
    tabs, = [element for element in client.elements.values() if isinstance(element, cap.ui.tabs)]
    tabs.set_value("run")
    poll, = polls
    asyncio.run(poll())
    bar, = [element for element in client.elements.values()
            if "cap-decision-cost" in element.classes and "cap-run" in element.parent_slot.parent.classes]
    assert bar.visible
    assert "This run <b>$0.0480</b>" in bar.content and "1 of 1 request priced" in bar.content
    assert "Codex account" in bar.content

    _request(transcript)
    status["last_run"] = status.pop("current")
    asyncio.run(poll())
    assert "Last run <b>$0.0480 · partial</b>" in bar.content and "1 of 2 requests priced" in bar.content
    status["current"] = {**item, "launch_id": "b" * 32}
    asyncio.run(poll())
    assert "Unavailable" in bar.content and "$0.0480" not in bar.content
    del status["current"], status["last_run"]
    asyncio.run(poll())
    assert "Latest local transcript" in bar.content and "$0.0480" in bar.content
    status["runtime_dir"] = "/another/runtime"
    status["current"] = item
    asyncio.run(poll())
    assert not bar.visible and not bar.content
