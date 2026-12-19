"""Exercise upstream Stirrup and the real policy client. No robot or provider."""

import asyncio
import json
import time
from unittest.mock import MagicMock

import pytest
from dfc_policy_client import session
from dfc_stirrup import cli
from stirrup import AssistantMessage, ToolCall


class Model:
    context_window_tokens = 200000
    model_slug = "scripted"

    def __init__(self, *turns):
        self.turns = iter(turns)
        self.calls = []

    async def generate(self, messages, tools):
        self.calls.append((list(messages), set(tools)))
        return AssistantMessage(blocks=next(self.turns))


def call(tool, **args):
    return ToolCall(name=tool, arguments=json.dumps(args))


def offer():
    return {
        "type": "decision",
        "id": "first",
        "run_id": "test",
        "mode": "continuous",
        "choices": ["hold", "pick"],
        "tools": ["check", "inspect", "design", "docs", "compose", "replay", "remember", "run"],
        "images": {"camera": "PRIVATE"},
        "context": {"task": "test", "memories": ["SECRET"]},
        "question": "Select",
        "timeout_s": 5,
        "deadline_ns": time.monotonic_ns() + 5_000_000_000,
    }


PROMPT = "Dashboard instructions.\n"


@pytest.fixture
def prompt_path(tmp_path):
    path = tmp_path / "system_prompt.txt"
    path.write_text(PROMPT)
    path.chmod(0o600)
    return path


def test_socket_and_stock_loop(monkeypatch, prompt_path):
    model = Model(
        [call("inspect", code="robot.q('right')")],
        [call("design", name="lift", source="def run(robot): pass")],
        [call("choose", choice=["pick", "lift"])],
    )
    monkeypatch.setattr(cli, "_client", lambda args: model)
    ws = MagicMock()
    connect = MagicMock(return_value=ws)
    monkeypatch.setattr(session, "unix_connect", connect)
    inbox = [offer()]

    def sent(text):
        row = json.loads(text)
        if row["type"] == "tool":
            result = {"image": "HIDDEN", "output": "readings"}
            if row["name"] == "design":
                result = {"ok": True, "name": "lift", "revision": 1, "summary": "", "digest": "abc"}
            inbox.append(
                {
                    "type": "tool_result",
                    "id": "first",
                    "run_id": "test",
                    "call_id": row["call_id"],
                    "result": result,
                }
            )
        else:
            inbox.append({"type": "end", "run_id": "test", "reason": "finished"})

    ws.send.side_effect = sent
    ws.recv.side_effect = lambda timeout: json.dumps(inbox.pop(0))
    assert (
        cli.main(
            [
                "--model",
                "openai:fake",
                "--context-tokens",
                "200000",
                "--launch-id",
                "test",
                "--socket",
                str(prompt_path.parent / "fake.sock"),
            ]
        )
        == 0
    )
    assert connect.call_args.kwargs["additional_headers"]["X-DFC-Launch-Id"] == "test"
    rows = [json.loads(item.args[0]) for item in ws.send.call_args_list]
    assert [r.get("name", r["type"]) for r in rows] == ["inspect", "design", "choice"]
    assert rows[-1]["choice"] == ["pick", "lift"]
    assert all(t == {"inspect", "design", "docs", "check", "choose"} for _, t in model.calls)
    for messages, _ in model.calls:
        assert [m.content for m in messages if m.role == "system"] == [PROMPT]
    assert "readings" in str(model.calls)
    outputs = [m.content for m in model.calls[-1][0] if m.role == "tool"]
    assert len(outputs) == 2 and all(isinstance(content, str) for content in outputs)
    assert json.loads(outputs[0])["image_omitted"] is True
    assert not any(s in str(model.calls) for s in ["SECRET", "HIDDEN", "PRIVATE"])


@pytest.mark.parametrize(
    "args",
    [
        '{"choice":"hold","choice":"pick"}',
        '{"choice":"pick"}',
    ],
)
def test_ambiguous_finish_does_not_dispatch(args):
    request = MagicMock(data=offer())
    blocks = [ToolCall(name="choose", arguments=args)]
    if "hold" not in args:
        blocks.append(call("docs"))
        request.tool.return_value = {"ok": True}
    with pytest.raises(ValueError, match="ambiguous"):
        asyncio.run(cli.respond(request, Model(blocks), "test", system_prompt=PROMPT))
    request.respond.assert_not_called()


def test_expired_or_unavailable_choice_does_not_dispatch():
    request = MagicMock(data=offer())
    model = Model([call("choose", choice="unknown")])
    asyncio.run(cli.respond(request, model, "test", system_prompt=PROMPT, turns=1))
    request.discard.assert_called_once()
    request.data["deadline_ns"] = 1
    with pytest.raises(TimeoutError):
        asyncio.run(cli.respond(request, model, "test", system_prompt=PROMPT))
    request.respond.assert_not_called()


def test_openai_client_uses_native_responses(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    client = cli._client(MagicMock(model="openai:example", context_tokens=128000))
    assert client.model_slug == "example"


def test_unix_socket_offer_and_end(tmp_path, monkeypatch, prompt_path):
    """Real websocket handshake, with a disposable socket and scripted replies."""
    from threading import Thread

    from websockets.sync.server import unix_serve

    path = str(tmp_path / "agent.sock")
    model = Model([call("simulate", choice="pick")], [call("choose", choice="hold")])
    monkeypatch.setattr(cli, "_client", lambda args: model)
    frames = []

    def serve(ws):
        frames.append(ws.request.headers["X-DFC-Launch-Id"])
        ws.send(json.dumps({**offer(), "tools": ["simulate"]}))
        tool = json.loads(ws.recv(timeout=3))
        frames.append(tool["name"])
        ws.send(
            json.dumps(
                {
                    "type": "tool_result",
                    "id": "first",
                    "run_id": "test",
                    "call_id": tool["call_id"],
                    "result": {"ok": True},
                }
            )
        )
        frames.append(json.loads(ws.recv(timeout=3))["choice"])
        ws.send(json.dumps({"type": "end", "run_id": "test", "reason": "done"}))

    with unix_serve(serve, path) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            assert (
                cli.main(
                    [
                        "--socket",
                        path,
                        "--launch-id",
                        "test",
                        "--model",
                        "openai:demo",
                        "--context-tokens",
                        "200000",
                    ]
                )
                == 0
            )
        finally:
            server.shutdown()
            worker.join(timeout=3)
    assert frames == ["test", "simulate", "hold"]


def test_trace_is_structural_and_exclusive(tmp_path):
    path = tmp_path / "test.atif.jsonl"
    request = MagicMock(data=offer())
    request.tool.return_value = {"output": "PRIVATE"}
    model = Model([call("inspect", code="PRIVATE")], [call("choose", choice="hold")])
    with cli.Trace(path, "test", "test-model") as trace:
        asyncio.run(cli.respond(request, model, "test", system_prompt=PROMPT, trace=trace))
    text = path.read_text()
    rows = [json.loads(line) for line in text.splitlines()]
    assert "PRIVATE" not in text
    assert rows[-1]["step"]["actions"][0]["arguments"] == {"choice": "hold"}
    assert rows[-2]["step"]["actions"][0]["name"] == "inspect"
    with pytest.raises(FileExistsError), cli.Trace(path, "test", "test-model"):
        pass


def test_openai_receives_checkpoint_images_but_only_text_tool_outputs():
    request = MagicMock(data=offer())
    pixel = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    request.data["images"]["camera"] = pixel
    request.tool.return_value = {"output": "result", "image": "HIDDEN"}
    client = Model([call("inspect", code="1")], [call("choose", choice="hold")])
    asyncio.run(cli.respond(request, client, "stirrup:openai:fake", system_prompt=PROMPT, images=True))
    history, offered = client.calls[-1]
    assert "replay" not in offered
    prompt = next(m for m in history if m.role == "user")
    assert isinstance(prompt.content[-1], cli.ImageContentBlock)
    assert "HIDDEN" not in str(history)
    result = next(m for m in history if m.role == "tool")
    assert json.loads(result.content) == {"output": "result", "image_omitted": True}


def test_declaration_fields_are_optional_and_forwarded():
    declaration = {"inputs": {}, "outputs": {}, "parameters": {}, "preconditions": []}
    assert cli.Design(name="scan", steps=["look"], declaration=declaration).model_dump(
        exclude_none=True)["declaration"] == declaration
    assert "declaration" in cli.Design.model_json_schema()["properties"]
    assert cli.TOOLS["check_wiring"] is cli.CheckWiring
