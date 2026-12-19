"""Use the real session protocol with in-memory provider and socket transports."""

from __future__ import annotations

import io
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock
from urllib.parse import unquote

import pytest

from dfc_agent import attach, cli
from dfc_agent.model import ModelError
from dfc_policy_client import session


pytestmark = pytest.mark.usefixtures("dashboard_prompt")


def decision(**overrides):
    return {"type": "decision", "id": "d1", "run_id": "run-17", "question": "What next?",
            "choices": ["look", "stop"], "context": {"last": "missed"},
            "images": {"front": "anBlZw=="}, "timeout_s": 10, **overrides}


@pytest.fixture
def socket(monkeypatch):
    ws = MagicMock()
    ws.recv.side_effect = [json.dumps(decision()), '{"type":"end","reason":"finished"}']
    monkeypatch.setattr(session, "unix_connect", MagicMock(return_value=ws))
    return ws


@pytest.mark.parametrize("send_images", [True, False])
@pytest.mark.parametrize("alias,spec", [
    ("opus", "anthropic:claude-opus-5-5"),
    (None, "anthropic:claude-fable-5-2"), ("fable", "anthropic:claude-fable-5-2"),
    (None, "openai:gpt-6.2-astra"), ("astra", "openai:gpt-6.2-astra"),
    ("astra6", "openai:gpt-6-astra"), ("astra63", "openai:gpt-6.3-astra"),
])
def test_decision_adapters(monkeypatch, socket, alias, spec, send_images, dashboard_prompt):
    provider, model = spec.split(":")
    klass = MagicMock()
    client = klass.return_value
    reply = '{"choice":"look"}'
    if provider == "anthropic":
        monkeypatch.setitem(sys.modules, provider, SimpleNamespace(Anthropic=klass))
        create = client.messages.create
        create.return_value = SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="thinking"),
                                             SimpleNamespace(type="text", text=reply)])
    else:
        monkeypatch.setitem(sys.modules, provider, SimpleNamespace(OpenAI=klass))
        create = client.responses.create
        create.return_value = SimpleNamespace(status="completed", output_text=reply)
    argv = ["attach"]
    if alias:
        monkeypatch.setenv(provider.upper() + "_API_KEY", "fake-key")
        argv.extend(["--agent", alias])
    else:
        argv.extend(["--model", spec])
    if send_images:
        argv.append("--send-images")
    assert cli.main(argv) == 0
    headers = session.unix_connect.call_args.kwargs["additional_headers"]
    assert unquote(headers["X-DFC-Agent-Model"]) == spec
    persistent = spec in attach.PERSISTENT_MODELS
    assert headers.get("X-DFC-Agent-Memories") == ("1" if persistent else None)
    assert headers.get("X-DFC-Agent-Replay") == ("1" if persistent and send_images else None)
    klass.assert_called_once_with(max_retries=0, **({"api_key": "fake-key"} if alias else {}))
    create.assert_called_once()
    args = create.call_args.kwargs
    assert args["model"] == model
    assert args["system" if provider == "anthropic" else "instructions"] == dashboard_prompt.read_text()
    assert 0 < args["timeout"] <= 10
    if provider == "anthropic":
        content = args["messages"][0]["content"]
        fmt = args["output_config"]["format"]
        if send_images:
            assert content[1]["source"]["data"] == "anBlZw=="
    else:
        content = args["input"][0]["content"]
        fmt = args["text"]["format"]
        assert args["store"] is False and fmt["strict"] is True
        if send_images:
            assert content[1]["image_url"] == "data:image/jpeg;base64,anBlZw=="
    assert "anBlZw==" not in str(args) or send_images
    assert len(content) == 1 + int(send_images)
    assert "missed" in content[0]["text"]
    assert fmt["schema"]["properties"]["choice"]["enum"] == ["look", "stop"]
    socket.send.assert_called_once()
    assert json.loads(socket.send.call_args.args[0]) == {
        "type": "choice", "id": "d1", "choice": "look", "model": spec}
    socket.close.assert_called_once()


@pytest.mark.parametrize("problem", ["missing", "blank", "link", "public", "nul"])
def test_no_model_or_attachment_without_dashboard_prompt(dashboard_prompt, problem, socket, monkeypatch, capsys):
    path = dashboard_prompt
    if problem == "missing":
        path.unlink()
    elif problem == "link":
        path.symlink_to(path.rename(path.with_suffix(".other")))
    elif problem == "public":
        path.chmod(0o644)
    else:
        path.write_text(" " if problem == "blank" else "invalid\0text")
    sdk = MagicMock()
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=sdk))
    assert cli.main(["attach", "--model", "openai:test"]) == 2
    assert "prompt" in capsys.readouterr().err
    sdk.assert_not_called()
    session.unix_connect.assert_not_called()


def test_continuous_prompt_contains_only_task_choices_skills_and_last_result():
    context = {"task": "Restore the tower", "skill": None, "reason": "Waiting",
               "options": {"reset": {"summary": "Build a tower", "arguments": {"layers": 7}}},
               "q": {"right": [1.0]}, "target": {"right": [1.1]}}
    data = decision(mode="continuous", question="Select a skill or hold if unsure",
                    choices=["hold", "reset"], context=context)
    backend = MagicMock(return_value='{"choice":"reset"}')
    expected = {"task": context["task"], "choices": ["hold", "reset"], "skills": context["options"]}
    assert attach._choose(backend, data, False) == "reset"
    assert json.loads(backend.call_args.args[0]) == expected

    context.update(skill="reset", reason="invalid_observation — table offset")
    backend.return_value = '{"choice":"hold"}'
    assert attach._choose(backend, data, False) == "hold"
    assert json.loads(backend.call_args.args[0]) == {
        **expected, "last_skill": "reset", "result": context["reason"],
    }


def test_human_is_default_without_a_prompt(monkeypatch, socket, dashboard_prompt):
    dashboard_prompt.unlink()
    monkeypatch.setattr(sys, "stdin", io.StringIO("stop\n"))
    monkeypatch.setattr(attach.select, "select", lambda *args: ([sys.stdin], [], []))
    assert cli.main(["attach"]) == 0
    assert json.loads(socket.send.call_args.args[0]) == {
        "type": "choice", "id": "d1", "choice": "stop", "model": "human"}


def test_notify_is_acknowledged_without_a_model_call(monkeypatch, socket):
    socket.recv.side_effect = [json.dumps(decision(notify=True, choices=["ack"], shadow=True)),
                               '{"type":"end","reason":"finished"}']
    klass = MagicMock()
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=klass))
    assert cli.main(["attach", "--model", "openai:test"]) == 0
    klass.return_value.responses.create.assert_not_called()
    assert json.loads(socket.send.call_args.args[0])["choice"] == "ack"


def test_timeout_leaves_host_in_control_and_keeps_agent_attached(monkeypatch, socket):
    socket.recv.side_effect = [json.dumps(decision(deadline_ns=1)),
                               json.dumps(decision(id="next")), '{"type":"end","reason":"finished"}']
    monkeypatch.setattr(sys, "stdin", io.StringIO("stop\n"))
    monkeypatch.setattr(attach.select, "select", lambda *args: ([sys.stdin], [], []))
    assert cli.main(["attach"]) == 0
    socket.send.assert_called_once()
    assert json.loads(socket.send.call_args.args[0])["id"] == "next"
    socket.close.assert_called_once()


@pytest.mark.parametrize("response", [
    "look", None, "{}", '{"choice":"push"}', '{"choice":"look","joints":[0]}',
    '{"choice":"look","choice":"stop"}',
])
def test_no_implicit_selection(response):
    with pytest.raises(ModelError):
        attach._choose(lambda *args: response, decision(), False)


def test_reject_late_decision(monkeypatch):
    now = 1000
    monkeypatch.setattr(attach.time, "monotonic_ns", lambda: now)
    backend = MagicMock(return_value='{"choice":"look"}')
    with pytest.raises(TimeoutError):
        attach._choose(backend, decision(deadline_ns=999), False)
    backend.assert_not_called()

    def slow(text, images, schema, timeout):
        nonlocal now
        assert timeout == pytest.approx(1.0)
        now += 1_000_000_000
        return '{"choice":"look"}'

    with pytest.raises(TimeoutError):
        attach._choose(slow, decision(deadline_ns=now + 1_000_000_000), False)


def test_service_error_ends_session_without_retry_or_credentials(monkeypatch, socket, capsys):
    klass = MagicMock()
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=klass))
    call = klass.return_value.responses.create
    call.side_effect = RuntimeError("secret request body")
    assert cli.main(["attach", "--model", "openai:test"]) == 2
    call.assert_called_once()
    assert "secret" not in capsys.readouterr().err
    socket.send.assert_not_called()
    socket.close.assert_called_once()


def test_bad_backend_refused_before_attach(socket):
    assert cli.main(["attach", "--model", "unknown"]) == 2
    session.unix_connect.assert_not_called()


def test_fable_uses_runtime_socket_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    monkeypatch.setitem(sys.modules, "anthropic", MagicMock())
    connect = MagicMock()
    monkeypatch.setattr(session.Session, "attach", connect)
    assert cli.main(["attach", "--agent", "fable"]) == 0
    connect.assert_called_once_with(tmp_path / "agent/agent.sock", model="anthropic:claude-fable-5-2")


def test_custom_agent_attaches_to_one_launch(tmp_path, monkeypatch, capsys):
    registry = tmp_path / "agents.yaml"
    registry.write_text("agents:\n  lab: {provider: openai, model: lab-v1, api_key_env: LAB_KEY}")
    monkeypatch.setenv("LAB_KEY", "lab-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "wrong-account")
    klass, connect = MagicMock(), MagicMock()
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=klass))
    monkeypatch.setattr(session.Session, "attach", connect)
    assert cli.main(["attach", "--agent", "lab",
                     "--registry", str(registry), "--launch-id", "launch-123"]) == 0
    klass.assert_called_once_with(max_retries=0, api_key="lab-secret")
    connect.assert_called_once_with(tmp_path / "agent/agent.sock", model="openai:lab-v1", launch_id="launch-123")
    assert "lab-secret" not in str(capsys.readouterr())


def test_packaged_astra_private_key_is_scoped_and_never_redirected(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.invalid")
    sdk = MagicMock()
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=sdk))
    monkeypatch.setattr(session.Session, "attach", MagicMock())
    key = tmp_path / ".config/dfc/openai.key"
    key.parent.mkdir(parents=True, mode=0o700)
    key.write_text("test-secret\n")
    key.chmod(0o600)
    assert cli.main(["attach", "--agent", "astra63"]) == 0
    sdk.assert_called_once_with(api_key="test-secret", base_url="https://api.openai.com/v1", max_retries=0)
    sdk.reset_mock()
    registry = tmp_path / "custom.yaml"
    registry.write_text("agents:\n  astra63: {provider: openai, model: gpt-6.3-astra, api_key_env: OPENAI_API_KEY}")
    assert cli.main(["attach", "--agent", "astra63", "--registry", str(registry)]) == 2
    key.chmod(0o644)
    assert cli.main(["attach", "--agent", "astra63"]) == 2
    sdk.assert_not_called()
    monkeypatch.setenv("OPENAI_API_KEY", "explicit")
    assert cli.main(["attach", "--agent", "astra63"]) == 0
    sdk.assert_called_once_with(api_key="explicit", max_retries=0)


@pytest.mark.parametrize("value", [None, "  "])
def test_alias_requires_its_own_credential_before_attach(tmp_path, monkeypatch, socket, capsys, value):
    registry = tmp_path / "agents.yaml"
    registry.write_text("agents:\n  lab: {provider: openai, model: lab-v1, api_key_env: LAB_KEY}")
    monkeypatch.setenv("OPENAI_API_KEY", "wrong-account")
    if value is None:
        monkeypatch.delenv("LAB_KEY", raising=False)
    else:
        monkeypatch.setenv("LAB_KEY", value)
    assert cli.main(["attach", "--agent", "lab",
                     "--registry", str(registry)]) == 2
    assert "missing LAB_KEY" in capsys.readouterr().err
    session.unix_connect.assert_not_called()


@pytest.mark.parametrize("document", [
    "agents:\n  lab: [sk-secret",
    "agents:\n  lab: !!int sk-secret",
    "agents:\n  lab: {provider: custom, model: lab-v1, api_key_env: LAB_KEY}",
    "agents:\n  lab: {provider: openai, model: '', api_key_env: LAB_KEY}",
    "agents:\n  lab: {provider: openai, model: lab-v1, api_key_env: sk-secret}",
    "agents:\n  lab: {provider: openai, model: lab-v1, api_key: sk-secret}",
    "agents:\n  lab: {provider: openai, model: lab-v1, api_key_env: LAB_KEY, api_key: sk-secret}",
    "agents:\n  lab: {}\n  lab: {provider: openai, model: lab-v1, api_key_env: LAB_KEY}",
    "agents:\n  other: {provider: openai, model: lab-v1, api_key_env: LAB_KEY}",
])
def test_invalid_registry_or_unknown_alias_never_attaches(tmp_path, socket, capsys, document):
    registry = tmp_path / "agents.yaml"
    registry.write_text(document)
    assert cli.main(["attach", "--agent", "lab",
                     "--registry", str(registry)]) == 2
    assert "sk-secret" not in str(capsys.readouterr())
    session.unix_connect.assert_not_called()


@pytest.mark.parametrize("flags", [["--agent", "fable", "--model", "human"], ["--registry", "x"]])
def test_invalid_registry_arguments(socket, flags):
    with pytest.raises(SystemExit) as exc:
        cli.main(["attach", *flags])
    assert exc.value.code == 2
    session.unix_connect.assert_not_called()
