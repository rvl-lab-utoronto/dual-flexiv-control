"""Codex CLI protocol tests with no model requests or account access."""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from dual_flexiv_control.real2sim.sysid import codex


@pytest.fixture(autouse=True)
def run(monkeypatch):
    stub = Mock()
    monkeypatch.setattr(codex.subprocess, "run", stub)
    return stub


def test_ephemeral_structured_proposal(run):
    schema = {
        "type": "object", "additionalProperties": False, "required": ["source"],
        "properties": {"source": {"type": "string"}},
    }
    context = {"task": "private task", "scores": [1.0]}
    result = {"source": "feature_0 = x"}

    def write_message(command, **options):
        directory = Path(options["cwd"])
        spec = Path(command[command.index("--output-schema") + 1])
        answer = Path(command[command.index("--output-last-message") + 1])
        assert spec.parent == directory == answer.parent
        assert list(directory.iterdir()) == [spec]
        assert json.loads(spec.read_text()) == schema
        answer.write_text(json.dumps(result))
        return subprocess.CompletedProcess(command, 0, "private logs", "model: gpt-5.5\nprivate")

    run.side_effect = write_message
    usage = {}
    assert codex.propose(context, schema, model="example-model", timeout_s=12, usage=usage) == result
    assert usage == {"models": ["gpt-5.5"]}
    (command,), options = run.call_args
    assert command[:2] == ["codex", "exec"]
    assert command[-1] == "-" and json.loads(options["input"]) == context
    assert context["task"] not in " ".join(command)
    assert {"--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
            "--strict-config"} <= set(command)
    assert command[command.index("--model") + 1] == "example-model"
    assert not options.get("shell") and options["timeout"] == 12
    assert options["stdout"] == subprocess.DEVNULL and options["stderr"] == subprocess.PIPE
    assert not Path(options["cwd"]).exists()
    disabled = {command[i + 1] for i, flag in enumerate(command) if flag == "--disable"}
    assert {"shell_tool", "apps", "browser_use", "computer_use", "plugins", "view_image",
            "multi_agent", "hooks"} <= disabled
    config = {command[i + 1] for i, flag in enumerate(command) if flag == "-c"}
    assert {
        'web_search="disabled"', 'approval_policy="never"', "mcp_servers={}",
        'default_permissions="sysid"', 'permissions.sysid.filesystem={":root"="none"}',
        "permissions.sysid.network.enabled=false",
    } <= config
    assert any(c.startswith('developer_instructions="Design one simulator candidate') for c in config)


@pytest.mark.parametrize("kwargs", [
    {"model": "--bad"}, {"timeout_s": 0}, {"timeout_s": True},
    {"schema": {"bad": float("inf")}}, {"context": {"bad": float("nan")}},
])
def test_invalid_input_never_launches(run, kwargs):
    with pytest.raises(RuntimeError):
        codex.propose(**{"context": {}, "schema": {}, **kwargs})
    run.assert_not_called()


@pytest.mark.parametrize(("status", "message", "error"), [
    (1, b'{"result":"private"}', "authentication"),
    (0, None, "final message"),
    (0, b"private", "JSON"),
    (0, b"\xff", "JSON"),
    (0, b"[]", "object"),
    (0, b"{}", "object"),
    (0, b'{"private":1e500}', "non-finite"),
])
def test_bad_result_is_sanitized(run, status, message, error):
    def write_message(command, **_options):
        if message is not None:
            Path(command[command.index("--output-last-message") + 1]).write_bytes(message)
        return subprocess.CompletedProcess(command, status, "private", "private")

    run.side_effect = write_message
    with pytest.raises(RuntimeError, match=error) as exc:
        codex.propose({}, {})
    assert "private" not in str(exc.value)
    assert not Path(run.call_args.kwargs["cwd"]).exists()


@pytest.mark.parametrize(("failure", "message"), [
    (FileNotFoundError("private"), "PATH"),
    (subprocess.TimeoutExpired("private", 90), "timed out"),
])
def test_launch_errors(run, failure, message):
    run.side_effect = failure
    with pytest.raises(RuntimeError, match=message) as exc:
        codex.propose({}, {})
    assert "private" not in str(exc.value)
    assert "--model" not in run.call_args.args[0]
    assert not Path(run.call_args.kwargs["cwd"]).exists()


@pytest.mark.parametrize(("detail", "category"), [
    ("unexpected status 401 Unauthorized", "authentication"),
    ("429 Too Many Requests", "rate limit"),
    ("Invalid schema for response_format", "output schema"),
    ("unknown feature", "configuration"),
    ("error sending request for url", "network"),
])
def test_error_classification_without_raw_logs(run, detail, category):
    stderr = f"model: gpt-private/secret\nERROR: {detail} private data"
    run.return_value = subprocess.CompletedProcess([], 1, "", stderr)
    usage = {}
    with pytest.raises(RuntimeError, match=category) as exc:
        codex.propose({}, {}, usage=usage)
    assert "private" not in str(exc.value)
    assert usage == {}
