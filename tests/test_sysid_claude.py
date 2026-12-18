"""No Claude installation, network access or credentials required."""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from dual_flexiv_control.real2sim.sysid import claude


@pytest.fixture(autouse=True)
def run(monkeypatch):
    stub = Mock(return_value=subprocess.CompletedProcess(
        [], 0, '{"subtype":"success","structured_output":{"k":1.1}}', ""
    ))
    monkeypatch.setattr(claude.subprocess, "run", stub)
    return stub


def test_headless_proposal(run):
    context = {"task": "private task", "instructions": "use previous scores"}
    schema = {"type": "object", "properties": {"k": {"type": "number"}}}
    assert claude.propose(context, schema, model="sonnet", budget_usd=0.25, timeout_s=7) == {"k": 1.1}
    (command,), options = run.call_args
    assert command[:2] == ["claude", "-p"]
    assert not options.get("shell")
    assert not Path(options["cwd"]).exists()
    assert options["timeout"] == 7 and options["capture_output"]
    assert json.loads(options["input"]) == context
    assert context["task"] not in " ".join(command)
    assert {"--restricted", "--safe-mode", "--no-session-persistence",
            "--strict-mcp-config", "--disable-slash-commands"} <= set(command)
    assert "--bare" not in command
    assert command[command.index("--tools") + 1] == ""
    assert command[command.index("--output-format") + 1] == "json"
    assert json.loads(command[command.index("--json-schema") + 1]) == schema
    assert command[command.index("--max-budget-usd") + 1] == "0.25"
    assert command[command.index("--model") + 1] == "sonnet"


@pytest.mark.parametrize("kwargs", [
    {"budget_usd": 0}, {"budget_usd": float("inf")}, {"timeout_s": -1},
    {"model": "--version"}, {"context": {"bad": float("nan")}},
])
def test_invalid_request_never_launches(run, kwargs):
    with pytest.raises(RuntimeError):
        claude.propose(**{"context": {}, "schema": {}, **kwargs})
    run.assert_not_called()


@pytest.mark.parametrize(("status", "stdout", "message"), [
    (1, "private details", "authentication"),
    (0, '{"is_error":true,"result":"private details"}', "authentication"),
    (1, '{"subtype":"error_max_budget_usd"}', "budget"),
    (0, "private details", "JSON"),
    (0, '{"result":"private details"}', "structured_output"),
    (0, '{"structured_output":[]}', "structured_output"),
    (0, '{"structured_output":{"k":1e500}}', "non-finite"),
])
def test_rejects_bad_responses_without_echoing_output(run, status, stdout, message):
    run.return_value = subprocess.CompletedProcess([], status, stdout, "private details")
    with pytest.raises(RuntimeError, match=message) as exc:
        claude.propose({}, {})
    assert "private" not in str(exc.value)


@pytest.mark.parametrize(("failure", "message"), [
    (FileNotFoundError("private details"), "PATH"),
    (subprocess.TimeoutExpired("private details", 90), "timed out"),
])
def test_launch_errors(run, failure, message):
    run.side_effect = failure
    with pytest.raises(RuntimeError, match=message) as exc:
        claude.propose({}, {})
    assert "private" not in str(exc.value)
    assert "--model" not in run.call_args.args[0]
    assert run.call_args.kwargs["timeout"] == 90
