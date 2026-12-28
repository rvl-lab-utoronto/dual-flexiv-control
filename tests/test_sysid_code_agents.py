"""Exercise both coding CLI protocols with fake executables on a private PATH."""

import json
import sys
import tomllib
from pathlib import Path

import pytest

from dual_flexiv_control.real2sim.sysid import code_agents

SERVER = ["/test/a path/python", "-I", "/test/mcp.py", 'arg with "quotes"']
STUB = """
import json, os, subprocess, sys, time
from pathlib import Path
exe = Path(sys.argv[0])
text = sys.stdin.read()
cwd = Path.cwd()
assert not list(cwd.iterdir())
assert os.getpid() == os.getpgrp()
exe.with_suffix(".log").write_text(json.dumps([sys.argv[1:], text, str(cwd)]))
if text == "timeout":
    child = '''
import sys, time, signal
from pathlib import Path
def stop(*args):
    Path(sys.argv[1]).write_text("stopped")
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
time.sleep(6)
'''
    subprocess.Popen([sys.executable, "-c", child, str(exe.with_suffix(".child"))])
    time.sleep(6)
if text == "error":
    print("private error and data", file=sys.stderr)
    print("private data")
    sys.exit(1)
if exe.name == "codex":
    print("model: gpt-test", file=sys.stderr)
    print("private log", file=sys.stderr)
    if "--json" in sys.argv:
        print("not JSON")
        print(json.dumps({"type": "item.started", "item": {"type": "agent_message", "text": "draft"}}))
        for kind, message in [("agent_message", "Checking"), ("mcp_tool_call", "x"*150000),
                              ("reasoning", "Compared frames"), ("raw_reasoning", "private"), ("agent_message", "Done")]:
            print(json.dumps({"type": "item.completed", "item": {
                "type": kind, "text": message, "encrypted_content": "private"}}), end="" if message=="Done" else chr(10))
    else:
        print("summary" if text != "long" else "x" * 9000)
else:
    if "stream-json" in sys.argv:
        exe.with_suffix(".wait").write_text(os.environ["MCP_TOOL_TIMEOUT"])
        for part in ({"type": "thinking", "thinking": "private"}, {"type": "text", "text": "Checking"},
                     {"type": "tool_use", "input": {"x": "private"}}):
            print(json.dumps({"type": "assistant", "message": {"content": [part]}}))
        print(json.dumps({"type": "user", "message": {"content": "private"}}))
    print(json.dumps({"type": "result", "subtype": "error_max_budget_usd" if text == "budget" else "success",
        "total_cost_usd": 0.48, "modelUsage": {"claude-fable-5-2": {}, "private": {}},
        "result": "summary", "private": "private credentials"}))
"""


@pytest.fixture(autouse=True)
def cli(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    for executable in ("codex", "claude"):
        path = tmp_path / executable
        path.write_text(f"#!{sys.executable}\n{STUB}")
        path.chmod(0o700)


def _arguments(tmp_path, executable):
    args, prompt, cwd = json.loads((tmp_path / (executable + ".log")).read_text())
    assert not Path(cwd).exists()
    assert prompt == "private brief" and prompt not in " ".join(args)
    assert not any("dangerously" in value for value in args)
    return args


def test_codex_uses_one_required_server_and_no_builtin_shell(tmp_path):
    result = code_agents.drive("codex", "private brief", SERVER, model="gpt-test")
    assert result == {"summary": "summary", "usage": {"models": ["gpt-test"]}}
    args = _arguments(tmp_path, "codex")
    assert args[0] == "exec" and args[-1] == "-"
    assert args[args.index("--model") + 1] == "gpt-test"
    assert {"--ephemeral", "--ignore-user-config", "--strict-config"} <= set(args)
    disabled = {args[i + 1] for i, flag in enumerate(args) if flag == "--disable"}
    assert {"shell_tool", "apps", "plugins", "browser_use", "hooks", "multi_agent"} <= disabled
    settings = tomllib.loads("\n".join(args[i + 1] for i, flag in enumerate(args) if flag == "-c"))
    assert settings["web_search"] == "disabled" and settings["project_doc_max_bytes"] == 0
    assert settings["permissions"]["sysid"]["filesystem"] == {":root": "none"}
    assert settings["permissions"]["sysid"]["network"]["enabled"] is False
    assert list(settings["mcp_servers"]) == ["sysid"]
    mcp = settings["mcp_servers"]["sysid"]
    assert mcp["required"] and [mcp["command"], *mcp["args"]] == SERVER
    assert set(mcp["enabled_tools"]) == {"read_source", "edit_source", "status", "replay", "run_experiment"}


def test_review_stream_collects_only_completed_public_text(tmp_path):
    events = []
    result = code_agents.drive("codex", "private brief", SERVER,
                               review_tools=[{"name": "finish_review"}], on_event=events.append)
    assert result["summary"] == "Done"
    assert events == [{"type": "agent_message", "text": "Checking"},
                      {"type": "reasoning", "text": "Compared frames"},
                      {"type": "agent_message", "text": "Done"}]
    assert "--json" in _arguments(tmp_path, "codex")


def test_fable_uses_only_explicit_mcp_tools(tmp_path):
    result = code_agents.drive("fable", "private brief", SERVER, budget_usd=0.75)
    assert result == {"summary": "summary", "usage": {"models": ["claude-fable-5-2"], "cost_usd": 0.48}}
    args = _arguments(tmp_path, "claude")
    assert args[0] == "-p"
    assert {"--no-session-persistence", "--restricted", "--bare", "--strict-mcp-config"} <= set(args)
    assert args[args.index("--model") + 1] == "claude-fable-5-2"
    assert args[args.index("--max-budget-usd") + 1] == "0.75"
    assert args[args.index("--permission-mode") + 1] == "dontAsk"
    assert args[args.index("--tools") + 1] == ""
    mcp = json.loads(args[args.index("--mcp-config") + 1])["mcpServers"]
    assert mcp == {"sysid": {"type": "stdio", "command": SERVER[0], "args": SERVER[1:]}}
    allowed = args[args.index("--allowed-tools") + 1:args.index("--strict-mcp-config")]
    assert set(allowed) == {"mcp__sysid__" + name for name in code_agents.TOOLS}


def test_a_fable_role_with_its_own_tools_streams_only_what_it_says(tmp_path):
    events = []
    result = code_agents.drive("fable", "private brief", SERVER, review_tools=[{"name": "finish"}], on_event=events.append,
                               instruction="Work.", budget_usd=2., timeout_s=100)
    assert result == {"summary": "summary", "usage": {"models": ["claude-fable-5-2"], "cost_usd": 0.48}}
    assert events == [{"type": "agent_message", "text": "Checking"}]
    args = _arguments(tmp_path, "claude")
    assert args[args.index("--allowed-tools") + 1:args.index("--strict-mcp-config")] == ["mcp__sysid__finish"]
    assert "--verbose" in args and (tmp_path / "claude.wait").read_text() == "100000"
    with pytest.raises(code_agents.AgentError, match="budget"):
        code_agents.drive("fable", "budget", SERVER, review_tools=[{"name": "finish"}], on_event=events.append)


def test_untrusted_outputs(tmp_path):
    assert len(code_agents.drive("codex", "long", SERVER)["summary"]) == 4096
    for name in ("codex", "fable"):
        with pytest.raises(RuntimeError) as exc:
            code_agents.drive(name, "error", SERVER)
        assert "private" not in str(exc.value)
    with pytest.raises(code_agents.AgentError, match="budget") as exc:
        code_agents.drive("fable", "budget", SERVER)
    assert exc.value.usage["cost_usd"] == 0.48


def test_timeout_terminates_the_stdio_child(tmp_path):
    with pytest.raises(RuntimeError, match="timed out"):
        code_agents.drive("codex", "timeout", SERVER, timeout_s=1)
    assert (tmp_path / "codex.child").read_text() == "stopped"


@pytest.mark.parametrize("changes", [
    {"agent": "bad"}, {"model": "--version"}, {"agent": "fable", "model": "opus"}, {"prompt": ""},
    {"server": []}, {"server": ["relative"]}, {"server": ["/local", None]},
    {"timeout_s": 0}, {"timeout_s": True}, {"budget_usd": 0}, {"budget_usd": float("nan")},
])
def test_invalid_configuration_never_starts_cli(changes, tmp_path):
    with pytest.raises(ValueError):
        code_agents.drive(**{"agent": "codex", "prompt": "test", "server": SERVER, **changes})
    assert not list(tmp_path.glob("*.log"))
