"""Use the real coding CLI transport with a local deterministic model stand-in."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import time
import tomllib
from types import SimpleNamespace

import msgpack
import pytest

from dfc_skill_server import simulation_coder as coder
from dfc_skill_server.simulation_service import available_coders
from dfc_skill_server.simulation_store import SimulationStore
from test_isolated import episode  # noqa: F401


def _model(command, prompt, timeout_s):
    # Replace only the paid CLI. Run its actual stdio MCP command and inspect all replies.
    if command[0] == "codex":
        spec = tomllib.loads(next(x for x in command if x.startswith("mcp_servers=")))["mcp_servers"]["sysid"]
    else:
        assert command[0] == "claude"
        spec = json.loads(command[command.index("--mcp-config") + 1])["mcpServers"]["sysid"]
    with subprocess.Popen([spec["command"], *spec["args"]], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as transport:
        def rpc(method, **params):
            print(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}),
                  file=transport.stdin, flush=True)
            return json.loads(transport.stdout.readline())["result"]

        def call(name, **arguments):
            value = rpc("tools/call", name=name, arguments=arguments)
            assert not value["isError"], value
            text = value["content"][0]["text"]
            return text if name == "read_source" else json.loads(text)

        assert "delete_file" in [t["name"] for t in rpc("tools/list")["tools"]]
        assert "simulator.py" in call("status")["files"]
        assert "def build" in call("read_source", filename="simulator.py")
        if "Follow up" in prompt:
            assert "Version one is ready" in prompt
            old, new = "project one", "project two"
        else:
            old, new = "ideal joints only", "project one"
        call("edit_source", filename="simulator.py", old=old, text=new)
        call("edit_source", filename="temp.json", text="{}")
        call("delete_file", filename="temp.json")
        data = call("run_experiment", program="result = {'ticks': sim.ticks}")
        assert data["simulation"]["experiment"]["ticks"] == 1, data
        assert call("replay")["simulation"]["model"] == new
        transport.stdin.close()
    reply = "Version one is ready" if new == "project one" else "Updated for the follow-up"
    if command[0] == "claude":
        reply = json.dumps({"result": reply})
    return 0, reply, ""


def test_two_cli_turns(monkeypatch, tmp_path):
    monkeypatch.setattr(coder.code_agents, "_invoke", _model)
    store = SimulationStore(tmp_path / "private", {"profile": "test"})
    snapshot = msgpack.packb({"check.json": json.dumps({
        "task": "test", "sides": ["right"], "rows": 1, "rate_hz": 100, "simulation": {}
    }).encode()})
    args = SimpleNamespace(runs=3, timeout_s=30, budget_usd=.1)

    def run(image, files, **kwargs):
        spec = json.loads(files["check.json"])["simulation"]
        model = "project two" if "project two" in spec["files"]["simulator.py"] else "project one"
        metrics = {"model": model}
        if "experiment" in spec:
            metrics["experiment"] = {"ticks": 1}
        return {"ok": True, "simulation": metrics}

    monkeypatch.setattr(coder, "run_frozen", run)
    for i, agent in enumerate(["codex", "fable"]):
        store.enqueue("test", agent, "Follow up" if i else "Build it", i or None,
                      None if i else "empty", snapshot)
        result = coder.process(store, store.claim((agent,)), "test", args)
        assert result["status"] == "completed", result
        assert result["revision"] == i + 1
        assert len(result["diagnostics"]["runs"]) == 2
    assert "project one" in store.get("test", 1)["files"]["simulator.py"]
    assert "project two" in store.get("test", 2)["files"]["simulator.py"]


def test_failed_replay_and_expired_lease(monkeypatch, tmp_path):
    store = SimulationStore(tmp_path / "private", {"profile": "test"})
    assert not available_coders(store.directory)["agents"]
    (store.directory / "coder.json").write_text(json.dumps(
        dict(agents=["codex"], updated=time.time() - 10, token="a" * 32)))
    assert not available_coders(store.directory)["agents"]
    store.enqueue("test", "codex", "build", None, "empty", msgpack.packb(
        {"check.json": b'{"task":"test","sides":[],"rate_hz":100,"rows":1,"simulation":{}}'}))
    monkeypatch.setattr(coder.code_agents, "drive", lambda *a, **k: {"summary": "saved"})
    monkeypatch.setattr(coder, "run_frozen", lambda *a, **k: {"ok": False, "error": "bad physics"})
    result = coder.process(store, store.claim(("codex",)), "test",
                           SimpleNamespace(runs=1, timeout_s=10, budget_usd=.1))
    assert "bad physics" in result["error"]
    assert not store.catalog()["simulations"]


@pytest.mark.skipif(not os.getenv("DFC_TEST_WORKER_IMAGE"), reason="requires local Docker")
def test_socket_to_coder_and_reopen(monkeypatch, tmp_path, episode):
    from test_design_rollout import IMAGE, QUICK_SCAN, launch

    monkeypatch.setattr(coder.code_agents, "_invoke", _model)
    with ThreadPoolExecutor(1) as pool:
        worker = pool.submit(coder.main, ["--agents", "codex", "--jobs", "1", "--image", IMAGE,
                                         "--runtime", str(tmp_path), "--wait-s", "15"])
        directory = tmp_path / "agent" / "designs"
        deadline = time.monotonic() + 20
        while not available_coders(directory)["agents"] and time.monotonic() < deadline:
            if worker.done():
                pytest.fail(str(worker.result()))
            time.sleep(.05)
        with launch(tmp_path / "agent", episode.streams, "first", preload=False) as (events, _, _):
            offer = next(events)
            assert "develop_simulation" in offer.data["tools"], offer.data["tools"]
            job = offer.tool("develop_simulation", name="demo", template="empty", agent="codex",
                             instruction="Build it", source=QUICK_SCAN, rows=1)
            assert job["ok"], job
            outcome = offer.tool("simulation_job", job_id=job["job_id"], wait_s=15)
            assert outcome["status"] == "completed", outcome
            assert outcome["revision"] == 1 and "ready" in outcome["summary"]
            assert outcome["diagnostics"]["last_replay"]["simulation"]["model"] == "project one"
            assert "demo" not in offer.data["choices"]
            assert worker.result(timeout=10) == 0
            assert "error" in offer.tool("develop_simulation", name="demo", revision=1,
                                         agent="codex", instruction="No more slots")
        with launch(tmp_path / "agent", episode.streams, "later", preload=False) as (events, _, _):
            offer = next(events)
            assert "develop_simulation" not in offer.data["tools"]
            project, = offer.data["context"]["simulations"]
            assert project["name"] == "demo" and project["revision"] == 1
            assert "files" not in project and "source" not in project
            assert offer.tool("list_simulations")["jobs"][0]["job_id"] == job["job_id"]
            record = offer.tool("inspect_simulation", name="demo", filename="simulator.py")
            assert "project one" in record["source"]
            saved = offer.tool("save_simulation", name="demo", revision=1, summary="Alternative",
                               files={"simulator.py": record["source"].replace("project one", "two")})
            assert saved["revision"] == 2
            for revision, expected in ((2, "two"), (1, "project one")):
                report = offer.tool("simulate", simulation="demo", revision=revision,
                                    source=QUICK_SCAN, rows=1)
                assert report["ok"], report
                assert report["project"]["revision"] == revision
                assert report["simulation"]["model"] == expected
                assert report["simulation"]["ticks"] == 1
