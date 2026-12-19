"""Exercise a complete review over the real MCP transport with synthetic data."""
import json
import subprocess
import tomllib
from unittest.mock import Mock

import pytest
from dfc_skill_server import reflection_codex as coder
from dfc_skill_server import (
    reflection_replay,
    reflection_streams,
    reflection_worker,
    simulation_coder,
    tool_docs,
)
from dfc_skill_server.simulation_project import template_files
from dfc_skill_server.simulation_store import SimulationStore
from test_reflection_worker import LAUNCH, recorded_run, write  # noqa: F401


def _model(command, prompt, timeout_s, *, on_event):
    assert prompt.startswith("Assess the outcome in plain language.\n\n" + coder._PROMPT)
    assert "--json" in command and 'model_reasoning_summary="detailed"' in command
    assert 'show_raw_agent_reasoning=false' in command and "Synthetic recorded task" in prompt
    on_event({"type": "reasoning", "text": "Check the recorded outcome.", "encrypted_content": "private-state"})
    on_event({"type": "raw_reasoning", "text": "private-state"})
    on_event({"type": "mcp_tool_call", "arguments": "private-state"})
    on_event({"type": "agent_message", "text": "Checking the frame. api_key=private-state"})
    assert command[:2] == ["codex", "exec"]
    assert '"task_outcome": "failure"' in prompt and "prior note" not in prompt
    assert "Use robot.planning.bimanual_path" in prompt and "hidden schema" not in prompt
    assert "indexed implementation" not in prompt
    spec = tomllib.loads(next(x for x in command if x.startswith("mcp_servers=")))["mcp_servers"]["sysid"]
    with subprocess.Popen([spec["command"], *spec["args"]], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        def rpc(method, **params):
            print(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}),
                  file=proc.stdin, flush=True)
            return json.loads(proc.stdout.readline())["result"]

        def call(tool, fail=False, **args):
            reply = rpc("tools/call", name=tool, arguments=args)
            assert reply["isError"] == fail, reply
            return reply["content"][0]

        names = {t["name"] for t in rpc("tools/list")["tools"]}
        assert names == set(spec["enabled_tools"])
        assert not names.intersection({"choose", "resume", "shell", "run", "save_lesson", "edit_source",
                                       "delete_file", "run_experiment"})
        assert "transfer" in call("status")["text"]
        call("finish_review", summary="Too early", fail=True)
        assert {"docs", "source"} <= names
        assert "robot.planning" in call("docs")["text"]
        assert "bimanual_path" in call("docs", topic="robot.planning")["text"]
        assert "indexed implementation" in call("source", topic="robot.planning.bimanual_path")["text"]
        call("source", topic="/etc/passwd", fail=True)
        call("source", topic="robot.unlisted", fail=True)
        call("docs", filename="other", fail=True)
        call("finish_review", summary="Only read the reference", fail=True)
        call("read_exchange", call_id="1")
        assert "def run" in call("read_attempt", attempt="1")["text"]
        call("finish_review", summary="Still too early", fail=True)
        call("recording")
        call("read_stream", stream="right/q")
        assert "125" in call("depth_patch", camera="cam/static/depth", index="1", x="2", y="3")["text"]
        assert call("frame", camera="camera", index="1")["type"] == "image"
        assert "def run" in call("inspect_skill", name="transfer")["text"]
        call("open_trial", attempt="1", simulation="table", skill="transfer")
        call("read_source", filename="policy/skill.py")
        call("replay")
        call("save_lesson", key="slip", fail=True)
        call("edit_source", filename="simulator.py", text="test model", fail=True)
        call("edit_source", filename="policy/skill.py", text="return None", fail=True)
        call("delete_file", filename="simulator.py", fail=True)
        call("run_experiment", program="result = {}", fail=True)
        call("finish_review", summary="test", skill_summary="edit", fail=True)
        call("finish_review", summary="test", simulation_summary="edit", fail=True)
        call("finish_review", summary="Verify the final frame.")
        proc.stdin.close()
    return 0, "done", "model: gpt-6.3-astra"


def test_codex_reviews_read_only_and_records_once(run, monkeypatch):
    run.live, run.codex = False, True
    path = run.runtime / "agent" / "reviewer_prompt.txt"
    path.write_text("Assess the outcome in plain language.")
    path.chmod(0o600)
    run.report["decisions"][0]["context"] = {"task": "Synthetic recorded task"}
    image = run.report["agent_image"] = "sha256:" + "b" * 64
    topic = "robot.planning.bimanual_path"

    def reference(pinned):
        assert pinned == image
        return {"image_id": pinned, "topics": {"robot.planning": {"members": [topic]}},
                "sources": {topic: {"source": "indexed implementation", "related": []}}}

    monkeypatch.setattr(tool_docs, "_reference", reference)
    write(run.folder / "report.json", run.report)
    run.store.save("transfer", source="def run(robot): pass")
    run.store.remember("slip", "prior note", launch_id=LAUNCH)
    projects = SimulationStore(run.store.path.parent, run.store.scope)
    projects.save("table", template_files("empty"), "original")
    meta = json.loads(run.metadata.read_text())
    meta["episodes"]["3"]["metrics"] = {"success": False, "success_source": "operator"}
    write(run.metadata, meta)
    streams = Mock()
    streams.read.return_value = streams.catalog.return_value = {}
    streams.frame.return_value = b"jpeg"
    streams.depth_patch.return_value = {"mm": [[125]]}
    monkeypatch.setattr(reflection_streams, "EpisodeStreams", Mock(return_value=streams))
    monkeypatch.setattr(reflection_replay, "frozen_trial",
                        lambda *_: ({"check.json": b'{"rows":100,"simulation":{}}'}, "offline-image", set()))
    replay = Mock(return_value={"ok": True, "rows": 1, "simulation": {}})
    monkeypatch.setattr(simulation_coder, "run_frozen", replay)
    model = Mock(side_effect=_model)
    monkeypatch.setattr(coder.code_agents, "_invoke", model)
    provider = Mock()
    receipt = reflection_worker.process(run, LAUNCH, invoke=provider)
    assert receipt["status"] == "completed" and receipt["reviewer"] == "codex"
    assert receipt["keys"] == []
    assert not provider.called and replay.call_count == 1
    log = (run.job / "trace.jsonl").read_text()
    assert "private-state" not in log and "def run(" not in log and "result = {}" not in log
    assert "indexed implementation" not in log
    assert "indexed implementation" not in (run.job / "evidence.json").read_text()
    events = list(map(json.loads, log.splitlines()))
    assert [row["kind"] for row in events[:3]] == ["summary", "message", "tool"]
    assert all(row["launch_id"] == LAUNCH for row in events)
    assert events[2]["request"]["tools"] == ["status"]
    assert events[3]["request"]["ok"] is False
    assert events[-1]["request"]["tools"] == ["finish_review"]
    assert run.store.get("transfer")["revision"] == projects.get("table")["revision"] == 1
    memories = {r["key"]: r["text"] for r in run.store.memories()}
    assert memories["slip"] == "prior note"
    full = memories["system.last_review"]
    assert "Verify the final frame" in full and "failure" in full
    assert "prior note" not in full and "Lesson " not in full
    assert "def run" not in full and "private-state" not in full and "simulator.py" not in full
    assert reflection_worker.process(run, LAUNCH) == receipt and model.call_count == 1


def test_concurrent_edit_cancels_all_revisions_and_lessons(run):
    run.store.save("transfer", source="initial")
    run.store.remember_review(run.report, "preliminary")
    projects = SimulationStore(run.store.path.parent, run.store.scope)
    files = template_files("empty")
    projects.save("table", files, "concurrent edit")
    with pytest.raises(ValueError, match="revision"):
        run.store.apply_reflection([{"key": "test", "text": "new"}], launch_id=LAUNCH,
                                   previous=[], started=run.report["started"], summary="model",
                                   skill={"name": "transfer", "source": "proposed", "revision": 1},
                                   simulation={"name": "table", "files": files, "summary": "proposal", "revision": None})
    assert run.store.get("transfer")["revision"] == 1
    assert run.store.reflection_receipt(LAUNCH) is None
    assert [row["text"] for row in run.store.memories()] == ["preliminary"]


def test_late_review_preserves_newer_summary(run):
    run.store.remember_review({"launch_id": "new", "t": 10}, "next episode")
    run.store.apply_reflection([], launch_id=LAUNCH, previous=[], started=1, summary="old assessment")
    assert run.store.memories()[0]["text"] == "next episode"


def test_watch_excludes_episodes_already_started(run, monkeypatch):
    root = run.runtime / "agent/reflections"
    root.mkdir(mode=0o700)
    write(root / "codex_since.json", {"since": run.report["started"] + 1})
    (run.runtime / "skill_runs/ledger.jsonl").write_text(json.dumps(run.report) + "\n")
    process = Mock()
    monkeypatch.setattr(reflection_worker, "process", process)
    monkeypatch.setattr(reflection_worker.time, "sleep", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        reflection_worker.main(["--watch", "--codex", "--runtime", str(run.runtime)])
    assert not process.called
