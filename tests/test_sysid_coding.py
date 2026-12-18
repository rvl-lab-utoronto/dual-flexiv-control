"""Test coding sessions with private MCP transport, mock CLIs and synthetic replay."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pyarrow")

from dual_flexiv_control.real2sim.sysid import code_mcp, codebox
from dual_flexiv_control.real2sim.sysid.__main__ import main
from dual_flexiv_control.real2sim.sysid.code_workspace import Workspace, check_sources

FAKE = r"""
import json, subprocess, sys, tomllib
from pathlib import Path

args = sys.argv
codex = Path(args[0]).name == "codex"
prompt = sys.stdin.read()
assert "12345" not in prompt and "private" not in prompt
Path(args[0]+".prompt").write_text(prompt)
if codex:
    spec = tomllib.loads("\n".join(args[i+1] for i,a in enumerate(args) if a=="-c"))["mcp_servers"]["sysid"]
else:
    spec = json.loads(args[args.index("--mcp-config")+1])["mcpServers"]["sysid"]
proc = subprocess.Popen([spec["command"], *spec["args"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
def rpc(method, **params):
    print(json.dumps({"id":1,"jsonrpc":"2.0","method":method,"params":params}),file=proc.stdin,flush=True)
    answer=json.loads(proc.stdout.readline())["result"]
    assert "12345.0" not in json.dumps(answer)
    return answer
def call(name, error=False, **args):
    response=rpc("tools/call", name=name,arguments=args)
    assert response["isError"]==error, response
    return response["content"][0]["text"]
assert rpc("initialize", protocolVersion="2025-06-18")["protocolVersion"]=="2025-06-18"
print(json.dumps({"method":"notifications/initialized","jsonrpc":"2.0"}),file=proc.stdin,flush=True)
assert len(rpc("tools/list")["tools"])==5
assert json.loads(call("status"))["replays_left"]==3
assert "def features(" in call("read_source",filename="compliant.py")
call("edit_source",error=True,filename="../settings.json",text="oops")
call("read_source",error=True,filename="validation.json")
call("replay",error=True,split="val")
call("run_experiment",program="result = {'n': len(inputs['train'])}")
call("run_experiment",error=True,program="result = {}")
source="import numpy as np\ndef fit(train): pass\ndef rollout(*args): return np.full((16,1),VALUE)\n"
call("edit_source",filename="compliant.py",text=source.replace("VALUE","1" if codex else "2"))
assert json.loads(call("replay"))["trial"]==1
call("replay",error=True)
call("edit_source",filename="compliant.py",text="raise ValueError('bad trial')")
call("replay",error=True)
call("edit_source",filename="compliant.py",text=source.replace("VALUE","9"))
assert json.loads(call("replay"))["best_trial"]==1
call("edit_source",filename="compliant.py",old="9",text="5")
call("replay",error=True)
proc.stdin.close()
assert proc.wait(timeout=5)==0
print("done" if codex else json.dumps({"result":"done","total_cost_usd":0.25}))
"""


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    manifest = {"episodes": [], "events": {}, "probes": []}
    arrays = {}
    for split, n in (("train", 2), ("val", 1)):
        manifest["events"][split] = []
        for i in range(n):
            key = f"private-{split}-{i}"
            manifest["episodes"].append({"id": key, "run_id": key, "split": split})
            manifest["events"][split].append({"probe": key, "episode": key})
            manifest["probes"].append({"name": key, "episode": key, "split": split})
        arrays[f"{split}_scalars"] = np.ones((n, 22))
        arrays[f"{split}_force"] = np.ones((n, 20))
    arrays["val_force"][:, 4:] = 12345.
    np.savez(tmp_path / "probes.npz", **arrays)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    for name in ("codex", "claude"):
        executable = tmp_path / name
        executable.write_text(f"#!{sys.executable}\n" + FAKE)
        executable.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    return ["--snapshot", str(tmp_path), "--output", str(tmp_path / "out")]


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(codebox, "resolve_image", lambda _: "sha256:" + "c" * 64)
    steps = []

    def execute(image, sources, program, inputs, **kwargs):
        if "queries" not in inputs:
            return {"n": len(inputs["train"])}
        steps.append("val" if len(inputs["train"]) == 2 else "train")
        text = sources["compliant.py"]
        if text.startswith("raise"):
            raise ValueError("bad trial")
        value = 0 if "def features" in text else int(text.split("(16,1),")[1][0])
        return {"predictions": [[value] * 16 for _ in inputs["queries"]]}

    monkeypatch.setattr(codebox, "execute", execute)
    return steps


def test_two_independent_cli_sessions_and_verification(prepared, worker, capsys, tmp_path):
    assert main([*prepared, "code", "--experiments", "1"]) == 0
    report = json.loads(capsys.readouterr().out)
    folder = Path(report["folder"])
    assert report["ranking"] == ["fable", "codex"]
    assert worker == ["train"] * 12 + ["val"] * 3
    assert (tmp_path / "codex.prompt").read_bytes() == (tmp_path / "claude.prompt").read_bytes()
    for name in ("codex", "fable"):
        assert report["scores"][name]["trial"] == 1
        assert report["sessions"][name]["attempts"] == 3
        assert report["sessions"][name]["experiments"] == 1
        assert (folder / name / "work/compliant.py").read_text().endswith("5)\n")
        assert "candidates/compliant.py" in (folder / name / "changes.patch").read_text()
        assert "error" in json.loads((folder / name / "trial-02/result.json").read_text())
    assert main([*prepared, "code-verify", str(folder)]) == 0
    assert json.loads(capsys.readouterr().out)["verified"]["codex"]["train"]["mae"] == 0
    (folder / "codex/selected/compliant.py").write_text("raise AssertionError")
    with pytest.raises(SystemExit):
        main([*prepared, "code-verify", str(folder)])


def test_preview_and_missing_agent(prepared, worker, capsys, tmp_path):
    assert main([*prepared, "code", "--preview"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert sorted(preview["sources"]) == ["compliant.py"]
    assert not list(tmp_path.glob("*.prompt")) and not (tmp_path / "out").exists()
    (tmp_path / "claude").unlink()
    assert main([*prepared, "code", "--agents", "fable"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ranking"] == [] and not report["complete"]
    assert report["scores"].keys() == {"reference"}


def test_opus_handoff_to_direct_coding(prepared, worker, tmp_path, monkeypatch, capsys):
    from dual_flexiv_control.real2sim.sysid import handoff

    outbox = tmp_path / "outbox"
    launch = "a" * 32
    note = {"version": 1, "launch_id": launch, "decision_id": "private-id",
            "focus": "sliding", "hypothesis": "An unshared sensitive detail."}
    report = tmp_path / "skill_runs" / launch / "report.json"
    report.parent.mkdir(parents=True)
    ticks = iter(("queue", "end"))

    def advance(_):
        assert not worker and not list(tmp_path.glob("*.prompt"))
        if next(ticks) == "queue":
            (outbox / (launch + "-" + "b" * 32 + ".json")).write_text(json.dumps(note))
        else:
            report.write_text(json.dumps({"launch_id": launch, "agent_mode": "continuous", "finished": True}))

    monkeypatch.setattr(handoff, "time", SimpleNamespace(monotonic=handoff.time.monotonic, sleep=advance))
    assert main([*prepared, "--wait-for-opus", str(outbox), "code", "--runtime", str(tmp_path),
                 "--agents", "codex", "--experiments", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["ranking"] == ["codex"]
    prompt = (tmp_path / "codex.prompt").read_text()
    assert '"focus": "sliding"' in prompt and "sensitive" not in prompt and launch not in prompt


@pytest.mark.parametrize("name", ["a/evil.py", "..", "/tmp/b.py", "a.pyc", "a.py\n", ".env", "../a.py"])
def test_no_paths(name):
    with pytest.raises(ValueError):
        check_sources({name: "data"})


@pytest.mark.parametrize("args", [
    ["--budget", "0"], ["--budget-usd", "nan"], ["--agents", "codex", "codex"],
    ["--experiments", "-1"], ["--worker-timeout-s", "0"], ["--share-hypothesis"],
])
def test_bad_input_before_call(prepared, args, tmp_path):
    with pytest.raises(SystemExit):
        main([*prepared, "code", *args])
    assert not list(tmp_path.glob("*.prompt"))


def test_workspace_tool_restrictions(tmp_path):
    class Problem:
        def __init__(self):
            self.sources = {"scene.py": "old old"}
    w = Workspace(tmp_path / "w", Problem(), None, 2, 0)
    with pytest.raises(ValueError, match="exactly once"):
        w.call("edit_source", filename="scene.py", old="old", text="new")
    with pytest.raises(ValueError, match="Baseline"):
        w.call("replay")
    with pytest.raises(ValueError):
        code_mcp._call(w, {"name": "freeze"})
    assert w.freeze() is None


@pytest.mark.skipif(os.getenv("DFC_TEST_SYSID_DOCKER") != "1", reason="requires local Docker")
def test_real_container_mcp_and_frozen_scores(prepared, tmp_path, capsys):
    # Only Docker from the host. Provider commands are still the local mocks above.
    (tmp_path / "docker").symlink_to("/usr/bin/docker")
    assert main([*prepared, "code", "--experiments", "1"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ranking"] == ["fable", "codex"]
    assert main([*prepared, "code-verify", report["folder"]]) == 0
