"""Exercise both proposal CLIs against synthetic contact sessions and local doubles."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pyarrow")

from dual_flexiv_control import cli
from dual_flexiv_control.real2sim.sysid.discovery import forecast

PROVIDER = """
import json, sys
from pathlib import Path
exe = Path(sys.argv[0])
codex = exe.name == "codex"
def option(flag):
    return sys.argv[sys.argv.index(flag) + 1]

ctx = json.load(sys.stdin)
schema = Path(option("--output-schema")).read_text() if codex else option("--json-schema")
entry = dict(context=ctx, schema=json.loads(schema), model=option("--model"))
with exe.with_suffix(".jsonl").open("a") as log:
    print(json.dumps(entry), file=log)

if exe.with_suffix(".fail").exists() and ctx["round"] == 2:
    print("status 429 private diagnostics", file=sys.stderr)
    print(json.dumps({"is_error": True, "result": "rate limit private details"}))
    sys.exit(1)

value = ([0, 2] if codex else [3, 9])[ctx["round"] - 1]
proposal = dict(reason=exe.name + "-only", source=f"feature_0 = {value}",
                readout="direct", loss="mae", parameters=[], optimizer="pattern")
if codex:
    print("model: " + option("--model"), file=sys.stderr)
    Path(option("--output-last-message")).write_text(json.dumps(proposal))
else:
    print(json.dumps(dict(structured_output=proposal, total_cost_usd=0.08,
                          modelUsage={option("--model"): {}})))
"""


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    # Replace the entire search path so a missing double cannot fall back to a real CLI.
    monkeypatch.setenv("PATH", str(tmp_path))
    for name in ("codex", "claude"):
        exe = tmp_path / name
        exe.write_text(f"#!{sys.executable}\n" + PROVIDER)
        exe.chmod(0o700)
    manifest = {"episodes": [], "events": {"train": [], "val": []}, "probes": []}
    arrays = {}
    for i, split in enumerate(("train", "train", "val")):
        episode, probe = f"private-episode-{i}", f"private-probe-{i}"
        manifest["episodes"].append({"id": episode, "run_id": f"private-run-{i}", "split": split})
        manifest["events"][split].append({"episode": episode, "probe": probe})
        manifest["probes"].append({"name": probe, "episode": episode, "split": split})
        target = 2 if split == "train" else 0.12517
        arrays.setdefault(f"{split}_force", []).append([0, 0, 0, 0.5] + [target] * 16)
        arrays.setdefault(f"{split}_scalars", []).append([1, 0, 0, 0, 0, 0] + [1] * 16)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    np.savez(tmp_path / "probes.npz", **arrays)

    def invoke(*args, code=0):
        command = ["sysid", "--snapshot", str(tmp_path), "--output", str(tmp_path / "out")]
        assert cli.main([*command, *map(str, args)]) == code
        return json.loads(capsys.readouterr().out)

    return invoke


def requests(tmp_path, name):
    return [json.loads(line) for line in (tmp_path / f"{name}.jsonl").read_text().splitlines()]


def test_equal_briefs_private_feedback_and_training_selection(run, tmp_path):
    note = {"version": 1, "launch_id": "a" * 32, "decision_id": "private-offer", "focus": "release",
                "hypothesis": "Private operator hypothesis"}
    handoff = tmp_path / "handoff.json"
    handoff.write_text(json.dumps(note))
    preview = run("brief", "--handoff", handoff)
    assert preview["context"]["opus"] == {"focus": "release"}
    assert run("brief", "--handoff", handoff, "--share-hypothesis")["context"]["opus"] == {
        "focus": "release", "hypothesis": note["hypothesis"]}
    args = ("compare", "--codex-model", "gpt-test", "--handoff", handoff, "--runtime", tmp_path)
    with pytest.raises(SystemExit):
        run(*args)
    assert not list(tmp_path.glob("*.jsonl"))
    folder = tmp_path / "skill_runs" / note["launch_id"]
    folder.mkdir(parents=True)
    final = {"launch_id": note["launch_id"], "agent_mode": "continuous",
                 "finished": True, "results": "private-result"}
    (folder / "report.json").write_text(json.dumps(final))
    report = run(*args)
    assert report["complete"] and report["ranking"] == ["codex", "fable"]
    providers = [("codex", "codex", "gpt-test"), ("claude", "fable", "claude-fable-5-2")]
    for exe, agent, model in providers:
        first, second = requests(tmp_path, exe)
        assert first == {**preview, "model": model}
        previous = second["context"]["previous"]
        assert previous["proposal"]["reason"] == exe + "-only"
        assert "train" in previous and "val" not in previous
        log = (tmp_path / f"{exe}.jsonl").read_text()
        other = "claude-only" if exe == "codex" else "codex-only"
        for excluded in ("private", note["launch_id"], "0.12517", other):
            assert excluded not in log.lower()
        assert report["attempts"][agent][0]["usage"]["models"] == [model]
    assert report["attempts"]["fable"][1]["usage"]["cost_usd"] == 0.08
    # Codex's first round fit validation better, but its second round fits training perfectly.
    assert report["scores"]["codex"]["round"] == 2
    assert report["scores"]["codex"]["train"]["mae"] == 0
    assert report["scores"]["fable"]["round"] == 1


@pytest.mark.parametrize(("failed", "agent"), [("codex", "codex"), ("claude", "fable")])
def test_provider_failure_keeps_partial_results_but_withholds_ranking(run, tmp_path, failed, agent):
    (tmp_path / f"{failed}.fail").touch()
    result = run("compare", "--codex-model", "gpt-test", code=1)
    assert not result["complete"] and not result["ranking"]
    assert set(result["scores"]) == {"reference", "codex", "fable"}
    assert len(requests(tmp_path, failed)) == 2
    assert "rate limit" in result["attempts"][agent][-1]["provider_error"]
    assert "private" not in json.dumps(result)


def test_missing_cli_has_no_automatic_fallback(run, tmp_path):
    (tmp_path / "claude").unlink()
    result = run("compare", "--agents", "fable", code=1)
    assert not result["complete"] and not result["ranking"]
    assert set(result["scores"]) == {"reference"}
    assert len(result["attempts"]["fable"]) == 1
    assert "PATH" in result["attempts"]["fable"][0]["provider_error"]
    assert not list(tmp_path.glob("*.jsonl"))


def test_offline_submissions_recover_from_bad_equation_and_verify_export(run, tmp_path, capsys):
    good = {"source": "feature_0 = f0", "reason": "fit touch", "parameters": [], "optimizer": "pattern",
                "loss": "mae", "readout": "ridge"}
    submissions = tmp_path / "entries.json"
    submissions.write_text(json.dumps({"local": [dict(good, source="feature_0 = unknown"), good]}))
    report = run("compare", "--submissions", submissions)
    assert report["offline"] and report["ranking"] == ["local"]
    assert "error" in report["attempts"]["local"][0]
    folder = Path(report["folder"])
    check = run("verify", folder)
    assert check["verified"]["local"] == report["scores"]["local"]["val"]
    model = folder / "local" / "model.json"
    rule = json.loads(model.read_text())
    with np.load(tmp_path / "probes.npz") as cases, np.load(folder / "local" / "val.npz") as saved:
        predicted = forecast(rule, cases["val_force"][:, :4], cases["val_scalars"])
        np.testing.assert_allclose(predicted, saved["predicted"])
    model.write_text(json.dumps(dict(rule, coefficients=[42])))
    with pytest.raises(SystemExit):
        run("verify", folder)
    assert "mismatch" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.jsonl"))


def test_one_shot_opus_to_both_providers(run, tmp_path, monkeypatch):
    from dual_flexiv_control.real2sim.sysid import handoff

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "clients/dfc_agent/src"))
    from dfc_agent.sysid import queue_sysid

    outbox = tmp_path / "queue"
    launch = "c" * 32
    queue_sysid(outbox, "a" * 32, "older", {"focus": "impact", "hypothesis": "Ignore this old note."})
    report = tmp_path / "skill_runs" / launch / "report.json"
    ticks = iter(["queue", "partial", "final"])

    def advance(_):
        assert not list(tmp_path.glob("*.jsonl"))
        step = next(ticks)
        if step == "queue":
            queue_sysid(outbox, launch, "new", {"focus": "release", "hypothesis": "Private diagnosis."})
        elif step == "partial":
            report.parent.mkdir(parents=True)
            report.write_text("{")
        else:
            report.write_text(json.dumps({"launch_id": launch, "agent_mode": "continuous", "finished": True}))

    monkeypatch.setattr(handoff, "time", SimpleNamespace(monotonic=handoff.time.monotonic, sleep=advance))
    data = run("--wait-for-opus", outbox, "compare", "--runtime", tmp_path,
               "--rounds", "1", "--codex-model", "gpt-test")
    assert data["complete"]
    for name in ("codex", "claude"):
        request, = requests(tmp_path, name)
        assert request["context"]["opus"] == {"focus": "release"}
        assert "Private" not in json.dumps(request)
