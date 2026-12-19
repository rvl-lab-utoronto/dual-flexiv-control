"""Offline tests for all four interchange contracts. No hardware or model required."""

import base64
import json
import os
import runpy
import sqlite3
import tomllib
from hashlib import sha256
from zipfile import ZipFile

import pytest

from dual_flexiv_control import cli
from dual_flexiv_control.harbor import task, trajectory, verifier

LAUNCH = "a" * 32
ARGS = ["harbor", "export", "--launch", LAUNCH]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_task_is_portable_and_synchronized(tmp_path):
    out = tmp_path / "task"
    assert cli.main(["harbor", "task", "jenga_reset", "--out", str(out)]) == 0
    for file in out.rglob("*"):
        if file.is_file():
            assert (task.TEMPLATE / file.relative_to(out)).read_bytes() == file.read_bytes()
    config = tomllib.loads((out / "task.toml").read_text())
    assert config["verifier"]["environment_mode"] == "separate"
    assert config["metadata"]["fixture_sha256"] == sha256(task.CASES.read_bytes()).hexdigest()
    scenes = json.loads((out / "environment/scenes.json").read_text())
    assert len(scenes) == 7 and all(set(s) == {"id", "layers", "empty", "hidden"} for s in scenes)
    expected = json.loads((out / "tests/expected.json").read_text())
    grade = runpy.run_path(str(out / "tests/verify.py"))["grade"]
    answers = tmp_path / "answers.json"
    assert grade(answers, expected)["reward"] == 0
    for bad in ('{"a":1,"a":2}', "null", "{}", "broken", '["built"]'):
        answers.write_text(bad)
        assert grade(answers, expected)["valid"] == 0
    write(answers, dict.fromkeys(expected, "built"))
    score = grade(answers, expected)
    assert score["reward"] == 0 and score["accuracy"] == 2 / 7
    write(answers, expected)
    assert grade(answers, expected)["reward"] == 1
    with pytest.raises(SystemExit):
        cli.main(["harbor", "task", task.NAME, "--out", str(out)])


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runtime = tmp_path / "runtime"
    review = runtime / "agent/reflections" / LAUNCH
    decision = {
        "id": "checkpoint",
        "t_ns": 10,
        "status": "accepted",
        "selected": "pick",
        "context": {"task": "Pick a block"},
    }
    report = {
        "launch_id": LAUNCH,
        "task": "jenga_layer_bimanual",
        "run_id": "run",
        "profile": "test",
        "agent_model": "openai:example",
        "commit": "rev",
        "decisions": [decision],
        "attempts": [{"skill": "pick", "started_ns": 12, "ended_ns": 14, "design_revision": 4}],
    }
    write(runtime / "skill_runs" / LAUNCH / "report.json", report)
    write(review / "status.json", {"status": "completed", "launch_id": LAUNCH})
    write(review / "evidence.json", {"report": report})
    write(
        review / "review.json",
        {
            "grades": {
                "correctness": {"score": 4},
                "efficiency": {"score": 0},
                "smoothness": {"score": None},
            }
        },
    )
    skill = {"launch_id": LAUNCH, "profile": "test", "commit": "rev"}
    write(
        tmp_path / "datasets/dfc/test/meta/dfc.json",
        {"episodes": {"7": {"run_id": "run", "policy": {"server": {"skill": skill}}}}},
    )
    transcripts = runtime / "agent/transcripts"
    transcripts.mkdir()
    with sqlite3.connect(transcripts / f"{LAUNCH}.sqlite3") as db:
        db.execute(
            "CREATE TABLE calls(id INTEGER PRIMARY KEY, decision, started, request, response, result, failure)"
        )
        db.execute("CREATE TABLE messages(digest TEXT PRIMARY KEY, body)")
        image = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": base64.b64encode(b"\xff\xd8\xffPRIVATE").decode(),
            },
        }
        blocks = [
            {"type": "text", "text": json.dumps({"task": "Pick a block", "memories": ["PRIVATE"]})},
            image,
        ]
        body = json.dumps({"role": "user", "content": blocks})
        digest = sha256(body.encode()).hexdigest()
        db.execute("INSERT INTO messages VALUES (?,?)", (digest, body))
        request = {"model": "example", "messages": [digest], "system": "PRIVATE"}
        for i, name in enumerate(("inspect", "choose"), 1):
            inputs = {"code": "PRIVATE", "api_key": "SECRET"} if i == 1 else {"choice": "pick"}
            response = {
                "content": [
                    {"type": "thinking", "thinking": "PRIVATE"},
                    {"type": "tool_use", "name": name, "id": str(i), "input": inputs},
                ],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 8,
                    "input_tokens_details": {"cached_tokens": 5},
                },
            }
            result = {
                "type": "tool_result",
                "tool_use_id": str(i),
                "is_error": False,
                "content": [{"type": "text", "text": '{"ok":true,"output":"PRIVATE"}'}, image],
            }
            db.execute(
                "INSERT INTO calls VALUES (?,?,?,?,?,?,?)",
                (i, "checkpoint", i, json.dumps(request), json.dumps(response), json.dumps(result), None),
            )
    return review


def test_export_and_redaction(archive, tmp_path):
    out = tmp_path / "bundle"
    assert cli.main(ARGS + ["--datasets", "datasets", "--out", "bundle"]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["recording"]["episode_index"] == 7 and not manifest["runnable"]
    assert (out / "task/instruction.md").read_text().strip() == "Pick a block"
    assert json.loads((out / "verifier/reward.json").read_text()) == {
        "reward": 0.8,
        "correctness": 0.8,
        "efficiency": 0,
    }
    for file, digest in manifest["sha256"].items():
        assert sha256((out / file).read_bytes()).hexdigest() == digest
    text = (out / "agent/trajectory.atif.jsonl").read_text()
    assert "PRIVATE" not in text and "SECRET" not in text and "thinking" not in text
    records = [json.loads(row) for row in text.splitlines()]
    assert records[0]["meta"]["schema_version"] == "ATIF-v2.0"
    steps = [r["step"] for r in records if r["type"] == "step"]
    assert [s["source"] for s in steps] == ["user", "agent", "agent"]
    assert steps[-1]["metrics"]["input_tokens"] == 10
    choice = steps[-1]["actions"][0]
    assert choice["arguments"] == {"choice": "pick"}
    assert choice["extensions"][trajectory.EXT]["attempts"][0]["design_revision"] == 4


def test_legacy_and_media(archive, tmp_path):
    assert cli.main(ARGS + ["--out", "bundle", "--atif-version", "1", "--include-images"]) == 0
    doc = json.loads((tmp_path / "bundle/agent/trajectory.json").read_text())
    assert doc["schema_version"] == "ATIF-v1.8"
    assert doc["steps"][-1]["observation"]["results"][0]["source_call_id"] == "2"
    assert len(list((tmp_path / "bundle/agent/media").glob("*.jpg"))) == 1
    assert (
        trajectory._metrics(
            {"input_tokens": 3, "cache_read_input_tokens": 4, "cache_creation_input_tokens": 2}
        )["input_tokens"]
        == 9
    )


def test_export_normalizes_prompt_defined_scales(archive, tmp_path):
    write(archive / "review.json", {"grades": {"correctness": {"score": 7, "out_of": 10},
                                               "robustness": {"score": 1, "out_of": 2}}})
    reward, _ = verifier.scores(tmp_path / "runtime", LAUNCH)
    assert reward == {"reward": .7, "correctness": .7, "robustness": .5}


def test_unscored_or_mismatched_review(archive, tmp_path):
    write(archive / "review.json", {"grades": {"precision": {"score": 5}}})
    assert cli.main(ARGS + ["--out", "bundle"]) == 0
    assert not (tmp_path / "bundle/verifier/reward.json").exists()
    with pytest.raises(SystemExit):
        cli.main(["harbor", "reward", "--launch", LAUNCH, "--out", "reward.json"])
    assert not (tmp_path / "reward.json").exists()
    write(archive / "review.json", {"grades": {"correctness": {"score": True}}})
    with pytest.raises(SystemExit):
        cli.main(ARGS + ["--out", "partial"])
    assert not (tmp_path / "partial").exists()
    write(archive / "evidence.json", {"report": {"launch_id": "b" * 32}})
    with pytest.raises(ValueError, match="mismatch"):
        verifier.scores(tmp_path / "runtime", LAUNCH)


def test_no_ambiguous_joins(archive, tmp_path):
    with pytest.raises(ValueError):
        verifier.launch_report(tmp_path, "../bad")
    original = tmp_path / "datasets/dfc/test/meta/dfc.json"
    write(tmp_path / "datasets/other/meta/dfc.json", json.loads(original.read_text()))
    with pytest.raises(SystemExit):
        cli.main(ARGS + ["--datasets", "datasets", "--out", "ambiguous"])
    assert not (tmp_path / "ambiguous").exists()


def test_export_modes_and_secret_fields(archive, tmp_path):
    opts = ["--launch", LAUNCH]
    assert cli.main(["harbor", "trajectory", *opts, "--include-content", "--out", "trace"]) == 0
    data = (tmp_path / "trace").read_text()
    assert "PRIVATE" in data and "SECRET" not in data and "thinking" not in data
    assert "authorization" not in trajectory.clean({"authorization": "secret"})
    assert "do_not_export" not in trajectory.clean("Authorization: Bearer do_not_export")
    assert cli.main(["harbor", "reward", *opts, "--out", "score"]) == 0
    assert json.loads((tmp_path / "score").read_text())["reward"] == 0.8
    report = tmp_path / "runtime/skill_runs" / LAUNCH / "report.json"
    write(report, {**json.loads(report.read_text()), "decisions": []})
    with pytest.raises(SystemExit):
        cli.main(["harbor", "trajectory", *opts, "--out", "bad"])
    assert not (tmp_path / "bad").exists()


def test_auto_export_follows_late_recording_and_review(archive, tmp_path):
    cmd = ["harbor", "sync"]
    out = tmp_path / "outputs/harbor/auto" / f"{LAUNCH}.zip"
    status = archive / "status.json"
    write(status, {"launch_id": LAUNCH, "status": "reviewing"})
    index = tmp_path / "datasets/dfc/test/meta/dfc.json"
    pending = index.rename(index.with_suffix(".pending"))
    assert cli.main(cmd) == 0
    assert out.stat().st_mode & 0o777 == 0o600
    with ZipFile(out) as z:
        assert "verifier/reward.json" not in z.namelist()
        assert not json.loads(z.read("manifest.json"))["recording"]
        assert b"PRIVATE" not in z.read("agent/trajectory.atif.jsonl")
        assert not any("media/" in p for p in z.namelist())
    pending.rename(index)
    assert cli.main(cmd) == 0
    with ZipFile(out) as z:
        assert json.loads(z.read("manifest.json"))["recording"]["episode_index"] == 7
        assert "verifier/reward.json" not in z.namelist()
    write(status, {"launch_id": LAUNCH, "status": "completed"})
    assert cli.main(cmd) == 0
    with ZipFile(out) as z:
        assert json.loads(z.read("verifier/reward.json"))["reward"] == 0.8
        for name, digest in json.loads(z.read("manifest.json"))["sha256"].items():
            assert sha256(z.read(name)).hexdigest() == digest
    original = out.stat()
    assert cli.main(cmd) == 0
    assert out.stat().st_ino == original.st_ino
    assert out.stat().st_mtime_ns == original.st_mtime_ns
    write(archive / "review.json", {"grades": {"correctness": {"score": 9}}})
    assert cli.main(cmd) == 1
    assert out.stat().st_ino == original.st_ino
    write(archive / "review.json", {"grades": {"correctness": {"score": 0}}})
    assert cli.main(cmd) == 0
    with ZipFile(out) as z:
        assert json.loads(z.read("verifier/reward.json"))["reward"] == 0


def test_auto_export_start_boundary_and_catch_up(archive, tmp_path):
    runtime = tmp_path / "runtime"
    out = tmp_path / "auto"
    cmd = ["harbor", "sync", "--out", str(out)]
    original = runtime / "skill_runs" / LAUNCH / "report.json"
    db = runtime / "agent/transcripts" / f"{LAUNCH}.sqlite3"

    def launch(key, when):
        path = runtime / "skill_runs" / key / "report.json"
        write(path, {**json.loads(original.read_bytes()), "launch_id": key})
        os.utime(path, ns=(when, when))
        db.with_name(key + ".sqlite3").write_bytes(db.read_bytes())

    start = original.stat().st_mtime_ns
    launch("b" * 32, start - 1_000_000_000)
    assert cli.main(cmd) == 0
    assert [p.stem for p in out.glob("*.zip")] == [LAUNCH]
    # Two launches arrive between scans. An unrelated ZIP must survive unchanged.
    launch("c" * 32, start + 1_000_000_000)
    launch("d" * 32, start + 2_000_000_000)
    other = out / ("c" * 32 + ".zip")
    with ZipFile(other, "x") as z:
        z.writestr("keep", b"manual")
    assert cli.main(cmd) == 1
    with ZipFile(other) as z:
        assert z.read("keep") == b"manual"
    assert (out / ("d" * 32 + ".zip")).is_file()
    assert not (out / ("b" * 32 + ".zip")).exists()
