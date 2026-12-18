"""Exercise host comparison with a stand-in for Docker. Never load either library."""

import hashlib
import json
import shlex
import subprocess

import pytest

from dual_flexiv_control import refine

CASES = [
    {"id": "target", "source": "reconstructed", "expected": "retain", "protected": False},
    {"id": "drop", "source": "synthetic", "expected": "stop", "protected": True},
    {"id": "missing", "source": "synthetic", "expected": "unknown", "protected": False},
]
BASE = {"target": "stop", "drop": "stop", "missing": "unknown"}
BETTER = {**BASE, "target": "retain"}
DIGEST = "sha256:" + "c" * 64


def _git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


@pytest.fixture
def experiment(tmp_path):
    baseline = tmp_path / "served"
    candidate = tmp_path / "candidate"
    suite = tmp_path / "suite"
    (baseline / "skills").mkdir(parents=True)
    (candidate / "skills").mkdir(parents=True)
    suite.mkdir()
    _git(baseline, "init", "-q")
    for code in ("old", "base"):
        (baseline / "skills/test.py").write_text(f"raise AssertionError('{code}')\n")
        _git(baseline, "add", "skills")
        _git(baseline, "-c", "user.name=Test", "-c", "user.email=test@example.org",
             "commit", "-q", "-m", code)
    (baseline / "skills/test.py").write_text("raise AssertionError('dirty')")
    (candidate / "skills/test.py").write_text("raise AssertionError('candidate')")
    (suite / "probe.py").write_text("raise AssertionError('probe ran on host')")
    (suite / "cases.json").write_text(json.dumps(CASES))
    (tmp_path / "evidence.json").write_text('{"episode": {"episode_index": 25}}')
    return ["--baseline", str(baseline), "--candidate", str(candidate), "--suite", str(suite),
            "--hypothesis", "reduce false drops", "--out", str(tmp_path / "out")]


def test_frozen_sources_labels_and_replay(experiment, tmp_path, monkeypatch):
    first_inputs = []
    calls = []

    def fake(image, files, timeout_s):
        assert timeout_s == 3
        assert image == (DIGEST if calls else "dfc-policy:local")
        assert set(files) == {"skills/test.py", "probe.py", "cases.json"}
        assert all("expected" not in c and "protected" not in c
                   for c in json.loads(files["cases.json"]))
        calls.append(files["skills/test.py"])
        first_inputs.append(files["cases.json"])
        # Changes between launches must not affect frozen inputs.
        (tmp_path / "candidate/skills/test.py").write_text("edited")
        (tmp_path / "suite/cases.json").write_text("[]")
        return {"results": BETTER if b"candidate" in calls[-1] else BASE, "image_id": DIGEST}

    monkeypatch.setattr(refine, "_run", fake)
    argv = experiment + ["--history-revision", "HEAD~1", "--timeout-s", "3",
                         "--evidence", str(tmp_path / "evidence.json")]
    assert refine.main(argv) == 0
    out = tmp_path / "out"
    report = json.loads((out / "report.json").read_text())
    assert report["recommendation"] == "controlled_comparison"
    assert report["fixes"] == ["target"]
    assert report["cases"][0]["history"] == "stop"
    assert report["rollback"] == _git(tmp_path / "served", "rev-parse", "HEAD")
    assert calls == [b"raise AssertionError('old')\n", b"raise AssertionError('base')\n",
                     b"raise AssertionError('candidate')"]
    assert len(set(first_inputs)) == 1
    assert report["sha256"]["candidate"]["skills/test.py"] == hashlib.sha256(calls[2]).hexdigest()
    assert (out / "evidence.json").read_bytes() == (tmp_path / "evidence.json").read_bytes()
    diff = (out / "skills.diff").read_text()
    assert "-raise AssertionError('base')" in diff and "+raise AssertionError('candidate')" in diff
    assert shlex.split(report["command"])[2:] == argv
    assert refine.main(shlex.split(report["replay_command"])[2:]) == 0
    replay = json.loads((tmp_path / "out-replay/report.json").read_text())
    assert report["sha256"] == replay["sha256"] and report["cases"] == replay["cases"]


@pytest.mark.parametrize("decisions, recommendation", [
    (BASE, "keep_baseline"),
    ({**BETTER, "drop": "retain"}, "keep_baseline"),
    ({**BETTER, "missing": "retain"}, "keep_baseline"),
    ({**BASE, "target": "unknown"}, "collect_evidence"),
])
def test_regressions_and_unknowns(decisions, recommendation):
    report = refine._score(CASES, {"baseline": BASE, "candidate": decisions})
    assert report["recommendation"] == recommendation
    if decisions["drop"] == "retain":
        assert report["protected_failures"] == ["drop"] and report["regressions"] == ["drop"]


def test_improved_abstention_alone_does_not_recommend_a_trial():
    report = refine._score(CASES, {"baseline": {**BETTER, "missing": "retain"},
                                   "candidate": BETTER})
    assert report["recommendation"] == "collect_evidence"


@pytest.mark.parametrize("failure", ["timeout", "mismatched_ids", "missing_image_id"])
def test_worker_failure_preserves_inputs_and_refuses_promotion(experiment, tmp_path, monkeypatch,
                                                               failure):
    def fake(image, files, timeout_s):
        if failure == "timeout":
            raise TimeoutError("worker timeout")
        if failure == "mismatched_ids":
            return {"results": {"wrong": "retain"}, "image_id": DIGEST}
        return {"results": BASE}

    monkeypatch.setattr(refine, "_run", fake)
    assert refine.main(experiment) == 1
    report = json.loads((tmp_path / "out/report.json").read_text())
    assert report["recommendation"] == "collect_evidence" and "error" in report
    assert (tmp_path / "out/candidate/skills/test.py").exists()


def test_reject_overlapping_inputs_and_links(experiment, tmp_path):
    with pytest.raises(SystemExit):
        refine.main(experiment + ["--candidate", str(tmp_path / "served")])
    (tmp_path / "candidate/skills/bad.py").symlink_to(tmp_path / "served/skills/test.py")
    with pytest.raises(SystemExit):
        refine.main(experiment)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("cases", [[], CASES + CASES, [{"id": "a", "expected": "b"}]])
def test_invalid_cases(cases):
    with pytest.raises(ValueError):
        refine._cases(json.dumps(cases))
