"""The skill library as the agent uses it, and growing it with dfc-agent-skills."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import FakeEpisode
from test_agent import fenced, make_agent, user_text

from dfc_agent import mine
from dfc_agent.execute import preflight, run_episode
from dfc_agent.model import ScriptedModel
from dfc_agent.rig import Rig, api_reference

NUDGE_SKILL = '''\
def nudge(robot, side, joint, delta, seconds=1.0):
    """Yield rows moving one joint of ``side`` by ``delta`` rad over ``seconds``."""
    start = robot.q(side)
    goal = start.copy()
    goal[joint] += delta
    n = robot.steps(seconds)
    for i in range(1, n + 1):
        yield robot.action({side: start + (goal - start) * i / n})
'''

USES_NUDGE = '''\
def run(robot):
    yield from skills.nudge(robot, "right", 5, 0.1)
    robot.results["done"] = True
'''

USES_SEEDED = '''\
def run(robot):
    q = robot.q("right")
    yield from skills.hold(robot, "right", q, 0.0, 0.2)
    yield from skills.ramp_gripper(robot, "right", q, 0.0, 1.0, 0.2)
'''


@pytest.fixture
def library(tmp_path):
    directory = tmp_path / "skill_library"
    directory.mkdir()
    (directory / "joints.py").write_text(NUDGE_SKILL)
    return directory


@pytest.fixture
def skill_rig(layout, frames, library):
    return Rig(layout, cameras=list(frames), rate_hz=100.0, parameters={"side": "right"},
               skills=str(library))


# -- the agent ---------------------------------------------------------------------


def test_the_api_reference_includes_the_skill_library(skill_rig):
    text = api_reference(skill_rig.skills)
    assert "skill library file joints.py" in text and "def nudge" in text
    assert "class Robot" in text
    assert "skill library file geometry.py" in api_reference()   # the package's own


def test_the_session_library_is_what_checks_and_runs_use(skill_rig, streams):
    report = preflight(skill_rig, USES_NUDGE, "/tmp/p.py", skill_rig.observation(streams))
    assert report["ok"], report
    assert report["rows"] == 100 and report["results"] == {"done": True}
    episode = FakeEpisode(streams).begin()
    result = run_episode(episode, skill_rig, USES_NUDGE, "/tmp/p.py")
    assert result["finished"] and not result["error"]


def test_programs_use_the_packages_skills_by_default(rig, streams):
    report = preflight(rig, USES_SEEDED, "/tmp/p.py", rig.observation(streams))
    assert report["ok"], report
    missing = preflight(rig, USES_NUDGE, "/tmp/p.py", rig.observation(streams))
    assert not missing["ok"] and "no skill named 'nudge'" in missing["error"]


def test_the_model_is_told_about_skills_and_the_outcome_names_the_library(
        skill_rig, streams, tmp_path):
    model = ScriptedModel([fenced(USES_NUDGE)])
    agent, _ = make_agent(model, skill_rig, streams, tmp_path / "sessions", check_only=True)
    agent.api = None                                     # the real reference
    outcome = agent.run("nudge joint 6")
    assert model.requests[0][0] == "Dashboard instructions"
    instructions = user_text(model, 0)
    assert "`skills` is the skill library" in instructions and "def nudge" in instructions
    saved = json.loads((outcome.session_dir / "outcome.json").read_text())
    assert outcome.status == "checked" and saved["skills"] == skill_rig.skills.digest()


# -- dfc-agent-skills --------------------------------------------------------------

GOOD = '''\
def lerp(a, b, t):
    """Linear interpolation between ``a`` and ``b`` at fraction ``t``."""
    return a + (b - a) * t
'''

NO_DOC = "def bare(x):\n    return x\n"


def reply(*files, rationale="Taken from both programs."):
    return "\n\n".join(f"FILE: {name}\n{rationale}\n```python\n{source}```" for name, source in files)


def test_parse_candidates_reads_each_file_section():
    text = "Intro.\n\n" + reply(("a.py", GOOD), ("b.py", NO_DOC))
    parsed = mine.parse_candidates(text)
    assert [(name, why) for name, why, _ in parsed] == [("a.py", "Taken from both programs."),
                                                        ("b.py", "Taken from both programs.")]
    assert parsed[0][2] == GOOD


def test_check_accepts_a_new_file_and_refuses_bad_ones(library):
    ok = mine.check_candidate(GOOD, "interp.py", library)
    assert ok.ok and ok.added == ["lerp"] and ok.replaced is None
    assert "no docstring" in mine.check_candidate(NO_DOC, "bare.py", library).error
    clash = mine.check_candidate(NUDGE_SKILL, "other.py", library)
    assert not clash.ok and "defined in both" in clash.error
    assert "not a valid skill file name" in mine.check_candidate(GOOD, "2-bad.py", library).error
    # Only the file name counts: a candidate cannot be placed outside the library.
    assert mine.check_candidate(GOOD, "../outside.py", library).added == ["lerp"]


def test_a_replacement_may_extend_but_not_drop_skills_in_use(library, tmp_path):
    extended = mine.check_candidate(NUDGE_SKILL + "\n\n" + GOOD, "joints.py", library)
    assert extended.ok and extended.added == ["lerp"] and extended.removed == []
    programs = tmp_path / "programs"
    programs.mkdir()
    (programs / "p.py").write_text(USES_NUDGE)
    dropped = mine.check_candidate(GOOD, "joints.py", library, program_dirs=(programs,))
    assert not dropped.ok and dropped.removed == ["nudge"]
    assert "nudge (called in p.py)" in dropped.error
    unused = mine.check_candidate(GOOD, "joints.py", library, program_dirs=())
    assert unused.ok and unused.removed == ["nudge"]


def test_successful_programs_are_the_final_programs_of_successful_sessions(tmp_path):
    for name, status in (("a", "success"), ("b", "failure"), ("c", "success")):
        d = tmp_path / name
        d.mkdir()
        (d / "outcome.json").write_text(json.dumps({"status": status}))
        if name != "c":                                   # c never wrote final.py
            (d / "final.py").write_text(f"# {name}\n")
    assert mine.successful_programs(tmp_path) == {"a/final.py": "# a\n"}
    assert mine.successful_programs(tmp_path / "missing") == {}


def test_propose_writes_and_checks_candidates_but_never_touches_the_library(library, tmp_path):
    before = sorted(p.name for p in library.iterdir())
    model = ScriptedModel([reply(("interp.py", GOOD), ("bare.py", NO_DOC))])
    out = mine.propose(model, {"a/final.py": USES_NUDGE}, tmp_path / "cands",
                       library_dir=library, say=lambda text: None)
    assert (out / "interp.py").read_text() == GOOD and (out / "bare.py").exists()
    report = (out / "report.md").read_text()
    assert "## interp.py" in report and "Check: loads" in report and "Adds: lerp" in report
    assert "REJECTED" in report and "no docstring" in report
    assert sorted(p.name for p in library.iterdir()) == before
    system, messages = model.requests[0]
    assert "Task-agnostic" in system
    prompt = messages[0]["content"][0]["text"]
    assert "def nudge" in prompt and "a/final.py" in prompt
    assert len((out / "transcript.jsonl").read_text().splitlines()) == 3


def test_propose_records_a_model_that_proposes_nothing(library, tmp_path):
    out = mine.propose(ScriptedModel(["NONE: everything is already covered."]),
                       {"x": USES_NUDGE}, tmp_path, library_dir=library, say=lambda t: None)
    assert "No candidates: everything is already covered." in (out / "report.md").read_text()
    with pytest.raises(ValueError, match="no programs"):
        mine.propose(ScriptedModel([]), {}, tmp_path, library_dir=library)


def test_accept_copies_a_checked_candidate_and_refuses_to_overwrite(library, tmp_path):
    candidate = tmp_path / "interp.py"
    candidate.write_text(GOOD)
    target = mine.accept(candidate, library, say=lambda t: None)
    assert target == library / "interp.py" and target.read_text() == GOOD
    with pytest.raises(ValueError, match="exists; pass --replace"):
        mine.accept(candidate, library, say=lambda t: None)
    bad = tmp_path / "bare.py"
    bad.write_text(NO_DOC)
    with pytest.raises(ValueError, match="does not pass the check"):
        mine.accept(bad, library, say=lambda t: None)
    assert not (library / "bare.py").exists()


def test_the_cli_lists_and_checks(library, tmp_path, capsys):
    assert mine.main(["--skills", str(library), "list"]) == 0
    assert "nudge: Yield rows moving one joint" in capsys.readouterr().out
    candidate = tmp_path / "interp.py"
    candidate.write_text(GOOD)
    assert mine.main(["--skills", str(library), "check", str(candidate)]) == 0
    assert "loads; adds lerp" in capsys.readouterr().out
    assert mine.main(["--skills", str(library), "propose", "--sessions", str(tmp_path / "none")]) == 1


def test_the_package_library_passes_its_own_check():
    from dual_flexiv_control.policy.code import PROGRAMS_DIR, SKILLS_DIR

    for path in sorted(Path(SKILLS_DIR).glob("*.py")):
        check = mine.check_candidate(path.read_text(), path.name, program_dirs=(PROGRAMS_DIR,))
        assert check.ok and check.removed == [], (path.name, check.error)
