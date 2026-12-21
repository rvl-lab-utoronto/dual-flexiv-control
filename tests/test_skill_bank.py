"""Learned skills are a git repository: a branch per bank, a commit per change, a tag per snapshot."""

import json
import subprocess

import pytest

from dfc_skill_server.designs import DesignStore
from dual_flexiv_control import agent_profiles, skill_bank

TOWER = {"rig": "bimanual", "profile": "tower", "task": "tower", "sides": ["left", "right"], "cameras": ["static"]}
RESET = {**TOWER, "profile": "reset", "task": "reset"}
SOURCE = "def run(robot):\n    yield robot.action({})\n"


def bank(runtime, fields):
    return DesignStore(runtime / "agent/designs", fields, set())


def git(runtime, *args):
    return subprocess.run(["git", "--git-dir", str(runtime / "agent/designs/bank.git"), *args], check=True,
                          capture_output=True, text=True).stdout


@pytest.fixture
def runtime(tmp_path):
    root = tmp_path / "runtime"
    (root / "agent").mkdir(parents=True, mode=0o700)  # as the rig's runtime keeps it
    tower, reset = bank(root, TOWER), bank(root, RESET)
    tower.save("assemble", source=SOURCE, summary="First")
    tower.save("assemble", revision=1, source=SOURCE + "# again\n", summary="Second")
    tower.remember("grip", "Close slowly", launch_id="a" * 32)
    reset.save("sweep", source=SOURCE, summary="Other task")
    reset.remember("lane", "Keep clear", launch_id="b" * 32)
    (root / "agent/system_prompt.txt").write_text("Refine the skill.")
    return root


def test_a_bank_is_a_branch_of_plain_files_with_a_commit_per_revision(runtime):
    assert git(runtime, "for-each-ref", "--format=%(refname:short)", "refs/heads").split() == [
        "unnamed/reset", "unnamed/tower"]
    assert git(runtime, "show", "unnamed/tower:skills/assemble.py") == SOURCE + "# again\n"
    assert json.loads(git(runtime, "show", "unnamed/tower:bank.json")) == TOWER
    assert json.loads(git(runtime, "show", "unnamed/tower:skills.json"))["assemble"]["revision"] == 2
    assert git(runtime, "log", "--format=%s", "unnamed/tower").splitlines() == [
        "Note grip", "assemble r2: Second", "assemble r1: First"]
    # An earlier revision is read from the commit that saved it.
    assert bank(runtime, TOWER).get("assemble", revision=1)["source"] == SOURCE
    assert git(runtime, "diff", "--stat", "unnamed/tower~2", "unnamed/tower~1").count("assemble.py") == 1
    # Another camera set of the same task is its own bank, beside the first.
    other = bank(runtime, {**TOWER, "cameras": ["wrist"]})
    assert other.list() == {}
    other.save("look", source=SOURCE, summary="Wrist view")
    assert list(bank(runtime, TOWER).list()) == ["assemble"]
    assert any(name.startswith("unnamed/tower.") for name in
               git(runtime, "for-each-ref", "--format=%(refname:short)", "refs/heads").split())


def test_a_snapshot_is_a_tag_and_names_what_it_holds(runtime):
    saved = skill_bank.save(runtime, TOWER, label=" loop A ", note="first loop")
    assert saved["label"] == "loop A" and saved["note"] == "first loop" and saved["profile"] == "tower"
    assert saved["skills"]["assemble"] == {"revision": 2, "summary": "Second", "kind": "source",
                                           "digest": bank(runtime, TOWER).get("assemble")["digest"]}
    assert saved["notes"] == 1 and saved["id"].startswith("unnamed/tower/") and saved["id"].endswith("-loop-a")
    assert git(runtime, "rev-parse", saved["id"] + "^{commit}").strip() == saved["commit"]
    assert git(runtime, "show", f"{saved['prompts_commit']}:system_prompt.txt") == "Refine the skill."
    assert [item["id"] for item in skill_bank.listing(runtime)] == [saved["id"]]
    assert skill_bank.saved_as(runtime, skill_bank.contents(runtime / "agent/designs", TOWER)["commit"])["id"] \
        == saved["id"]
    with pytest.raises(skill_bank.Refused, match="label"):
        skill_bank.save(runtime, TOWER, label="  ")
    with pytest.raises(skill_bank.Refused, match="nothing saved"):
        skill_bank.save(runtime, {**TOWER, "profile": "empty"}, label="x")


def test_starting_fresh_tags_first_and_leaves_other_tasks(runtime):
    tower, reset = bank(runtime, TOWER), bank(runtime, RESET)
    others = reset.list(), reset.memories()
    kept = skill_bank.start_fresh(runtime, TOWER, label="loop A")["snapshot"]
    assert tower.list() == {} and tower.memories() == []
    assert (reset.list(), reset.memories()) == others
    assert skill_bank.contents(runtime / "agent/designs", TOWER)["digest"] is None
    # The old history is intact under the tag, and a new skill starts again at revision 1.
    assert git(runtime, "show", kept["id"] + ":skills/assemble.py") == SOURCE + "# again\n"
    assert tower.save("assemble", source=SOURCE, summary="New loop")["revision"] == 1
    with pytest.raises(ValueError, match="unknown"):
        tower.get("assemble", revision=2)
    with pytest.raises(skill_bank.Refused, match="already fresh"):
        skill_bank.start_fresh(runtime, {**TOWER, "profile": "empty"}, label="x")


def test_an_unchanged_bank_is_not_tagged_twice(runtime):
    saved = skill_bank.save(runtime, TOWER, label="loop A")
    assert skill_bank.start_fresh(runtime, TOWER, label="")["snapshot"]["id"] == saved["id"]
    assert len(skill_bank.listing(runtime)) == 1


def test_restore_points_the_bank_at_a_snapshot_and_keeps_what_was_live(runtime):
    tower = bank(runtime, TOWER)
    before = tower.list(), tower.memories()
    first = skill_bank.start_fresh(runtime, TOWER, label="loop A")["snapshot"]
    tower.save("assemble", source=SOURCE, summary="Loop B")
    done = skill_bank.restore(runtime, first["id"], TOWER)
    assert (tower.list(), tower.memories()) == before
    assert done["kept"]["label"] == "before restoring loop A" and done["kept"]["skills"]["assemble"]["revision"] == 1
    # Its revisions are reachable again, and the bank goes on from where the snapshot was.
    assert tower.get("assemble", revision=1)["summary"] == "First"
    assert tower.save("assemble", revision=2, source=SOURCE + "# more\n")["revision"] == 3
    with pytest.raises(skill_bank.Refused, match="no snapshot"):
        skill_bank.restore(runtime, "unnamed/tower/none", TOWER)
    with pytest.raises(skill_bank.Refused, match="different rig"):
        skill_bank.restore(runtime, first["id"], RESET)
    skill_bank.restore(runtime, done["kept"]["id"], TOWER)
    with pytest.raises(skill_bank.Refused, match="already holds"):
        skill_bank.restore(runtime, done["kept"]["id"], TOWER)


def test_a_snapshot_of_one_agent_profile_restores_into_another(runtime):
    astra, claude = agent_profiles.scoped(TOWER, "astra"), agent_profiles.scoped(TOWER, "claude")
    bank(runtime, astra).save("assemble", source=SOURCE, summary="Astra's")
    saved = skill_bank.save(runtime, astra, label="astra loop")
    assert saved["agent_profile"] == "astra" and saved["id"].startswith("astra/tower/")
    assert bank(runtime, claude).list() == {}
    skill_bank.restore(runtime, saved["id"], claude)
    assert bank(runtime, claude).get("assemble", revision=1)["summary"] == "Astra's"
    assert json.loads(git(runtime, "show", "claude/tower:bank.json"))["agent_profile"] == "claude"
    assert git(runtime, "diff", "--stat", "astra/tower", "claude/tower").count("|") == 1  # bank.json only
    bank(runtime, claude).save("assemble", revision=1, source=SOURCE + "# claude\n")
    assert bank(runtime, astra).list()["assemble"]["revision"] == 1


def test_a_review_under_way_blocks_a_change(runtime):
    launch = "d" * 32
    (runtime / "skill_runs" / launch).mkdir(parents=True)
    (runtime / "skill_runs" / launch / "report.json").write_text(json.dumps({"profile": "tower"}))
    (runtime / "agent/reflections" / launch).mkdir(parents=True)
    (runtime / "agent/reflections" / launch / "status.json").write_text(json.dumps({"status": "reviewing"}))
    with pytest.raises(skill_bank.Refused, match="review of run dddddddd"):
        skill_bank.start_fresh(runtime, TOWER, label="loop A")
    assert bank(runtime, TOWER).list()
    skill_bank.start_fresh(runtime, RESET, label="other task")


def test_a_bank_from_another_runtime_joins_this_store(runtime, tmp_path):
    other = tmp_path / "sim"
    (other / "agent").mkdir(parents=True, mode=0o700)
    bank(other, TOWER).save("assemble", source=SOURCE, summary="Refined elsewhere")
    saved = skill_bank.save(runtime, TOWER, label="sim-refined", source=other)
    assert saved["source_runtime"] == str(other) and saved["skills"]["assemble"]["summary"] == "Refined elsewhere"
    assert bank(runtime, TOWER).list()["assemble"]["summary"] == "Second"
    skill_bank.restore(runtime, saved["id"], TOWER)
    assert bank(runtime, TOWER).get("assemble")["summary"] == "Refined elsewhere"
