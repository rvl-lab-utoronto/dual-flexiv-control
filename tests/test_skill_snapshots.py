"""A task's skill bank can be saved, emptied and put back without touching another task's rows."""

import json
import time

import pytest

from dfc_skill_server.designs import DesignStore
from dual_flexiv_control import skill_snapshots as snapshots

TOWER = {"rig": "bimanual", "profile": "tower", "task": "tower", "sides": ["left", "right"], "cameras": ["static"]}
RESET = {**TOWER, "profile": "reset", "task": "reset"}
SOURCE = "def run(robot):\n    yield robot.action({})\n"


def bank(runtime, fields):
    return DesignStore(runtime / "agent/designs", fields, set())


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


def test_a_snapshot_holds_one_task_and_reads_as_a_store(runtime):
    tower = bank(runtime, TOWER)
    saved = snapshots.save(runtime, TOWER, tower.scope, label=" loop A ", note="first loop")
    folder = runtime / "agent/snapshots" / saved["id"]
    assert saved["label"] == "loop A" and saved["notes"] == 1 and saved["rows"]["designs"] == 2
    assert saved["skills"]["assemble"] == {**saved["skills"]["assemble"], "revision": 2, "revisions": 2, "kind": "source"}
    assert (folder / "skills/assemble.r2.py").read_text() == SOURCE + "# again\n"
    assert (folder / "system_prompt.txt").read_text() == "Refine the skill." and len(saved["prompts"]) == 1
    assert DesignStore(folder, TOWER, set(), read_only=True).list() == tower.list()
    assert DesignStore(folder, RESET, set(), read_only=True).list() == {}
    assert [item["id"] for item in snapshots.listing(runtime)] == [saved["id"]]
    assert json.loads((folder / "snapshot.json").read_text())["scope"] == TOWER
    assert snapshots.saved_as(runtime, tower.scope, saved["digest"])["id"] == saved["id"]
    with pytest.raises(snapshots.Refused, match="label"):
        snapshots.save(runtime, TOWER, tower.scope, label="  ")


def test_starting_fresh_saves_first_and_leaves_other_tasks(runtime):
    tower, reset = bank(runtime, TOWER), bank(runtime, RESET)
    others = reset.list(), reset.memories()
    done = snapshots.start_fresh(runtime, TOWER, tower.scope, label="loop A")
    assert done["removed"]["designs"] == 2 and done["removed"]["memories"] == 1
    assert tower.list() == {} and tower.memories() == []
    assert (reset.list(), reset.memories()) == others
    assert DesignStore(runtime / "agent/snapshots" / done["snapshot"]["id"], TOWER, set(), read_only=True).list()
    with pytest.raises(snapshots.Refused, match="already fresh"):
        snapshots.start_fresh(runtime, TOWER, tower.scope, label="again")
    assert tower.save("assemble", source=SOURCE, summary="New loop")["revision"] == 1


def test_an_unchanged_bank_is_not_saved_twice(runtime):
    tower = bank(runtime, TOWER)
    saved = snapshots.save(runtime, TOWER, tower.scope, label="loop A")
    assert snapshots.start_fresh(runtime, TOWER, tower.scope, label="ignored")["snapshot"]["id"] == saved["id"]
    assert len(snapshots.listing(runtime)) == 1


def test_restore_puts_a_snapshot_back_and_keeps_what_was_live(runtime):
    tower, reset = bank(runtime, TOWER), bank(runtime, RESET)
    before = tower.list(), tower.memories()
    first = snapshots.start_fresh(runtime, TOWER, tower.scope, label="loop A")["snapshot"]
    tower.save("stack", source=SOURCE, summary="Loop B")
    back = snapshots.restore(runtime, first["id"], TOWER, tower.scope)
    assert (tower.list(), tower.memories()) == before
    assert list(back["kept"]["skills"]) == ["stack"] and back["kept"]["reason"] == f"before restoring {first['id']}"
    assert reset.list() and len(snapshots.listing(runtime)) == 2
    with pytest.raises(snapshots.Refused, match="already holds"):
        snapshots.restore(runtime, first["id"], TOWER, tower.scope)
    with pytest.raises(snapshots.Refused, match="different rig"):
        snapshots.restore(runtime, first["id"], RESET, reset.scope)
    with pytest.raises(snapshots.Refused, match="no snapshot"):
        snapshots.restore(runtime, "20260101-000000-abcd", TOWER, tower.scope)


def test_rows_that_no_snapshot_holds_are_never_removed(runtime):
    tower = bank(runtime, TOWER)
    saved = snapshots.save(runtime, TOWER, tower.scope, label="loop A")
    tower.remember("late", "Written after the copy", launch_id="c" * 32)
    with pytest.raises(snapshots.Refused, match="changed while"):
        snapshots._replace(runtime, tower.scope, saved["digests"], None)
    assert len(tower.memories()) == 2 and tower.list()


def test_a_review_under_way_blocks_a_change(runtime):
    tower = bank(runtime, TOWER)
    launch = "d" * 32
    (runtime / "skill_runs" / launch).mkdir(parents=True)
    (runtime / "skill_runs" / launch / "report.json").write_text(json.dumps({"profile": "tower"}))
    (runtime / "agent/reflections" / launch).mkdir(parents=True)
    status = runtime / "agent/reflections" / launch / "status.json"
    status.write_text(json.dumps({"status": "reviewing", "updated_at": time.time()}))
    with pytest.raises(snapshots.Refused, match="review of run dddddddd"):
        snapshots.start_fresh(runtime, TOWER, tower.scope, label="loop A")
    assert tower.list() and snapshots.reviewing(runtime, "reset") == []
    status.write_text(json.dumps({"status": "completed"}))
    assert snapshots.start_fresh(runtime, TOWER, tower.scope, label="loop A")["removed"]


def test_a_bank_from_another_runtime_joins_this_index(runtime, tmp_path):
    other = tmp_path / "sim"
    bank(other, TOWER).save("assemble", source=SOURCE, summary="Refined elsewhere")
    saved = snapshots.save(runtime, TOWER, bank(other, TOWER).scope, label="sim-refined", source=other)
    assert saved["source_runtime"] == str(other) and saved["skills"]["assemble"]["revision"] == 1
    assert bank(runtime, TOWER).list()["assemble"]["revision"] == 2  # the live bank is only read from elsewhere
    assert snapshots.listing(runtime)[0]["label"] == "sim-refined"
