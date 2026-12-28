"""The population of simulator variants, what replays them and the agent's tools, without a simulator, a model or a robot."""

import json
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from dfc_skill_server import variant_agent, variant_runs
from dual_flexiv_control.real2sim import fidelity_reports, tower_world, variants

KNOWN = {"physics": {"wood_friction": .5, "pad_friction": 1.}, "light": {"ambient": .06}}
LAUNCHES = [letter * 32 for letter in "abcd"]
POSES = [[0., 0., .015, 1., 0., 0., 0.]]


def replay(folder, iou, dists=.2, *, basis=None, same=True):
    folder.mkdir(parents=True, exist_ok=True)
    jaw = {"gripped": "width", "kept": "width", "width_mm": 45., "force_n": 25.}
    (folder / "report.json").write_text(json.dumps({
        "launch": folder.name, "task": "tower", "sim": {"basis": basis or variants.basis(POSES)},
        "recording": {"seconds": 10., "started": 1.}, "summary": {"grasps": 1},
        "start": {"poses": POSES, "blocks": 1, "of": 1, "wood_accounted_for": 1.},
        "spans": [{"kind": "grasp", "t0": 0., "t1": 9., "side": "right", "same_outcome": same, "jaw": {"real": jaw, "sim": jaw}}]}))
    (folder / "bodies.npz").write_bytes(b"x")
    np.savez(folder / "iou.npz", t=np.arange(3.), iou=np.full(3, iou), dists=np.full(3, dists), objects="wooden block")


@pytest.fixture
def population(tmp_path):
    (tmp_path / "agent").mkdir(mode=0o700)
    made = variants.Population(tmp_path)
    for launch in LAUNCHES:
        replay(fidelity_reports.folder(tmp_path) / launch, .7)
        replay(made.run(0, 0, launch), .7)
    return made


def score(population, number, ious, dists=.2):
    for launch, iou in zip(LAUNCHES, ious):
        replay(population.run(number, 0, launch), iou, dists)


def test_a_variant_is_its_parents_settings_with_its_own_over_them(population):
    first = population.branch(0, "wood slides more", {"physics": {"wood_friction": .3}}, KNOWN, None)
    second = population.branch(first["id"], "and a darker room", {"light": {"ambient": .02}}, KNOWN, None)
    assert second["settings"] == {"physics": {"wood_friction": .3}, "light": {"ambient": .02}} and second["parent"] == 1
    back = population.branch(second["id"], "the wood was right", {"physics": {"wood_friction": .5}}, KNOWN, None)
    assert back["settings"]["physics"] == {}            # the simulator's own value is no setting
    for wrong in ({"physics": {"gravity": 1.}}, {"physics": {"wood_friction": -1.}}, {"camera": {}},
                  {"physics": {"wood_friction": float("nan")}}, {"physics": {"wood_friction": True}}):
        with pytest.raises(ValueError):
            population.branch(0, "no", wrong, KNOWN, None)
    with pytest.raises(ValueError, match="variant 1"):
        population.branch(0, "the same again", {"physics": {"wood_friction": .3}}, KNOWN, None)


def test_the_leader_has_the_highest_overlap_and_among_equals_the_likest_pictures(population):
    better, level, partly = (population.branch(0, f"idea {n}", {"physics": {"wood_friction": n}}, KNOWN, None)["id"]
                             for n in (.1, .2, .3))
    assert population.leader() == 0
    score(population, better, [.80, .81, .79, .80], dists=.3)
    assert population.leader() == better                # overlap comes first, whatever the pictures look like
    score(population, level, [.82, .78, .80, .795], dists=.1)
    assert population.leader() == level                 # behind by less than chance: the pictures decide
    score(population, partly, [.95, .95])
    assert population.leader() == level                 # not tested on every rollout
    population.prune(level, "made up for another error", None)
    assert population.leader() == better
    population.revive(level)
    assert population.leader() == level
    with pytest.raises(ValueError):
        population.prune(0, "no", None)


def test_a_score_from_another_simulator_or_start_does_not_count(population):
    replay(population.run(0, 0, LAUNCHES[0]), .9, basis="other")
    assert set(population.scores(0)) == set(LAUNCHES[1:])
    runs = variant_runs.Runs(population, population.runtime, idle=lambda: True)
    assert runs.missing([0], LAUNCHES, 1) == [(0, 0, LAUNCHES[0])]


def test_replays_stop_when_a_rollout_starts_and_start_again_after_it(population, tmp_path):
    marks = tmp_path / "started"
    program = ("import sys, time\nopen(sys.argv[1], 'a').write('x')\n"
               "time.sleep(60 if len(open(sys.argv[1]).read()) == 1 else 0)")
    rig = iter([True, True, False, False])
    runs = variant_runs.Runs(population, tmp_path, idle=lambda: next(rig, True) if marks.exists() else True, quiet_s=0.)
    began = time.monotonic()
    runs._until_done(lambda: [[sys.executable, "-c", program, marks]])
    assert marks.read_text() == "xx" and time.monotonic() - began < 30


def test_a_skill_server_that_does_not_answer_is_not_idle():
    assert variant_runs.rig_idle("http://127.0.0.1:9/status") is False


def test_a_variants_settings_reach_every_world_of_a_process(population, monkeypatch):
    from test_sim_agent import PARAMETERS

    monkeypatch.setenv("DFC_SIM_LOOK", "")
    blocks = [[0., 0., .015, 0.]]
    assert not {"physics", "light"} & set(tower_world.world_spec(PARAMETERS, blocks))
    made = population.branch(0, "x", {"physics": {"wood_friction": .3}, "light": {"ambient": .02}}, KNOWN, None)
    monkeypatch.setenv(tower_world.SETTINGS_ENV, str(population._path(made["id"])))
    spec = tower_world.world_spec(PARAMETERS, blocks, physics={"pad_friction": .1})
    assert spec["physics"] == {"wood_friction": .3, "pad_friction": .1} and spec["light"] == {"ambient": .02}


class FakeRuns:
    """Replays that score what the test says a wood friction scores."""

    def __init__(self, population):
        self.population, self.runtime, self.datasets, self.forgot = population, population.runtime, None, []

    def wait_idle(self):
        pass

    def replay(self, numbers, launches, repeats):
        for number in numbers:
            friction = self.population.get(number)["settings"]["physics"].get("wood_friction", .5)
            for launch in launches:
                replay(self.population.run(number, 0, launch), .7 + (.5 - friction) / 2)
        return []

    def forget(self, number):
        self.forgot.append(number)

    def show_leader(self):
        best = self.population.leader()
        self.population.lead(best)
        return best


def test_a_session_grows_tests_and_prunes_and_its_best_variant_leads(population, tmp_path, monkeypatch):
    from dfc_skill_server import fidelity

    (tmp_path / "agent" / "profiles.json").write_text(json.dumps({"profiles": {"claude": {"agent": "fable"}}}))
    monkeypatch.setattr(fidelity, "find", lambda *_: {"episode": {"instruction": "Build a tower."}})
    monkeypatch.setattr(variant_agent, "known", lambda: KNOWN)
    monkeypatch.setattr(variant_agent.code_mcp, "server", __import__("contextlib").contextmanager(lambda workspace: iter([workspace])))
    said = {}

    def drive(agent, prompt, workspace, **options):
        said.update(agent=agent, prompt=prompt, **options)
        call = workspace.call
        call("branch", parent="0", idea="wood slides more", settings='{"physics": {"wood_friction": 0.3}}')
        call("branch", parent="0", idea="wood grips more", settings='{"physics": {"wood_friction": 0.7}}')
        tested = call("test", variants="[1, 2]", launches="all", repeats="1")
        assert [row["against_parent"]["iou"]["gain"] for row in tested["variants"]] == [.1, -.1]
        call("prune", variant="2", reason="worse on every rollout")
        with pytest.raises(ValueError):
            call("finish", summary="done", findings='[{"t": 1}]')
        chunk = call("interactions", launch=LAUNCHES[0], variant="1")["chunks"][0]
        assert chunk["iou"] == .8 and chunk["real"]["gripped"] == "width"
        call("write_notes", text="Try less friction on the table next.")
        call("finish", summary="Wood slid too little.", findings='[{"t": 3.5, "saw": "stopped early", "cause": "friction"}]')
        return {"usage": {"cost_usd": 1.}}

    options = SimpleNamespace(runtime=tmp_path, datasets=tmp_path, profile="claude", budget_usd=2., hours=1.)
    row = variant_agent.process(options, {"launch_id": LAUNCHES[0], "task": "tower"}, drive=drive, runs=FakeRuns(population))
    assert (row["status"], row["leader_before"], row["leader_after"]) == ("completed", 0, 1) and row["findings"][0]["t"] == 3.5
    assert said["agent"] == "fable" and said["budget_usd"] == 2. and "Build a tower." in said["prompt"]
    assert population.state()["notes"].startswith("Try") and population.summary()[2]["pruned"]["reason"] == "worse on every rollout"


def test_a_rollout_waits_for_its_session_until_there_is_one(population, tmp_path):
    ledger = tmp_path / "skill_runs" / "ledger.jsonl"
    ledger.parent.mkdir()
    rows = [{"launch_id": "a" * 32, "task": "tower", "t": 5.}, {"launch_id": "b" * 32, "task": "tower", "t": 15.},
            {"launch_id": "c" * 32, "task": "tower", "t": 16., "dry_run": True}]
    ledger.write_text("\n".join(map(json.dumps, rows)) + '\n{"launch_id": "half')
    sessions = variant_agent.Sessions(population)
    assert [row["launch_id"] for row in sessions.pending(10.)] == ["b" * 32]
    sessions.write("b" * 32, status="working")
    assert sessions.pending(10.)                        # the service was restarted in the middle of it
    sessions.write("b" * 32, status="completed")
    assert not sessions.pending(10.)


def test_a_session_whose_model_never_came_is_tried_again(population, tmp_path, monkeypatch):
    from dfc_skill_server import fidelity

    (tmp_path / "agent" / "profiles.json").write_text(json.dumps({"profiles": {"claude": {"agent": "fable"}}}))
    monkeypatch.setattr(fidelity, "find", lambda *_: {"episode": {}})
    monkeypatch.setattr(variant_agent, "known", lambda: KNOWN)

    def drive(*_, on_event, **__):
        on_event({"type": "agent_message", "text": "Credit balance is too low"})
        raise variant_agent.code_agents.AgentError("Claude Code session failed")

    options = SimpleNamespace(runtime=tmp_path, datasets=tmp_path, profile="claude", budget_usd=2., hours=1.)
    row = variant_agent.process(options, {"launch_id": LAUNCHES[0], "task": "tower"}, drive=drive, runs=FakeRuns(population))
    assert row["status"] == "waiting" and "Credit balance" in row["reason"]
    from dual_flexiv_control.dashboard import cap_variants

    assert "will try again" in cap_variants.findings(row)


def test_the_page_shows_the_family_and_takes_a_finding_to_its_moment(population):
    from dual_flexiv_control.dashboard import cap_variants

    child = population.branch(0, "slides <more>", {"physics": {"wood_friction": .3}}, KNOWN, None)["id"]
    score(population, child, [.8, .8])
    population.prune(child, "worse elsewhere", None)
    population.publish()
    shown = cap_variants.family(cap_variants.read(population.runtime, None)["population"])
    assert "Variant 0 · leads" in shown and "Variant 1 · pruned" in shown and "slides &lt;more&gt;" in shown
    assert "on 2 of 4 rollouts" in shown and "+0.100 IoU against 0" in shown and "wood friction 0.3" in shown
    found = cap_variants.findings({"status": "completed", "summary": "s", "leader_before": 0, "leader_after": 1,
                                   "findings": [{"t": 83.5, "saw": "<b>slid", "cause": "friction"}]})
    assert 'data-seek="83.50"' in found and "1:23" in found and "&lt;b&gt;slid" in found and "took the lead" in found
