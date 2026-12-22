"""The test set a design session shows its agent: what runs after a change and how it is summed up.

No simulator here: the trials themselves are stood in for, since
``test_table_backend`` and ``test_backend_sim`` cover what one trial does.
"""

import base64
import json
import threading
import time

import numpy as np
import pytest

from dfc_skill_server import design_trials, sim_trials
from dfc_skill_server.design_trials import DesignTrials, digest, roots


def program(name, source="def run(robot):\n    yield\n", revision=1):
    import hashlib

    return {"name": name, "revision": revision, "source": source,
            "digest": hashlib.sha256(source.encode()).hexdigest()}


def result(seed, *, passed=False, ended=None, layers=(6, 0, 0), programs=()):
    return {"seed": seed, "passed": passed, "ended": ended, "seconds": 30., "wall_s": 20.,
            "score": {"per_layer": list(layers), "tower": passed},
            "programs": [{"name": name, "revision": 1, "ok": ok, "stage": None if ok else "run",
                          "error": None if ok else "boom", "seconds": seconds, "wall_s": 1., "results": results}
                         for name, ok, seconds, results in programs]}


def summary(skill, programs, results):
    passed = sorted(r["seed"] for r in results if r["passed"])
    return {"identity": {"skill": skill, "interface": "i", "image": "img",
                         "programs": [{k: p[k] for k in ("name", "revision", "digest")} for p in programs]},
            "cancelled": False, "of": len(results), "trials": len(results), "passed": len(passed),
            "passed_seeds": passed, "simulated_s": 30. * len(results), "wall_s": 12.,
            "results": {str(r["seed"]): r for r in results}}


def test_a_change_is_tried_as_what_it_is_part_of():
    steps = {"build": ["edges", "assemble"], "all": ["build", "finish"], "other": ["edges"]}
    assert roots("edges", steps) == ["all", "other"]   # through build, and directly
    assert roots("build", steps) == ["all"]
    assert roots("all", steps) == ["all"]
    assert roots("prepare", steps) == ["prepare"]      # used by nothing: tried on its own


def test_the_digest_says_what_ended_how_and_what_changed():
    programs = [program("edges"), program("crown")]
    moved, idle = ("edges", True, 40., {}), ("crown", True, 0.01, {"status": "nothing to do"})
    results = [result(0, passed=True, layers=(3, 3, 3), programs=[moved, idle]),
               result(1, programs=[moved, idle]), result(2, layers=(7, 0, 0), programs=[moved, idle]),
               result(3, ended="edges: workspace_gate: row 372 (3.72 s): within 55 mm",
                      programs=[("edges", False, 3.7, {})]),
               result(4, ended="edges: workspace_gate: row 81 (0.81 s): within 12 mm",
                      programs=[("edges", False, .8, {})])]
    before = {"passed": 2, "passed_seeds": [1, 4], "programs": [{"name": "edges", "revision": 0}]}
    best = {"passed": 3, "passed_seeds": [0, 1, 4], "programs": [{"name": "edges", "revision": 7}]}
    report = digest(summary("build", programs, results), before, best)

    assert (report["passed"], report["layouts"], report["passed_layouts"]) == (1, 5, [0])
    assert report["before"]["passed"] == 2 and report["best"]["passed"] == 3
    assert (report["newly_passing"], report["newly_failing"]) == ([0], [1, 4])
    # Two refusals that differ only in their numbers are one kind of ending.
    kinds = [(ending["trials"], ending["layouts"]) for ending in report["endings"]]
    assert kinds == [(3, [0, 1, 2]), (2, [3, 4])]
    assert report["endings"][0]["flat_blocks_per_layer"] == {"[3, 3, 3]": 1, "[6, 0, 0]": 1, "[7, 0, 0]": 1}
    assert "row 372" in report["endings"][1]["ended"]
    edges, crown = report["per_program"]
    assert (edges["ran_in"], edges["failed_in"], edges["returned_without_moving_in"]) == (5, 2, 0)
    assert (crown["ran_in"], crown["returned_without_moving_in"]) == (3, 3)
    assert crown["results"] == [{"trials": 3, "results": json.dumps({"status": "nothing to do"})}]
    assert [example["layout"] for example in report["examples"]] == [0, 3]
    assert report["examples"][1]["programs"][0]["error"] == "boom"
    json.dumps(report, allow_nan=False)
    # A best that is no better than now, or is the result just before, is not repeated.
    assert "best" not in digest(summary("build", programs, results), before, before)


@pytest.fixture
def launch():
    setup = sim_trials.Setup("img", {"parameters": {"block": 1}, "rate_hz": 100.}, {}, {"digest": "i"}, None, [],
                             identity={"interface": "i", "image": "img", "profile": "p"})
    return sim_trials.Launch(setup)


def stand_in(monkeypatch, *, gate=None):
    """Trials whose outcome is written in the program: it passes the seeds below the number in its source."""
    runs = []
    monkeypatch.setattr(sim_trials, "piles", lambda parameters, seeds, folder, **_: {
        seed: None if seed == 3 else [[0.] * 7] for seed in seeds})

    def run(setup, layouts, *, jobs, on_result=lambda r: None, stopped=None, **_):
        runs.append(setup.identity["skill"])
        if gate is not None:
            while not gate.is_set():
                if stopped():
                    return {"cancelled": True, "results": {}}
                time.sleep(.01)
        limit = int(setup.programs[0]["source"].split("#")[1])
        results = [result(seed, passed=seed < limit, programs=[(p["name"], True, 5., {}) for p in setup.programs])
                   for seed in layouts]
        for one in results:
            on_result(one)
        return summary(setup.identity["skill"], setup.programs, results)

    monkeypatch.setattr(sim_trials, "run", run)
    return runs


def test_each_change_is_set_beside_the_one_before(tmp_path, launch, monkeypatch):
    runs = stand_in(monkeypatch)
    trials = DesignTrials(tmp_path, launch, seeds=6, jobs=2, test="preliminary", scope="agent-a")
    assert sorted(trials.ready()) == [0, 1, 2, 4, 5]  # seed 3 never settles and is left out for good

    trials.start([("build", [program("edges", "#2#")])])
    assert trials.wait(time.monotonic() + 10)
    [first] = trials.report()
    assert (first["status"], first["passed"], first["layouts"]) == ("finished", 2, 5) and "before" not in first

    trials.start([("build", [program("edges", "#5#", revision=2)])])
    assert trials.wait(time.monotonic() + 10)
    [second] = trials.report()
    assert second["passed"] == 4 and second["before"]["passed"] == 2
    assert second["before"]["programs"] == [{"name": "edges", "revision": 1}]
    assert (second["newly_passing"], second["newly_failing"]) == ([2, 4], [])

    # Fewer passes than before is shown, with what was lost and the best so far. Nothing is refused.
    trials.start([("build", [program("edges", "#1#", revision=3)])])
    trials.wait(time.monotonic() + 10)
    [third] = trials.report()
    assert third["passed"] == 1 and third["before"]["passed"] == 4 and third["newly_failing"] == [1, 2, 4]
    assert "best" not in third  # the best so far is the result just before

    # The same programs again are not simulated again.
    trials.start([("build", [program("edges", "#2#")])])
    trials.wait(time.monotonic() + 10)
    [again] = trials.report()
    assert len(runs) == 3 and again["passed"] == 2 and "tried on this set before" in again["note"]
    assert again["before"]["passed"] == 1 and again["best"]["passed"] == 4

    # Another agent's skill of the same name has no history here.
    other = DesignTrials(tmp_path, launch, seeds=6, jobs=2, test="preliminary", scope="agent-b")
    other.start([("build", [program("edges", "#5#", revision=9)])])
    other.wait(time.monotonic() + 10)
    assert "before" not in other.report()[0] and len(runs) == 3  # the result itself is shared: same programs
    trials.close(), other.close()


def test_a_newer_change_calls_off_the_set_still_running(tmp_path, launch, monkeypatch):
    gate = threading.Event()
    runs = stand_in(monkeypatch, gate=gate)
    trials = DesignTrials(tmp_path, launch, seeds=4, jobs=2, test="preliminary")
    [old] = trials.start([("build", [program("edges", "#1#")])])
    deadline = time.monotonic() + 10
    while old.state != "running" and time.monotonic() < deadline:
        time.sleep(.01)
    assert not trials.wait(time.monotonic() + .1)  # a deadline ends the wait, not the set
    assert trials.report()[0]["status"] == "running"

    [new] = trials.start([("build", [program("edges", "#2#", revision=2)])])
    assert old.state == "called off"
    gate.set()
    assert trials.wait(time.monotonic() + 10) and new.state == "finished"
    assert "before" not in trials.report()[0] and runs == ["build", "build"]  # a set called off leaves no result
    trials.close()
    with pytest.raises(RuntimeError):
        trials.start([("build", [program("edges", "#3#")])])


def test_a_check_is_one_layout_and_ends_at_the_rows_asked_for(tmp_path, launch, monkeypatch):
    stand_in(monkeypatch)
    seen = {}

    def trial(setup, seed, blocks, log=None, picture=None):
        seen.update(seed=seed, rows=setup.rows, hold_s=setup.hold_s)
        return {"seed": seed, "passed": False, "ended": "edges: timeout: still commanding after 3 s of motion",
                "seconds": 4., "score": {"per_layer": [5, 0, 0], "tower": False, "max_tilt_deg": float("nan")},
                "programs": [{"name": "edges", "revision": 1, "ok": False, "stage": "timeout",
                              "error": "still commanding after 3 s of motion", "seconds": 3., "wall_s": 2.,
                              "results": {"found": 9}}]}

    monkeypatch.setattr(sim_trials, "trial", trial)
    trials = DesignTrials(tmp_path, launch, seeds=6, jobs=2, test="preliminary")
    report = trials.check("edges", [program("edges")], 300)
    assert seen == {"seed": 0, "rows": 300, "hold_s": design_trials.CHECK_HOLD_S}
    assert report["ok"] and report["rows"] == 300 and report["layout"] == 0
    assert report["programs"] == [{"name": "edges", "ok": True, "seconds": 3., "results": {"found": 9},
                                   "stopped_at_rows": 300}]
    trials.close()


def test_the_picture_shows_one_table_of_each_commonest_ending(tmp_path):
    import cv2

    results = [result(seed, ended=None if seed < 3 else "edges: run: boom") for seed in range(5)]
    for seed in (1, 3):  # not every trial left a picture
        cv2.imwrite(str(tmp_path / f"end-{seed}.jpg"), np.full((72, 128, 3), 40 * seed, np.uint8))
    data = design_trials.sheet(summary("build", [program("edges")], results), tmp_path)
    picture = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)
    assert picture.shape == (360, 1280, 3)  # two tiles side by side
    assert design_trials.sheet(summary("build", [program("edges")], results), tmp_path / "none") is None
