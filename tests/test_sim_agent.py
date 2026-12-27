"""The sim agent's store, its tools and its trigger, without Docker, Codex or a robot."""

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")

from dfc_skill_server import sim_agent
from dfc_skill_server.designs import DesignStore
from dfc_skill_server.server import SkillServer

from dual_flexiv_control.real2sim import layouts, tower_world

try:
    tower_world.sim_python()
    SIMULATOR = True
except tower_world.SimulatorMissing:
    SIMULATOR = False
needs_simulator = pytest.mark.skipif(not SIMULATOR, reason="RoboSimStudio is not installed (~/dfc-sim/.venv)")

LAUNCH = "0123456789abcdef0123456789abcdef"
TASK = "jenga_tower_bimanual"
PARAMETERS = {
    "side": "right", "image_size": [1280, 720], "baseline_m": .12, "gripper_max_open_m": .1,
    "block_size_m": [.15, .05, .03],
    "T_flange_tcp": [[1., 0, 0, 0], [0, 1., 0, 0], [0, 0, 1., .19], [0, 0, 0, 1]],
    "K": [[990., 0, 667.], [0, 990., 344.], [0, 0, 1]],
    "T_base_camera": [[-.0061, -.7071, .7071, .1394], [-.7071, -.4969, -.5031, .3449],
                      [.7071, -.5031, -.4969, -.0522], [0, 0, 0, 1]],
    "table": {"pose": [[.0001, .9999, -.0134, .6507], [-.7104, .0095, .7037, .0069],
                       [.7038, .0095, .7104, -.3079], [0, 0, 0, 1]], "size": [1.6, .96, .1]},
}
SOURCE = "def generate(rng, scene, enabled):\n    return [[0., 0., .015, 0.]]\n"
AXES = [{"name": "position", "varies": "where each block lies", "range": "anywhere in reach",
         "reasoning": "the task names no starting place"}]


def frame(value=90):
    return np.full((72, 128, 3), value, dtype=np.uint8)


@pytest.fixture
def store(tmp_path):
    (tmp_path / "agent").mkdir(mode=0o700)
    store = layouts.Store(tmp_path)
    store.write_rollout(LAUNCH, {"task": TASK, "profile": TASK, "started": 100., "instruction": "Build a tower.",
                                 "parameters": PARAMETERS},
                        {"static_left": frame(), "static_right": frame(60), "../bad": frame()},
                        np.full((72, 128), .8, dtype=np.float32))
    return store


@pytest.fixture
def fake_samples(monkeypatch):
    """Stand in for the sandbox, the physics and the renderer."""
    calls = []

    def sample(image, source, parameters, seed, enabled, *, picture=True):
        calls.append((seed, sorted(enabled)))
        if "boom" in source:
            raise ValueError("initial overlap of block0, block1")
        result = {"seed": seed, "blocks": [[0., 0., .015, 1., 0., 0., 0.]], "report": {"came_to_rest": True}}
        if picture:
            result["jpeg"] = layouts._jpeg(frame(120))
        return result

    monkeypatch.setattr(layouts, "sample", sample)
    return calls


def test_rollout_record_keeps_frames_private_and_lists_pending(store):
    meta = store.launch(LAUNCH)
    assert meta["cameras"] == ["static_left", "static_right"] and meta["depth"] is True
    assert store.frame(LAUNCH, "static_left")[:2] == b"\xff\xd8"
    assert store.frame(LAUNCH, "depth")[:2] == b"\xff\xd8"
    with pytest.raises(ValueError):
        store.frame(LAUNCH, "../launch")
    assert store.rollout(LAUNCH).stat().st_mode & 0o077 == 0
    assert store.pending(0.) == [LAUNCH] and store.pending(200.) == []
    store.set_status(LAUNCH, status="no_prompt")
    assert store.pending(0.) == [LAUNCH]
    store.set_status(LAUNCH, status="completed")
    assert store.pending(0.) == []


def test_an_axis_the_operator_switched_off_stays_off(store):
    first = store.save(TASK, SOURCE, AXES, LAUNCH, "first")
    assert first["revision"] == 1 and store.enabled(TASK) == ["position"]
    store.set_enabled(TASK, "position", False)
    stacked = {"name": "stacked", "varies": "blocks resting on others", "range": "up to two",
               "reasoning": "seen in the rollout"}
    second = store.save(TASK, SOURCE, [*AXES, stacked], "f" * 32, "second")
    assert second["revision"] == 2 and store.enabled(TASK) == ["stacked"]
    position = next(a for a in second["axes"] if a["name"] == "position")
    assert position["launch_id"] == LAUNCH and position["revision"] == 1
    # Dropping a refused axis does not erase the refusal.
    third = store.save(TASK, SOURCE, [stacked], "e" * 32, "third")
    assert {a["name"]: a["enabled"] for a in third["axes"]} == {"stacked": True, "position": False}
    with pytest.raises(ValueError):
        store.save(TASK, SOURCE, [{**stacked, "name": "Not A Name"}], LAUNCH, "bad")


def test_scene_facts_and_overlapping_layouts_are_refused_before_the_simulator():
    facts = layouts.scene_facts(PARAMETERS)
    assert facts["table_size_uv_m"] == [1.6, .96] and set(facts["arm_base_uv"]) == {"left", "right"}
    with pytest.raises(layouts.WorldUnavailable):
        layouts.scene_facts({"table": {"size": [1, 1, .1]}})
    size = PARAMETERS["block_size_m"]
    flat = [0., 0., .015, 1., 0., 0., 0.]
    assert layouts.overlap(flat, [0., .2, .015, 1., 0., 0., 0.], size) < 0          # apart
    assert layouts.overlap(flat, [0., 0., .045, 1., 0., 0., 0.], size) <= 1e-9      # one resting on the other
    assert layouts.overlap(flat, [0., .01, .015, 1., 0., 0., 0.], size) > .02       # pushed into each other
    with pytest.raises(ValueError, match="overlap of block0 and block1"):
        layouts.check_overlaps(PARAMETERS, [[0., 0., .015, 0.], [0., .01, .015, 0.]])
    with pytest.raises(ValueError, match="overlap"):
        layouts.settle(PARAMETERS, [[0., 0., .015, 0.], [0., .01, .015, 0.]])    # refused without a simulator
    with pytest.raises(ValueError):
        layouts.check_layout([[0., 0., float("nan"), 0.]])


@needs_simulator
def test_a_dropped_block_comes_to_rest_on_the_one_below():
    blocks, report = layouts.settle(PARAMETERS, [[0., 0., .015, 0.], [0., 0., .05, .5]])
    assert report["came_to_rest"] and report["off_table"] == 0
    assert blocks[1][2] == pytest.approx(.045, abs=.002)


def test_the_link_passes_joints_and_only_unseen_camera_frames(tmp_path):
    link = tower_world.link()
    out, back = link.Joints(tmp_path, create=True), link.Joints(tmp_path)
    assert back.read() is None                                   # nothing reported yet
    out.write({"left": np.arange(7.), "right": np.arange(7.) + 10})
    assert back.read()["right"].tolist() == (np.arange(7.) + 10).tolist()
    assert back.read(max_age_s=-1.) is None                      # too old to act on
    writer, reader = link.Frames(tmp_path, (8, 4), create=True), link.Frames(tmp_path, (8, 4))
    assert reader.read() is None
    writer.write(np.full((4, 8, 3), 7, np.uint8), np.full((4, 8, 3), 9, np.uint8), np.full((4, 8), .5, np.float32))
    pair = reader.read()
    assert pair["left"][0, 0, 0] == 7 and pair["right"][0, 0, 0] == 9 and reader.read() is None
    assert link.server(tmp_path) is None                         # nobody serves this folder
    link.announce(tmp_path, port=1)
    assert link.server(tmp_path)["port"] == 1


def test_the_fingertips_end_just_past_the_tool_centre_on_a_block_and_reach_further_as_the_hand_closes():
    import sys

    sys.path.insert(0, str(tower_world.CLIENT))
    from dfc_sim_world import robot

    shut, block, wide = (float(robot.pad_reach(gap / 2) + robot.PAD_HALF[2]) for gap in (0., .05, .1))
    # On a 50 mm block the pads end 3.5 mm past the tool centre point, as measured on the rig (robot.PAD_SHORT).
    assert shut == pytest.approx(.0048, abs=5e-4) and block == pytest.approx(.0035, abs=5e-4) and wide < -.0095
    fitted = np.polyval([*robot._reach_polynomial(.1)[::-1], 0.], np.linspace(0., .05, 50))
    assert np.abs(fitted - (robot.pad_reach(np.linspace(0., .05, 50)) - robot.pad_reach(0.))).max() < 1e-4


def test_finish_saves_a_checked_revision_or_records_no_change(store, fake_samples):
    work = sim_agent.SimWorkspace(store, store.launch(LAUNCH), "sha256:" + "0" * 64)
    facts = work.call("rollout")
    assert facts["generator"] is None and facts["cameras"] == ["static_left", "static_right", "depth"]
    assert facts["task_description"] == "Build a tower."
    with pytest.raises(ValueError, match="nothing covers"):
        work.call("finish", covered="true", summary="fine")
    with pytest.raises(ValueError, match="overlap"):
        work.call("finish", covered="false", summary="x", source="boom", axes=json.dumps(AXES))
    assert store.generator(TASK) is None
    assert "samples_left" in work.call("sample", seed="3", source=SOURCE)
    assert work.call("view_sample", seed="3")[:2] == b"\xff\xd8"
    del fake_samples[:]
    assert work.call("finish", covered="false", summary="Blocks can lie anywhere.", source=SOURCE,
                     axes=json.dumps(AXES)) == "Saved revision 1."
    # Every sample seed with all axes on, then once with each axis off.
    assert fake_samples == [(0, ["position"]), (1, ["position"]), (2, ["position"]), (3, ["position"]), (0, [])]
    assert work.result == {"covered": False, "summary": "Blocks can lie anywhere.", "revision": 1,
                           "added": ["position"]}
    assert len(store.samples(TASK, 1)) == 4
    with pytest.raises(ValueError, match="Already submitted"):
        work.call("rollout")
    again = sim_agent.SimWorkspace(store, store.launch(LAUNCH), "sha256:" + "0" * 64)
    assert again.call("read_generator") == SOURCE
    assert again.call("finish", covered="true", summary="Same kind of pile.") == "Recorded. Nothing changed."
    assert again.result["covered"] is True and store.generator(TASK)["revision"] == 1


def test_no_prompt_means_no_run_and_a_saved_prompt_runs_once(store, fake_samples, monkeypatch, tmp_path):
    options = SimpleNamespace(runtime=tmp_path, image="dfc-policy:agent")
    monkeypatch.setattr(sim_agent.codebox, "resolve_image", lambda name: "sha256:" + "0" * 64)
    seen = []

    def drive(agent, prompt, server, **kwargs):
        seen.append((prompt, kwargs))
        workspace.call("finish", covered="false", summary="New pile.", source=SOURCE, axes=json.dumps(AXES))
        return {"summary": "done", "usage": {"models": ["gpt-6.3-astra"]}}

    workspace = None
    original = sim_agent.SimWorkspace

    def capture(*args, **kwargs):
        nonlocal workspace
        workspace = original(*args, **kwargs)
        return workspace

    monkeypatch.setattr(sim_agent, "SimWorkspace", capture)
    assert sim_agent.process(options, LAUNCH, drive=drive)["status"] == "no_prompt"
    assert not seen and store.pending(0.) == [LAUNCH]
    prompt = tmp_path / "agent" / "sim_prompt.txt"
    prompt.write_text("Operator policy.")
    prompt.chmod(0o600)
    row = sim_agent.process(options, LAUNCH, drive=drive)
    assert row["status"] == "completed" and row["revision"] == 1 and row["added"] == ["position"]
    text, kwargs = seen[0]
    assert text.startswith("Operator policy.\n\n") and "Build a tower." in text
    assert kwargs["instruction"] == sim_agent._INSTRUCTION and kwargs["model"] == "gpt-6.3-astra"
    assert sim_agent.process(options, LAUNCH, drive=drive) == row and len(seen) == 1


def test_a_real_launch_hands_its_first_frames_to_the_store(tmp_path, monkeypatch):
    (tmp_path / "agent").mkdir(mode=0o700)
    server = SimpleNamespace(runtime_dir=str(tmp_path))
    shot = SimpleNamespace(valid=np.ones((72, 128), bool), depth_m=np.full((72, 128), .7, np.float32))
    observation = {"observation.images.static_left": frame(), "observation.state": np.zeros(14),
                   "scene_depth": lambda: shot}
    entry = SimpleNamespace(task=TASK, name=TASK)
    resolution = SimpleNamespace(parameters=PARAMETERS)
    episode = SimpleNamespace(instruction="Build a tower.")

    def start(hello):
        SkillServer._first_frames(server, LAUNCH, hello, entry, resolution, episode, observation, 5.)
        for thread in threading.enumerate():
            if thread.name == "sim-first-frames":
                thread.join(5)

    start({"dry_run": True})
    monkeypatch.setenv("DFC_SIM_WORLD", "/tmp/world.json")
    start({})
    assert not (tmp_path / "agent" / "sim").exists()  # dry runs and simulated tables are not evidence
    monkeypatch.delenv("DFC_SIM_WORLD")
    start({})
    store = layouts.Store(tmp_path)
    meta = store.launch(LAUNCH)
    assert meta["task"] == TASK and meta["instruction"] == "Build a tower." and meta["depth"] is True
    assert meta["parameters"]["block_size_m"] == [.15, .05, .03] and meta["started"] == 5.
    assert time.time() - store.rollout(LAUNCH).stat().st_mtime < 60


def test_sim_tab_shows_axes_with_evidence_and_switches_one_off(store, monkeypatch, tmp_path):
    import asyncio

    nicegui = pytest.importorskip("nicegui")
    from dual_flexiv_control.dashboard import cap, cap_library, cap_sim, skill_panel

    async def io_bound(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    base = "http://localhost:28100"
    status = {"serving_backend": "dfc-skill-server", "runtime_dir": str(tmp_path)}
    monkeypatch.setattr(nicegui.run, "io_bound", io_bound)
    monkeypatch.setattr(nicegui.ui, "notify", lambda *a, **kw: None)
    monkeypatch.setattr(cap_sim, "_runtime_dir", lambda: str(tmp_path))
    monkeypatch.setattr(cap_library, "_runtime_dir", lambda: str(tmp_path))
    monkeypatch.setattr(skill_panel, "get", lambda *_: (200, status))
    client = nicegui.Client(nicegui.ui.page("/cap"))
    try:
        with client:
            view = cap_sim.SimView(base)

            def text():
                return " ".join(getattr(e, "content", "") or "" for e in client.elements.values())

            asyncio.run(view.update(status))
            assert "No environment generator yet" in text() and "Waiting" in text()
            store.save(TASK, SOURCE, AXES, LAUNCH, "Blocks can lie <anywhere>.")
            store.save_samples(TASK, 1, {0: layouts._jpeg(frame(120))})
            store.set_status(LAUNCH, status="completed", covered=False, revision=1, added=["position"],
                             summary="Blocks can lie <anywhere>.")
            asyncio.run(view.update(status))
            shown = text()
            assert "Generator revision <b>1</b>" in shown and "&lt;anywhere&gt;" in shown
            assert "where each block lies" in shown and "added position" in shown
            assert shown.count("data:image/jpeg;base64,") == 2  # one sample, one evidence frame
            asyncio.run(view._toggle(TASK, "position", False))
            assert store.enabled(TASK) == []
            asyncio.run(view.update(status))
            assert any("is-off" in e.classes for e in client.elements.values())

            # The Sim tab's prompt is its own file, saved only against the local runtime.
            editor = cap.SystemPromptView(base, sim=True)
            editor.button.set_visibility(True)
            asyncio.run(editor.show())
            editor.field.set_value("My sim instructions.")
            asyncio.run(editor.submit())
            path = tmp_path / "agent" / "sim_prompt.txt"
            assert path.read_text() == "My sim instructions." and path.stat().st_mode & 0o777 == 0o600
            assert cap_library.read_system_prompt() == "" and cap_library.read_system_prompt(reviewer=True) == ""
    finally:
        client.delete()


def test_the_agent_can_look_at_earlier_rollouts_of_the_same_task_only(store):
    earlier, later, other = "a" * 32, "b" * 32, "c" * 32
    for launch, task, started in ((earlier, TASK, 50.), (later, TASK, 150.), (other, "jenga_reset", 40.)):
        store.write_rollout(launch, {"task": task, "profile": task, "started": started, "instruction": "",
                                     "parameters": PARAMETERS}, {"static_left": frame(200)})
    workspace = sim_agent.SimWorkspace(store, store.launch(LAUNCH), "image")
    assert workspace.call("rollout")["earlier_rollouts"] == [earlier]
    assert workspace.call("frame", camera="static_left", launch=earlier) == store.frame(earlier, "static_left")
    assert workspace.call("frame", camera="static_left") == store.frame(LAUNCH, "static_left")
    for launch in (later, other, "../x"):
        with pytest.raises(ValueError):
            workspace.call("frame", camera="static_left", launch=launch)


def test_the_page_offers_the_rollouts_a_command_lists(tmp_path):
    import sys

    sys.path.insert(0, str(tower_world.CLIENT))
    from dfc_sim_world.server import Rollouts

    listing = tmp_path / "offer.json"
    listing.write_text(json.dumps([{"label": "assemble · live library", "command": ["run", "--skills", "assemble"]}]))
    offered = Rollouts(f"{sys.executable} -c \"print(open(r'{listing}').read())\"")
    assert offered.labels == () and not offered.changed()
    offered.refresh()
    assert offered.changed() and not offered.changed()            # told once, then quiet
    assert offered.command("assemble · live library") == ["run", "--skills", "assemble"]
    assert offered.command("gone") is None
    listing.write_text("not json")
    offered.refresh()
    assert offered.labels == ("assemble · live library",)         # a failed look keeps the last offer


def test_a_simulated_rollout_can_take_its_skills_from_another_runtime(tmp_path):
    import importlib.util
    import sqlite3
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "sim_tower", Path(__file__).resolve().parents[1] / "scripts/sim_tower.py")
    sim_tower = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim_tower)
    for name in ("live", "refined"):
        runtime = tmp_path / name
        (runtime / "calibrations").mkdir(parents=True)
        (runtime / "calibrations/rig.json").write_text(name)
        (runtime / "agent").mkdir(parents=True, mode=0o700)
        for prompt in ("system_prompt.txt", "reviewer_prompt.txt"):
            (runtime / "agent" / prompt).write_text(name)
        DesignStore(runtime / "agent/designs", {"profile": "tower"}, set()).save("origin", source=name)

    def origin(runtime):
        return DesignStore(runtime / "agent/designs", {"profile": "tower"}, set(), read_only=True).get(
            "origin")["source"]

    private = sim_tower.prepare(tmp_path / "root", tmp_path / "live")
    assert origin(private) == "live"
    private = sim_tower.prepare(tmp_path / "root", tmp_path / "live", True, tmp_path / "refined")
    assert origin(private) == "refined"                                        # skills from the other runtime
    assert (private / "calibrations/rig.json").read_text() == "live"           # calibration always from the rig
    assert (private / "agent/system_prompt.txt").read_text() == "live"
