"""Frozen, synthetic rollout checks. No controller, live streams, or tool servers."""

import io
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_shared import CAMERA, DEPTH, publish

from dfc_policy_client import Streams
from dfc_skill_server import preflight, worker
from dfc_skill_server.frozen_sensors import load_sensors
from dfc_skill_server.isolated import program_rig
from dfc_skill_server.rig import Rig
from dfc_skill_server.sim_sensors import SimSensors
from dual_flexiv_control.layout import DFCStateActionLayout
from dual_flexiv_control.policy.code import SkillLibrary
from dual_flexiv_control.tools.kinematics import KinematicsError


@pytest.fixture
def launch(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    skill = repo / "fixture.py"
    skill.write_text('def label():\n    "Return the test label."\n    return "pinned"\n')
    entry = SimpleNamespace(task=None, stream_names={**DEPTH, "static_depth": "cam/static/depth"})
    rig = Rig.from_config("bimanual", ["right"], skills=SkillLibrary(repo),
                          cameras=[CAMERA], depth=entry.stream_names.values(),
                          rate_hz=50, max_joint_vel=0.5, parameters={"setting": 17})
    rig = program_rig(rig, "sha256:fixture", {"version": "frozen"})
    skill.write_text('raise RuntimeError("checkout changed")')
    held = {"q": {"right": np.full(7, 0.1)}, "gripper": {"right": 0.7},
            "gripper_force": {"right": 8.0}}
    home = {"right": np.full(7, 0.3)}
    stamp = time.monotonic_ns()
    publish(tmp_path, "right/q", np.zeros(7), stamp)
    publish(tmp_path, "right/gripper", [0.044, 1.5, 0.0], stamp)
    publish(tmp_path, "right/wrench_world", np.full(6, 0.25), stamp)
    publish(tmp_path, CAMERA, np.full((2, 3, 3), 42, dtype=np.uint8), stamp)
    publish(tmp_path, "cam/wrist_right/depth", np.full((2, 3), 0.75, np.float32), stamp)
    publish(tmp_path, "cam/static/depth", np.full((2, 3), 0.5, np.float32), stamp)
    publish(tmp_path, "cam/static/right", np.full((2, 3, 3), 12, np.uint8), stamp)
    with Streams(tmp_path, shm_dir=tmp_path) as rings:
        episode = SimpleNamespace(streams=rings, instruction="test")
        monkeypatch.setattr(worker, "ROOT", tmp_path / "inputs")
        yield rig, episode, home, None, ("bimanual", entry), held


class FixtureWorker:
    """Only run this module's fixed test programs through the worker entry point."""

    def __init__(self, image, files, job, timeout_s, stopped):
        assert job == "check" and image == "sha256:fixture"
        assert 0 < timeout_s <= preflight.TIMEOUT_S and not stopped()
        assert json.loads(files["workspace.json"]) == {"version": "frozen"}
        for name, data in files.items():
            path = worker.ROOT / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def receive(self, timeout, max_frame):
        assert 0 < timeout <= preflight.TIMEOUT_S and max_frame == 16 << 10
        return worker.check(SkillLibrary(worker.ROOT / "skills"))

    def close(self):
        pass


def test_frozen_launch_matches_live_inputs_and_handoff(launch, monkeypatch):
    monkeypatch.setattr(preflight.sandbox, "Worker", FixtureWorker)
    source = """
def run(robot):
    shot = robot.scene_depth()
    robot.results.update({
        "skill": skills.label(), "setting": robot.parameters["setting"],
        "task": robot.task, "dt": robot.dt, "cameras": robot.cameras,
        "measured": robot.q("right")[0], "target": robot.target("right")[0],
        "home": robot.home("right")[0], "width": robot.gripper_width("right"),
        "force": robot.grip_force("right"), "wrench": robot.wrench("right")[0],
        "pixel": robot.camera("static_left")[0, 0, 0], "scene": shot.depth_m[0, 0],
        "depth": robot.stream("wrist_depth")[0, 0],
        "alias": robot.stream("wrist_right_depth")[0, 0],
    })
    yield from robot.hold(0.02)
    yield from robot.handoff("inspect")
    raise RuntimeError("must stop at handoff")
"""
    result = preflight.check_program(*launch, lambda: False, source, 10)
    assert result["ok"], result
    assert result["scope"] == "handoff"
    assert result["handoff"] == "inspect" and result["rows"] == 1
    assert result["first_target"] == {"right": [0.1] * 7}
    assert result["results"] == {
        "skill": "pinned", "setting": 17, "task": "test", "dt": 0.02,
        "cameras": ["static_left"], "measured": 0.0, "target": 0.1, "home": 0.3,
        "width": 0.044, "force": 1.5, "wrench": 0.25, "pixel": 42,
        "scene": 0.5, "depth": 0.75, "alias": 0.75,
    }


def test_controller_limit_applies_to_live_planning_frozen_checks_and_simulation(launch, tmp_path, monkeypatch):
    monkeypatch.setattr(preflight.sandbox, "Worker", FixtureWorker)
    rig, episode, _, _, (_, entry), held = launch
    # At the recorded wrist stop the controller was slightly tighter than
    # the arm's URDF. Widening any other model limit must remain impossible.
    stop = 2.9670567512512207
    bounds = np.r_[np.full(7, -4.), np.full(6, 5.), stop]
    publish(tmp_path, "right/joint_limits", bounds, time.monotonic_ns())
    snapshot = preflight._freeze(rig, episode, entry.stream_names, simulation=True)
    with np.load(io.BytesIO(snapshot), allow_pickle=False) as obs:
        sim = SimSensors(rig.rate_hz, load_sensors(obs))
    assert {s for s in sim.streams.names() if not s.startswith("cam/")} == {"right/joint_limits"}
    with pytest.raises(ValueError, match="frozen sensor"):
        sim.append({"right/joint_limits": np.zeros(14)})
    for robot in (rig.robot(native_streams=episode.streams), rig.robot(sensors=sim.streams)):
        limits = robot.kinematics.limits("right")
        assert limits["upper"][-1] == stop
        assert limits["upper"][0] < 5 and limits["lower"][0] > -4
        with pytest.raises(KinematicsError, match="joint limits"):
            robot.planning.joint_path("right", np.r_[np.zeros(6), stop + 2.3e-7],
                                      start=np.zeros(7), obstacles=[])
    assert rig.robot().kinematics.limits("right")["upper"][-1] > stop

    held["q"]["right"][-1] = stop
    source = """
def run(robot):
    q = robot.target("right").copy()
    yield robot.action({"right": q})
    q[-1] += 0.00000023
    yield robot.action({"right": q})
"""
    result = preflight.check_program(*launch, lambda: False, source, 2)
    assert not result["ok"] and result["stage"] == "limits" and result["rows"] == 2, result
    assert "right joint 7" in result["error"] and "2.967056751" in result["error"]


def test_shared_planner_cannot_overwrite_one_controller_with_the_other(tmp_path):
    rig = Rig(DFCStateActionLayout.bimanual_qpos(), skills=SkillLibrary(load=False))
    for side, low, high in [("left", -0.5, 2.), ("right", -2., 0.6)]:
        publish(tmp_path, f"{side}/joint_limits", np.r_[np.full(7, low), np.full(7, high)], 123)
    with Streams(tmp_path, shm_dir=tmp_path) as sensor:
        robot = rig.robot(sensors=sensor, read_only=True)
        for side in rig.sides:
            limits = robot.kinematics.limits(side)
            np.testing.assert_array_equal(limits["lower"], np.full(7, -0.5))
            np.testing.assert_array_equal(limits["upper"], np.full(7, 0.6))


@pytest.mark.parametrize("sample", [
    np.zeros(13), np.full(14, np.nan), np.full(14, np.inf), np.zeros(14),
    np.r_[np.full(7, 4.), np.full(7, 5.)],
])
def test_malformed_or_disjoint_controller_limits_are_refused(launch, tmp_path, sample):
    rig, episode, *_ = launch
    publish(tmp_path, "right/joint_limits", sample, time.monotonic_ns())
    with pytest.raises(ValueError, match="controller joint limits for right"):
        rig.robot(native_streams=episode.streams)


@pytest.mark.parametrize(("rows", "scope"), [(1, "first_target"), (2, "prefix"), (4, "returned")])
def test_check_reports_frozen_coverage(launch, monkeypatch, rows, scope):
    monkeypatch.setattr(preflight.sandbox, "Worker", FixtureWorker)
    source = "def run(robot):\n    yield from robot.hold(0.06)"
    result = preflight.check_program(*launch, lambda: False, source, rows)
    assert result["ok"] and result["scope"] == scope
    assert "without perception services" in result["note"]
    if rows == 1:
        assert "Only the first target" in result["note"]
        assert result["peak_joint_speed"] == 0


@pytest.mark.parametrize(("body", "error"), [
    ("pass", "must be a generator"),
    ("yield [1]", "invalid action"),
    ("yield robot.action({'right': robot.q('right')})", "jumps"),
    ("yield from robot.hold(0.02, gripper=0.0)", "held gripper"),
    ("robot.set_grip_force('right', 9); yield from robot.hold(0.02)", "held grip force"),
    ("yield from robot.hold(0.02); yield robot.action({'right': robot.target('right') + .02})",
     "the limit is 0.50"),
    ("yield robot.stream('wrist_depth', max_age_s=0)", "stale"),
    ("yield robot.tools.sam3(robot.camera('static_left'), prompt='test')", "URL"),
])
def test_invalid_candidate(launch, monkeypatch, body, error):
    monkeypatch.setattr(preflight.sandbox, "Worker", FixtureWorker)
    result = preflight.check_program(*launch, lambda: False, f"def run(robot):\n    {body}", 10)
    assert not result["ok"] and error in result["error"], result


@pytest.mark.parametrize("body", ["return; yield", "yield from robot.handoff('pause')"])
def test_diagnostics_and_handoff_are_not_motion(launch, monkeypatch, body):
    monkeypatch.setattr(preflight.sandbox, "Worker", FixtureWorker)
    source = f"def run(robot):\n    robot.results['checked'] = True\n    {body}"
    result = preflight.check_program(*launch, lambda: False, source, 1)
    assert result["ok"] and result["rows"] == 0 and result["first_target"] is None, result
    assert result["results"] == {"checked": True}


def test_request_bounds_and_cancellation_skip_worker(launch, monkeypatch):
    monkeypatch.setattr(preflight.sandbox, "Worker", lambda *a, **kw: pytest.fail("started worker"))
    for source, rows in [(" ", 1), ("é" * ((64 << 10) + 1), 1), ("pass", True), ("pass", 10_001), ("pass", 0)]:
        assert not preflight.check_program(*launch, lambda: False, source, rows)["ok"]
    result = preflight.check_program(*launch, lambda: True, "pass", 1)
    assert not result["ok"] and "cancelled" in result["error"]


@pytest.mark.parametrize("response", [
    {"ok": True}, {"continuous_version": 2, "ok": "yes"},
    {"continuous_version": 2, "ok": True, "rows": 2},
    {"continuous_version": 2, "ok": True, "results": "é" * 5000},
    {"continuous_version": 2, "ok": True, "results": float("nan")},
    TimeoutError("😮" * 10_000),
])
def test_host_never_executes_source_and_closes_worker(launch, monkeypatch, response):
    closed = []

    class FakeWorker(FixtureWorker):
        def receive(self, timeout, max_frame):
            if isinstance(response, Exception):
                raise response
            return response

        def close(self):
            closed.append(True)

    monkeypatch.setattr(preflight.sandbox, "Worker", FakeWorker)
    result = preflight.check_program(*launch, lambda: False, "invalid syntax", 1)
    assert not result["ok"] and result["error"] and closed == [True]
    assert len(json.dumps(result, allow_nan=False)) <= 16 << 10


@pytest.mark.skipif(not os.getenv("DFC_TEST_WORKER_IMAGE"), reason="opt-in local Docker worker")
def test_docker_frozen_program(launch, tmp_path):
    launch[0].skills.image = preflight.sandbox.image_id(os.environ["DFC_TEST_WORKER_IMAGE"])
    publish(tmp_path, "right/joint_limits", np.r_[np.full(7, -2.), np.full(7, 2.)], time.monotonic_ns())
    source = """
def run(robot):
    robot.results["depth"] = robot.stream("wrist_depth")[0, 0]
    robot.results["label"] = skills.label()
    robot.results["upper"] = robot.kinematics.limits("right")["upper"][-1]
    yield from robot.hold(0.02)
    yield from robot.handoff("inspect")
"""
    result = preflight.check_program(*launch, lambda: False, source, 10)
    assert result["ok"] and result["rows"] == 1 and result["handoff"] == "inspect", result
    assert result["results"] == {"depth": 0.75, "label": "pinned", "upper": 2.0}


@pytest.mark.skipif(not os.getenv("DFC_TEST_WORKER_IMAGE"), reason="opt-in local Docker worker")
@pytest.mark.parametrize("simulate", [False, True])
@pytest.mark.parametrize("task", ["jenga_layer_bimanual", "jenga_tower_bimanual"])
def test_docker_layer_task_is_available_inside_worker(simulate, task):
    """Exercise Hydra in the actual pinned worker, with a frozen two-hand hold."""
    from dfc_skill_server.catalog import Entry

    entry = Entry(task, "", "", task=task, sides=["left", "right"],
                  cameras=["static/left", "static/right", "static/depth", "wrist_right/depth"])
    skills = SkillLibrary(load=False)
    skills.add_source("# fixture", "fixture.py")
    rig = Rig.from_config("bimanual", entry.sides, task=task, skills=skills, cameras=entry.images,
                          depth=entry.stream_names.values(), workspace_file=None)
    home = {side: rig.home[side].tolist() for side in rig.sides}
    job = {"rig": "bimanual", "sides": rig.sides, "task": task, "parameters": {},
           "cameras": rig.cameras, "depth": entry.stream_names, "actions": rig.layout.action_names,
           "digest": skills.digest(), "rate_hz": rig.rate_hz, "max_joint_vel": rig.max_joint_vel,
           "home": home, "seed": {"q": home, "gripper": None, "gripper_force": None}, "rows": 2}
    if simulate:
        table = np.eye(4)
        table[2, 3] = -.5
        job["parameters"] = {
            "side": "right", "T_flange_tcp": np.eye(4).tolist(), "gripper_max_open_m": .1,
            "block_size_m": [.15, .05, .03], "table": {"pose": table.tolist(), "size": [1.6, .96, .1]},
            "K": [[700, 0, 320], [0, 700, 240], [0, 0, 1]], "image_size": [640, 480],
            "T_base_camera": np.diag([1., -1., -1., 1.]).tolist(),
        }
        rows = (-.2, 0., .2) if task == "jenga_tower_bimanual" else (0.,)
        job["simulation"] = {"blocks": [[x, y, .015, 0.] for y in rows for x in (-.2, 0., .2)]}
    obs = io.BytesIO()
    np.savez(obs, **{"observation.state": np.concatenate([rig.home[s] for s in rig.sides]),
                    "observation.gripper.right": .05,
                    "observation.images.static_left": np.zeros((480, 640, 3), dtype=np.uint8)})
    files = {"skills/fixture.py": b"# fixture", "observation.npz": obs.getvalue(),
             "check.json": json.dumps(job).encode(),
             "program.py": b"def run(robot):\n    yield from robot.hold(0.1)\n"}
    image = preflight.sandbox.image_id(os.environ["DFC_TEST_WORKER_IMAGE"])

    def unavailable(side, request):
        raise RuntimeError("Use the offline URDF model")

    result = preflight.run_frozen(image, files, deadline=time.monotonic() + 20,
                                  stopped=lambda: False, query=unavailable)
    assert result["ok"] and result["rows"] == 2 and result["first_target"] == home, result.get("error")
    if simulate:
        assert set(result["simulation"]["dynamics"]) == set(rig.sides)
