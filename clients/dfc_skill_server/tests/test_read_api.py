"""Shared read-only API, with numerical stand-ins and no RDK connection."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from dfc_policy_client import Samples
from dfc_skill_server import model_rpc, tool_docs
from dual_flexiv_control.policy.flexiv_model import FlexivModel


def test_model_matches_joint_timestamps_and_fails_closed():
    now = 1_000_000_000
    stamps = {"right/q": [now - 1, now], "right/dq": [now - 2, now - 1]}

    def last(name, k):
        return Samples(np.array([[1.] * 7, [2.] * 7]), np.array(stamps[name]), np.arange(2))

    seen = []
    sensors = SimpleNamespace(last=last, snapshot_ns=now)
    model = FlexivModel(["right"], sensors, lambda side, r: seen.append(r) or {"g": r["q"]})
    np.testing.assert_array_equal(model.gravity("right"), np.ones(7))
    assert seen[-1]["dq"] == [2.] * 7
    sensors.snapshot_ns += 300_000_000
    with pytest.raises(RuntimeError, match="aligned"):
        model.gravity("right")
    sensors.snapshot_ns = now
    stamps["right/dq"] = [now - 4, now - 3]
    with pytest.raises(RuntimeError, match="aligned"):
        model.gravity("right")
    with pytest.raises(ValueError):
        model.gravity("left", np.ones(7))
    with pytest.raises(ValueError):
        model.gravity("right", [np.nan] * 7)
    assert len(seen) == 1
    model.gravity("right", q=np.zeros(7))
    assert seen[-1]["dq"] == [0.] * 7


def test_cached_device_timestamp_cannot_masquerade_as_fresh_measurements():
    clock = np.array([[12., 0.], [12., 0.]])

    def last(name, k):
        values = clock if name.endswith("/robot_timestamp") else np.ones((2, 7))
        return Samples(values, np.array([5_000_000, 10_000_000]), np.arange(2))

    sensors = SimpleNamespace(last=last, snapshot_ns=10_000_001)
    model = FlexivModel(["right"], sensors, lambda side, r: {"g": r["q"]})
    with pytest.raises(RuntimeError, match="controller timestamp"):
        model.gravity("right")
    np.testing.assert_array_equal(model.gravity("right", np.zeros(7)), np.zeros(7))
    clock[-1, 1] = 5_000_000
    np.testing.assert_array_equal(model.gravity("right"), np.ones(7))


def test_model_routing_refuses_untrusted_arguments_before_looking_up_a_ring():
    query = model_rpc.host_query(None, ["right"])
    for side, request in [
        ("left", {"op": "link_names"}), ("../", {"op": "link_names"}),
        ("right", {"op": "Enable"}), ("right", {"op": "Reload"}),
        ("right", {"op": "link_names", "shm_name": "other"}),
        ("right", {"op": "evaluate", "fields": ["Stop"], "q": [0.] * 7, "dq": [0.] * 7,
                   "link": "flange"}),
    ]:
        with pytest.raises(ValueError):
            query(side, request)
    with pytest.raises(ValueError):
        model_rpc.respond(None, query, {"type": "model", "side": "right", "row": [],
                                        "request": {"op": "link_names"}})


def test_worker_reference_includes_both_read_and_action_methods():
    topics = tool_docs.reference()
    for topic in ("robot.q", "robot.sensors", "robot.model", "robot.action", "robot.wrench"):
        assert topic in topics["robot"]["members"]
    assert "robot.curve" in topics["robot"]["members"]
    assert set(topics["robot.curve"]["members"]) == {
        "robot.curve.fit_centerline", "robot.curve.track_centerline"}
    assert "robot.geometry" in topics["robot"]["members"]
    geometry = topics["robot.geometry"]["members"]
    assert len(geometry) == 22
    assert "robot.geometry.fit_linear_feature" in geometry
    assert all(topics[name]["signature"].startswith(name + "(") and topics[name]["doc"]
               for name in geometry)
    assert "robot.model.evaluate" in topics["robot.model"]["members"]
    assert "robot.model.studio" in topics["robot.model"]["members"]
    assert "robot.sensors.last" in topics["robot.sensors"]["members"]
    assert "robot.sensors.close" not in topics
    assert "robot.model.Update" not in topics
    assert "robot.model.Reload" not in topics


@pytest.mark.skipif(not os.getenv("DFC_TEST_WORKER_IMAGE"), reason="requires disposable Docker workers")
def test_same_reads_in_workspace_check_execution_and_native(tmp_path, monkeypatch):
    import json
    import threading
    import time
    import uuid

    from test_shared import publish
    from dfc_policy_client import Streams
    from dfc_skill_server.isolated import RemotePolicy, program_rig
    from dfc_skill_server.preflight import check_program
    from dfc_skill_server.rig import Rig
    from dfc_skill_server.workspace import Workspace
    from dual_flexiv_control.interfaces.flexiv.model_service import ModelService
    from dual_flexiv_control.interfaces.flexiv import studio_service
    from dual_flexiv_control.policy.code import SkillLibrary, compile_program
    from dual_flexiv_control.sandbox import image_id

    name = "test_" + uuid.uuid4().hex
    library = tmp_path / "skills"
    library.mkdir()
    (library / "example.py").write_text('def label():\n    "A test label."\n    return "pinned"\n')
    entry = SimpleNamespace(task=None, stream_names={})
    rig = Rig.from_config("bimanual", ["right"], skills=SkillLibrary(library), workspace_file=None)
    rig = program_rig(rig, image_id(os.environ["DFC_TEST_WORKER_IMAGE"]), None)
    ring = publish(tmp_path, "right/q", np.zeros(7), time.monotonic_ns())
    ring = ring.rename(tmp_path / name)
    info = tmp_path / "right_q.json"
    info.write_text(json.dumps({**json.loads(info.read_text()), "shm_name": name}))
    q_stamp = np.memmap(ring, mode="r+", dtype=np.int64, offset=12 * 8, shape=(1,))
    for key, value in {"right/temperature": np.arange(7.), "right/ft_sensor_raw": np.arange(6.),
                       "left/q": np.ones(7), "right/command": np.ones(7)}.items():
        publish(tmp_path, key, value, time.monotonic_ns())

    calls = []
    virtual = []

    def studio(side, request):
        assert side == "right" and request["fields"] == ["g"]
        virtual.append(request)
        return {"g": (np.array(request["q"]) + 5).tolist()}

    monkeypatch.setattr(studio_service, "query_studio", studio)

    def evaluate(request):
        calls.append(request)
        if request["op"] == "link_names":
            return {"link_names": ["flange"]}
        return {"g": (np.array(request["q"]) + 2).tolist()}

    def refresh():
        while not stop.wait(0.005):
            q_stamp[0] = time.monotonic_ns()

    reads = """
def measure(robot):
    assert streams is robot.sensors
    cloud = robot.geometry.depth_to_point_cloud(np.ones((1, 10)), np.eye(3))
    line = robot.geometry.fit_linear_feature(cloud, trim_fraction=0)
    assert line["length"] == 9.0
    depth = np.ones((16, 80))
    mask = np.zeros_like(depth)
    mask[5:10, 4:76] = 1
    K = np.diag([500., 500., 1.])
    fit = robot.curve.fit_centerline(mask, depth, K, np.eye(4))
    assert fit["ordered"] and fit["points"].shape == (40, 3)
    follow = robot.curve.track_centerline(fit, mask, depth, K, np.eye(4))
    assert follow["tracked"] and np.all(follow["visibility"] > 0)
    assert parameters is robot.parameters and tools is robot.tools
    assert robot.sensors.names() == ["right/ft_sensor_raw", "right/q", "right/temperature"]
    assert robot.model.link_names("right") == ("flange",)
    assert robot.sensors.info("right/q").shm_name == ""
    torque = robot.model.gravity("right", q=robot.q("right"))
    assert np.all(robot.model.studio.gravity("right", q=robot.q("right")) == 5.)
    return float(torque[0] + streams.last("right/ft_sensor_raw", 5).data[-1, 5]
                 + robot.sensors.value("right/temperature")[-1])
"""
    source = reads + """
def run(robot):
    robot.results["value"] = measure(robot)
    yield from robot.hold(0.01)
"""
    stop = threading.Event()
    thread = threading.Thread(target=refresh)
    service = ModelService(name, SimpleNamespace(query=evaluate))
    thread.start()
    try:
        with Streams(tmp_path, shm_dir=tmp_path) as streams:
            episode = SimpleNamespace(streams=streams, instruction="test")
            workspace = Workspace(rig, episode, stop.is_set)
            try:
                result = workspace.python(reads + "\nmeasure(robot)")
                assert result == {"output": "13.0\n"}, result
                assert "outside this launch" in workspace.python(
                    'robot._model_query("left", {"op":"link_names"})')["error"]
                assert "invalid Flexiv" in workspace.python(
                    'robot._model_query("right", {"op":"Stop"})')["error"]
                assert workspace.python("measure(robot)") == result
            finally:
                workspace.close()
            held = {"q": {"right": np.zeros(7)}, "gripper": {}, "gripper_force": {}}
            check = check_program(rig, episode, {}, None, ("bimanual", entry), held,
                                  stop.is_set, source, 1)
            assert check["ok"] and check["results"]["value"] == 13, check
            policy = RemotePolicy(rig, rig.robot(), episode, source, "test.py", {}, "bimanual",
                                  entry, None, stop.is_set, continuous=True, seed=held)
            try:
                policy.infer(None)
                assert policy.robot.results["value"] == 13
            finally:
                policy.close()
            robot = rig.robot(native_streams=streams)
            robot._observe(rig.observation(streams))
            next(compile_program(source, skills=rig.skills, robot=robot)(robot))
            assert robot.results["value"] == 13
            assert [r["op"] for r in calls] == ["link_names", "evaluate"] * 5
            assert len(virtual) == 5
    finally:
        service.close()
        stop.set()
        thread.join()


@pytest.mark.skipif(not os.getenv("DFC_TEST_WORKER_IMAGE"), reason="requires disposable Docker workers")
def test_j7_wrench_in_workspace_check_execution_and_native(tmp_path):
    """Give each reader the same synthetic local, corrected and world wrenches."""
    import threading
    import time

    from test_shared import publish
    from dfc_policy_client import Streams
    from dfc_skill_server.isolated import RemotePolicy, program_rig
    from dfc_skill_server.preflight import check_program
    from dfc_skill_server.rig import Rig
    from dfc_skill_server.workspace import Workspace
    from dual_flexiv_control.policy.code import SkillLibrary, compile_program
    from dual_flexiv_control.sandbox import image_id

    skills = SkillLibrary(tmp_path, load=False)
    skills.add_source('"""Synthetic test library."""', "example.py")
    rig = Rig.from_config("bimanual", ["left", "right"], skills=skills, workspace_file=None)
    rig = program_rig(rig, image_id(os.environ["DFC_TEST_WORKER_IMAGE"]), None)
    entry = SimpleNamespace(task=None, stream_names={})
    held = {"q": {side: np.zeros(7) for side in rig.sides}, "gripper": {}, "gripper_force": {}}
    data = {
        "left/q": np.zeros(7),
        "left/wrench_world": np.arange(11., 17.),
        "left/wrench_tcp": [1., 2., 3.75, 4., 5., 6.],
        "left/wrench_tcp_j7": [1., 2., 3.875, 4., 5., 6.],
        "left/j7_drift": [1., 31., 30., -0.125],
        "left/j7_load": [1., 0.1, 0., 1.5],
        "right/q": np.zeros(7),
        "right/wrench_world": np.arange(-16., -10.),
        "right/wrench_tcp": [1., 2., -2.5, 4., 5., 6.],
        "right/wrench_tcp_j7": [1., 2., -2.25, 4., 5., 6.],
        "right/j7_drift": [1., 32., 30., -0.25],
        "right/j7_load": [1., -0.1, 0., 2.5],
    }
    # Preserve overlapping ticks if preflight freezes the rings across a publish.
    initial = time.monotonic_ns()
    rings = [np.memmap(publish(tmp_path, key, value, initial),
                       mode="r+", dtype=np.int64, shape=(16,))
             for key, value in data.items()]
    stop = threading.Event()

    def refresh():
        while not stop.wait(0.02):
            now = time.monotonic_ns()
            for ring in rings:
                index = int(ring[5])
                slot = index % 4
                ring[8 + slot] = -1
                ring[12 + slot] = now
                ring[8 + slot] = index
                ring[5] = index + 1

    reads = """
def measure(robot):
    value = robot.wrench_tcp_j7("left")
    assert np.array_equal(value, [1., 2., 3.875, 4., 5., 6.])
    value[2] = -999.
    assert np.array_equal(robot.wrench("left"), np.arange(11., 17.))
    assert np.array_equal(robot.sensors.value("left/wrench_tcp"), [1., 2., 3.75, 4., 5., 6.])
    assert np.array_equal(robot.sensors.value("left/j7_drift"), [1., 31., 30., -0.125])
    assert np.array_equal(robot.wrench_tcp_j7("right", require_quiet=True), [1., 2., -2.25, 4., 5., 6.])
    assert np.array_equal(robot.wrench("right"), np.arange(-16., -10.))
    assert np.array_equal(robot.sensors.value("right/wrench_tcp"), [1., 2., -2.5, 4., 5., 6.])
    assert np.array_equal(robot.sensors.value("right/j7_drift"), [1., 32., 30., -0.25])
    return float(robot.wrench_tcp_j7("left", require_quiet=True)[2])
"""
    source = reads + """
def run(robot):
    robot.results["fz"] = measure(robot)
    yield from robot.hold(0.01)
"""
    thread = threading.Thread(target=refresh)
    thread.start()
    try:
        with Streams(tmp_path, shm_dir=tmp_path) as streams:
            episode = SimpleNamespace(streams=streams, instruction="test")
            workspace = Workspace(rig, episode, stop.is_set)
            try:
                assert workspace.python(reads + "\nmeasure(robot)") == {"output": "3.875\n"}
            finally:
                workspace.close()
            check = check_program(rig, episode, {}, None, ("bimanual", entry), held,
                                  stop.is_set, source, 1)
            assert check["ok"] and check["results"]["fz"] == 3.875, check
            policy = RemotePolicy(rig, rig.robot(), episode, source, "test.py", {}, "bimanual",
                                  entry, None, stop.is_set, continuous=True, seed=held)
            try:
                policy.infer(None)
                assert policy.robot.results["fz"] == 3.875
            finally:
                policy.close()
            robot = rig.robot(native_streams=streams)
            robot._observe(rig.observation(streams))
            next(compile_program(source, skills=rig.skills, robot=robot)(robot))
            assert robot.results["fz"] == 3.875
    finally:
        stop.set()
        thread.join()
