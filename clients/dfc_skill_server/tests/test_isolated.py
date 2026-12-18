"""Opt-in Docker tests with a disposable commit, fake episode and file-backed rings."""

import os
import subprocess
import threading
import time

import numpy as np
import pytest
from test_decisions import Episode
from test_shared import publish

from dfc_policy_client import Streams
from dfc_skill_server.execute import run_episode
from dfc_skill_server.isolated import Snapshot
from dfc_skill_server.library import state
from dfc_skill_server.rig import Rig

IMAGE = os.getenv("DFC_TEST_WORKER_IMAGE")
pytestmark = pytest.mark.skipif(not IMAGE, reason="set DFC_TEST_WORKER_IMAGE to a local worker image")

SKILL = '''
LAUNCH = {"inspect_block": {
    "sides": ["right"], "cameras": ["static/left", "wrist_right/depth"],
    "arguments": {"fail": {"type": "bool", "default": False}},
    "success_status": ["inspected"],
}, "check_grip": {
    "sides": ["right"], "cameras": ["static/left", "wrist_right/depth"],
}, "recover_grip": {
    "sides": ["right"], "cameras": ["static/left", "wrist_right/depth"],
    "success_status": ["recovered"],
}}


def inspect_block(robot, fail=False):
    """Read one observation and exercise the host sender without moving any joints."""
    if fail:
        raise ValueError("test failure from worker")
    seen = {"width": robot.gripper_width("right"), "force": robot.grip_force("right"),
            "wrench": robot.wrench("right")[0], "pixel": robot.camera("static_left")[0, 0, 0],
            "depth": robot.stream("wrist_depth")[0, 0]}
    robot.set_grip_force("right", 2.0)
    yield from robot.hold(0.1, gripper=0.75)
    robot.set_grip_force("right", None)
    yield from robot.hold(0.1, gripper=0.75)
    robot.results["inspect_block"] = {"status": "inspected"}
    return seen


def check_grip(robot):
    """Change the synthetic target, then fail before issuing a new force."""
    yield from robot.hold(0.01)
    robot.set_grip_force("right", 8)
    yield robot.action({"right": robot.target("right") + 0.002}, gripper=0.75)
    robot.set_grip_force("right", 40)
    raise ValueError("grip check failed")


def recover_grip(robot):
    """Inherit the entire target, pause, then read fresh sensors on resume."""
    yield from robot.hold(0.02)
    robot.set_grip_force("right", None)
    yield from robot.handoff("confirm recovery")
    yield from robot.hold(0.01)
    robot.results["recover_grip"] = {
        "status": "recovered", "force": robot.grip_force("right"),
        "depth": robot.stream("wrist_depth")[0, 0]}
'''


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    repo = tmp_path_factory.mktemp("isolated")
    (repo / "skills").mkdir()
    source = repo / "skills" / "inspect.py"
    source.write_text(SKILL)
    for args in (["init", "-q"], ["add", "skills"], ["commit", "-qm", "test"]):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=test", "-c",
                        "user.email=test@example.invalid", *args], check=True)
    commit = state(repo).commit
    source.write_text("raise ValueError('dirty checkout was executed')")
    skills = Snapshot(repo, commit, IMAGE)
    assert skills.catalog.problems == []
    assert skills.catalog.get("inspect_block").source == SKILL
    return skills


@pytest.fixture
def episode(tmp_path):
    ep = Episode()
    ep.sides = ["right"]
    sensors = {
        "left/q": np.zeros(7),
        "left/gripper": [0.044, 1.5, 0.0],
        "left/wrench_world": np.full(6, 0.25),
        "right/q": np.zeros(7),
        "right/gripper": [0.044, 1.5, 0.0],
        "right/wrench_world": np.full(6, 0.25),
        "cam/static/left": np.full((480, 640, 3), 42, dtype=np.uint8),
        "cam/wrist_right/depth": np.full((480, 640), 0.75, dtype=np.float32),
    }
    # Maintain fresh stationary inputs during container startup. Slot zero
    # follows the same 8-word header and 4 sequence entries as test_shared.
    stamps = [np.memmap(publish(tmp_path, name, values, time.monotonic_ns()),
                        mode="r+", dtype=np.int64, offset=12 * 8, shape=(1,))
              for name, values in sensors.items()]
    stop = threading.Event()

    def refresh():
        while not stop.wait(0.005):
            for stamp in stamps:
                stamp[0] = time.monotonic_ns()

    thread = threading.Thread(target=refresh, daemon=True)
    thread.start()
    try:
        with Streams(tmp_path, shm_dir=tmp_path) as ep.streams:
            yield ep
    finally:
        stop.set()
        thread.join()


def execute(skills, ep, fail=False):
    entry = skills.catalog.get("inspect_block")
    call, _ = entry.resolve({"fail": fail}, {})
    rig = Rig.from_config("bimanual", entry.sides, cameras=entry.images,
                          depth=list(entry.stream_names.values()), skills=skills,
                          parameters={"_launch_arguments": call}, workspace_file=None)
    return run_episode(ep, rig, *entry.program(), settle_s=0, success=entry.judge,
                       isolated=("bimanual", entry))


def test_docker_skill_uses_descriptors_and_host_sender(snapshot, episode):
    report = execute(snapshot, episode)
    assert not report["error"], report["error"]
    assert report["finished"] and report["rows"] == 20
    assert report["results"]["inspect_block"]["returned"] == {
        "width": 0.044, "force": 1.5, "wrench": 0.25, "pixel": 42, "depth": 0.75}
    assert 0 <= report["target_ipc_ms"]["p99"] <= report["target_ipc_ms"]["max"] <= 50
    commands = [(grip, force) for _, grip, force in episode.commands if force]
    assert ({"right": 0.75}, {"right": 2.0}) in commands
    assert commands[-1] == ({"right": 0.75}, {"right": None})


def test_docker_skill_error_propagates(snapshot, episode):
    report = execute(snapshot, episode, fail=True)
    assert "test failure from worker" in str(report["error"])
    assert not report["finished"] and report["rows"] == 0
    assert all(grip is None and force is None for _, grip, force in episode.commands)


def test_docker_skill_swaps_both_controllers_independently(snapshot, episode):
    from test_dynamic_control import PROGRAM, ControlEpisode

    ep = ControlEpisode()
    ep.streams = episode.streams
    entry = snapshot.catalog.get("inspect_block")
    rig = Rig.from_config("bimanual", ep.sides, cameras=entry.images,
                          depth=list(entry.stream_names.values()), skills=snapshot, workspace_file=None)
    source = PROGRAM + """
    robot.set_control_coefficients("left", stiffness_scale=0.6)
    robot.switch_controller("right", "cartesian_force",
                            axes=[True, False, False, False, False, False])
    robot.set_wrench("right", [1, 0, 0, 0, 0, 0])
    yield from robot.hold(robot.dt)
    robot.set_wrench("right", [0] * 6)
    yield from robot.hold(robot.dt)
    robot.switch_controller("right", "joint_impedance")
    yield from robot.hold(robot.dt)
"""
    report = run_episode(ep, rig, source, "controllers.py", settle_s=0, isolated=("bimanual", entry))
    assert report["finished"] and report["error"] is None, report["error"]
    assert report["rows"] == 8  # six program rows, plus two zero-wrench setup rows
    profiles = [p for _, p in ep.commands if p]
    active = [p for p in profiles if any(any(v.get("wrench", [])) for v in p.values())]
    left, right = active
    assert left["left"]["wrench"] == [0, 0, 2, 0, 0, 0]
    assert left["right"]["stiffness_scale"] == [0.4] * 7
    assert any(p["left"]["damping_ratio"] == [0.5] * 6 for p in profiles)
    assert right["right"]["wrench"] == [1, 0, 0, 0, 0, 0]
    assert right["left"]["stiffness_scale"] == [0.6] * 7
    assert all(p["mode"] == "joint_impedance" for p in profiles[-1].values())


def test_continuous_docker_replacement_and_resume(snapshot, episode, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from dfc_policy_client import Session
    from dfc_skill_server.decisions import AgentChannel
    from dfc_skill_server.rollout import Skill
    from test_decisions import wait_for

    entry = snapshot.catalog.get("check_grip")
    skills = {name: Skill(snapshot.catalog.get(name), {}, {})
              for name in ("check_grip", "recover_grip")}
    rig = Rig.from_config("bimanual", entry.sides, cameras=entry.images,
                          depth=list(entry.stream_names.values()), skills=snapshot, workspace_file=None)
    with TemporaryDirectory() as root, ThreadPoolExecutor(1) as pool:
        channel = AgentChannel(Path(root) / "agent.sock", "continuous", None)
        channel.start()
        decisions = channel.begin("docker-rollout", threading.Event())

        def run():
            try:
                return run_episode(episode, rig, skills=skills, decisions=decisions, settle_s=0,
                                   isolated=("bimanual", entry), origin={"right": np.full(7, 0.001)})
            finally:
                decisions.end("stopped")

        result = pool.submit(run)
        try:
            wait_for(lambda: len(episode.commands) > 3)
            with Session.attach(channel.path, timeout_s=30) as agent:
                assert agent.observe()["context"]["skill"] is None
                assert all(grip is None and force is None for _, grip, force in episode.commands)
                failed = agent.run("check_grip")
                assert "grip check failed" in failed["context"]["reason"], failed
                assert "resume" not in failed["choices"]
                wait_for(lambda: episode.commands[-1][2] == {"right": 8})
                held = len(episode.commands)
                wait_for(lambda: len(episode.commands) >= held + 5)
                offered = agent.run("recover_grip")
                assert "resume" in offered["choices"]
                assert offered["context"]["reason"] == "confirm recovery"
                # Change the synthetic sensor after suspension. The resumed
                # worker must see it while the commanded force stays at 8 N.
                grip_sample = np.memmap(tmp_path / "right_gripper", mode="r+", dtype=np.float64,
                                        offset=16 * 8, shape=(3,))
                grip_sample[1] = 4.5
                recovered = agent.run("resume")
                assert recovered["context"]["reason"] == "recovered"
                assert episode.active and not result.done()
                for q, grip, force in episode.commands[held:]:
                    np.testing.assert_allclose(q["right"], 0.003)
                    assert grip == {"right": 0.75} and force == {"right": 8}
        finally:
            episode.end_reason, episode.active = "stopped", False
            try:
                report = result.result(timeout=10)
            finally:
                channel.close()
        assert report["finished"] and report["error"] is None and report["rows"] == 5
        assert [a["outcome"] for a in report["attempts"]] == ["error", "returned"]
        assert report["attempts"][-1]["success"] is True
        assert report["results"]["recover_grip"]["force"] == 4.5
        assert report["results"]["recover_grip"]["depth"] == 0.75


def test_composition_roundtrip_in_docker(snapshot, episode):
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from dfc_policy_client import Session
    from dfc_skill_server.decisions import AgentChannel
    from test_decisions import wait_for

    entry = snapshot.catalog.get("inspect_block")
    rig = Rig.from_config("bimanual", entry.sides, cameras=entry.images,
                          depth=list(entry.stream_names.values()), skills=snapshot, workspace_file=None)
    program = '''
def run(robot):
    def steps():
        return {"inspect": lambda: skills.inspect_block(robot)}
    robot.results["actions"] = yield from robot.agent.compose(
        steps, max_steps=2, images=lambda: {"scene": robot.camera("static_left")})
'''
    with TemporaryDirectory() as root, ThreadPoolExecutor(1) as pool:
        channel = AgentChannel(Path(root) / "agent.sock", "directed", entry.name)
        channel.start()
        try:
            with Session.attach(channel.path, timeout_s=10) as session:
                wait_for(lambda: channel.peer is not None)
                cancel = threading.Event()
                decisions = channel.begin("docker-test", cancel)

                def run():
                    report = run_episode(episode, rig, program, "program.py", settle_s=0,
                                         isolated=("bimanual", entry), decisions=decisions,
                                         launch=entry.name, stop=cancel)
                    decisions.end(report["error"] or "done", report["results"])
                    return report

                result = pool.submit(run)
                launch = session.observe()
                assert launch["choices"] == [entry.name, "abort"]
                request = session.run(entry.name)
                assert "scene" in request["images"], request
                next_step = session.run("inspect")
                assert next_step["context"]["history"][0]["result"]["force"] == 1.5
                final = session.run("finish")
                assert final["type"] == "end" and final["results"]["actions"][0]["step"] == "inspect"
                report = result.result(timeout=10)
                assert report["rows"] == 20 and report["error"] is None
        finally:
            channel.close()


def test_offline_isolation_and_timeout():
    from dual_flexiv_control.sandbox import offline

    inputs = {"skills/test.py": b"# no functions",
              "cases.json": b'[{"id":"isolation"}]',
              "probe.py": b'''
def decide(skills, case):
    import os, socket
    assert os.getuid() != 0
    assert "ANTHROPIC_API_KEY" not in os.environ
    assert not os.path.exists("/var/run/docker.sock")
    assert not os.path.exists("/dev/dri")
    assert not os.path.exists("/home/flexiv")
    assert not os.listdir("/dev/shm")
    assert socket.if_nameindex() == [(1, "lo")]
    for path in ("/inputs/test", "/opt/dfc/test"):
        try:
            open(path, "w")
        except OSError:
            continue
        raise AssertionError("writable path")
    return "ok"
'''}
    assert offline(IMAGE, inputs, "probe", 10)["results"] == {"isolation": "ok"}
    inputs["probe.py"] = b"while True: pass"
    with pytest.raises(TimeoutError):
        offline(IMAGE, inputs, "probe", 2)


def test_offline_robot_program_check(monkeypatch):
    import io
    from dual_flexiv_control.sandbox import offline

    obs = io.BytesIO()
    np.savez(obs, **{"observation.state": np.array([0., 0., 0., 1.57, 0., 0., 0.])})
    inputs = {"skills/test.py": b"# no functions", "observation.npz": obs.getvalue(),
              "check.json": b'{"rig":"bimanual","sides":["right"],"parameters":{},"rows":2}',
              "program.py": b"def run(robot):\n    yield from robot.hold(0.1)\n"}
    report = offline(IMAGE, inputs, "check", 20)
    assert report["ok"] and report["rows"] == 2, report
    inputs["program.py"] = b"def run(robot):\n    yield robot.action({'right': np.ones(7)})\n"
    report = offline(IMAGE, inputs, "check", 20)
    assert not report["ok"] and report["stage"] == "speed", report
    monkeypatch.setattr("dual_flexiv_control.interfaces.flexiv.studio_service.query_studio",
                        lambda side, request: {"g": request["q"]})
    inputs["program.py"] = b"""
def run(robot):
    q = robot.q("right")
    assert np.array_equal(robot.model.studio.gravity("right", q), q)
    assert np.array_equal(robot.model.gravity("right", q), q)
    yield from robot.hold(.1)
"""
    report = offline(IMAGE, inputs, "check", 20)
    assert report["ok"] and report["rows"] == 2, report


def test_unmodified_program_timing_and_output_parity(snapshot, episode):
    """Pace both backends with the real host Rate. Report timing rather than testing a load SLA."""
    import json
    from dfc_policy_client.client import Rate
    from dfc_skill_server.shared import _DepthView
    from dual_flexiv_control.policy.code import SkillLibrary

    native = SkillLibrary(load=False)
    native.add_source(SKILL, "inspect.py")
    entry = snapshot.catalog.get("inspect_block")
    program = """
def run(robot):
    for i in range(10):
        seen = yield from skills.inspect_block(robot)
    robot.results["seen"] = seen
"""
    outputs, timing = [], {}
    for backend in ("native", "docker"):
        ep = Episode()
        ep.sides = ["right"]
        ep.streams = episode.streams
        ep.rate = Rate
        times = []
        original = ep.command

        def command(q, gripper=None, gripper_force=None):
            if gripper is not None:
                times.append(time.monotonic_ns())
            original(q, gripper, gripper_force)

        ep.command = command
        rig = Rig.from_config("bimanual", entry.sides, cameras=entry.images, rate_hz=100,
                              depth=list(entry.stream_names.values()), workspace_file=None,
                              skills=native if backend == "native" else snapshot)
        report = run_episode(ep, rig, program, "timing.py", settle_s=0,
                             policy_streams=_DepthView(ep.streams, entry.stream_names),
                             isolated=("bimanual", entry) if backend == "docker" else None)
        assert report["finished"] and report["rows"] == 200, report["error"]
        outputs.append(report["results"])
        gaps = np.diff(times) / 1e6
        timing[backend] = {"sender_hz": round(1000 / gaps.mean(), 2),
                           "p99_gap_ms": round(float(np.percentile(gaps, 99)), 3),
                           "max_gap_ms": round(float(gaps.max()), 3),
                           "gaps_over_20_ms": int((gaps > 20).sum()),
                           "target_ipc_ms": report.get("target_ipc_ms")}
    assert outputs[0] == outputs[1]
    print(json.dumps(timing, sort_keys=True))


def test_perception_is_served_by_host_only(snapshot, episode):
    entry = snapshot.catalog.get("inspect_block")
    rig = Rig.from_config("bimanual", entry.sides, cameras=entry.images,
                          depth=list(entry.stream_names.values()), skills=snapshot, workspace_file=None)
    calls = []

    def infer(arrays, prompt, threshold):
        assert prompt == "block"
        calls.append(arrays["image"].shape)
        return {"boxes": np.zeros((1, 4)), "masks": np.ones((1, *arrays["image"].shape[:2]), bool),
                "scores": np.array([0.8])}

    rig.tools.sam3._endpoint.infer = infer
    rig.tools.molmo._endpoint.infer = lambda arrays, prompt: {"text": "Yes."}
    rig.tools.curobo._endpoint.infer = lambda arrays, **kw: {"valid": np.ones(len(arrays["q"]), bool)}
    rig.tools.cutamp._endpoint.infer = lambda arrays, **kw: {"satisfying": 0}
    program = """
def run(robot):
    result = robot.tools.sam3(robot.camera("static_left"), prompt="block")
    robot.results["count"] = len(result.scores)
    assert robot.tools.molmo.query_yes_no("Visible?", robot.camera("static_left"))
    assert robot.tools.curobo.validate_joint_trajectory_robot("right", np.zeros((3, 7)), obstacles=[]).all()
    box = dict(pose=np.eye(4), size=[.1]*3)
    assert not robot.tools.cutamp.plan("right", np.zeros(7), [box], [box], {0:0})["satisfying"]
    yield from robot.hold(0.02)
"""
    report = run_episode(episode, rig, program, "perception.py", settle_s=0,
                         isolated=("bimanual", entry))
    assert report["error"] is None, report["error"]
    assert calls == [(480, 640, 3)] and report["results"]["count"] == 1


def test_python_sandbox_api_uses_frozen_depth_and_checks_age(tmp_path):
    from dual_flexiv_control.sandbox import execute as check

    (tmp_path / "demo.py").write_text("# preflight")
    obs = {"observation.state": np.array([0., 0., 0., 1.57, 0., 0., 0.]),
           "stream.static_depth": np.array([[0.75]]), "stream_age_s.static_depth": 0.1}
    program = """
def run(robot):
    robot.results["distance"] = robot.stream("static_depth", 0.4)[0, 0]
    yield from robot.hold(0.1)
"""
    result = check(program, obs, skills=tmp_path, image=IMAGE)
    assert result["ok"] and result["results"]["distance"] == 0.75, result
    obs["stream_age_s.static_depth"] = 0.6
    result = check(program, obs, skills=tmp_path, image=IMAGE)
    assert not result["ok"] and "stale" in result["error"]
