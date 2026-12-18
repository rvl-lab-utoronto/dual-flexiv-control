"""Cooperative handoffs with synthetic telemetry and a local worker socket."""

import socket
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from dfc_skill_server import isolated, shared, worker
from dfc_skill_server.rig import Rig, StaleObservation
from dual_flexiv_control import sandbox
from dual_flexiv_control.layout import DFCStateActionLayout
from dual_flexiv_control.policy.code import CodePolicy, CodePolicyError, SkillError, SkillLibrary


@pytest.fixture
def rig():
    return Rig(DFCStateActionLayout.bimanual_qpos(), skills=SkillLibrary(load=False))


def seed():
    return {"q": {"left": np.full(7, 0.1), "right": np.full(7, -0.2)},
            "gripper": {"left": 1.0, "right": 0.7},
            "gripper_force": {"left": None, "right": 8.0}}


def test_resume_observes_fresh_state_without_drifting_target(rig):
    held = seed()
    robot = rig.robot(policy_streams=SimpleNamespace(close=lambda: pytest.fail("shared reader closed")))
    robot.seed_target(**held)
    held["q"]["left"][:] = 0
    held["gripper_force"]["right"] = 5
    held["gripper"]["left"] = 0

    def program(r):
        yield from r.handoff("before first row")
        yield from r.arm("right").hold(0.01)
        yield r.arm("right").action({"right": r.target("right") + 0.001}, gripper=0.8)
        yield from r.handoff("updated target")
        r.results["measured"] = r.q("left")[0]
        yield from r.hold(0.01)

    policy = CodePolicy(program, robot, chunk_steps=1, continuous=True)
    obs = {"observation.state": np.zeros(14)}
    expected = rig.layout.pack_action(seed()["q"], seed()["gripper"], dtype=np.float64)
    np.testing.assert_array_equal(policy.infer(obs)[0], expected)
    assert policy.handoff == "before first row" and not policy.finished
    np.testing.assert_array_equal(policy.infer(obs)[0], expected)
    assert policy.handoff is None
    expected[8:15] += 0.001
    expected[-1] = 0.8
    np.testing.assert_array_equal(policy.infer(obs)[0], expected)
    np.testing.assert_array_equal(policy.infer(obs)[0], expected)
    assert policy.handoff == "updated target"
    np.testing.assert_array_equal(policy.infer({"observation.state": np.ones(14)})[0], expected)
    assert robot.grip_force_limits == seed()["gripper_force"]
    assert robot.results == {"measured": 1.0} and policy.handoff is None
    policy.close()


def test_ordinary_handoff_is_noop_and_hold_still_uses_measurements(rig):
    def program(robot):
        yield robot.action(seed()["q"], 1.0)
        yield from robot.handoff()
        yield from robot.hold(0.01)

    policy = CodePolicy(program, rig.robot(), chunk_steps=1)
    obs = {"observation.state": np.zeros(14)}
    policy.infer(obs)
    np.testing.assert_array_equal(policy.infer(obs)[0], np.zeros(16))
    assert policy.handoff is None
    policy.close()


def test_q_only_holds_never_activate_a_gripper_or_restore_staged_changes(rig):
    def program(robot):
        robot.action(seed()["q"], 0.0)  # computed but never yielded
        cached = robot.action(seed()["q"])
        yield from robot.hold(0.01)
        robot.set_grip_force("left", 7)
        yield from robot.hold(0.01, gripper={"left": 1.0})
        robot.set_grip_force("left", None)
        robot.action(seed()["q"], gripper={"left": 0.0})
        yield from robot.handoff()
        yield cached
        yield np.zeros(16)
        yield from robot.hold(0.01, gripper={"right": 0.0})

    robot = rig.robot()
    robot.seed_target(seed()["q"], None, None)
    policy = CodePolicy(program, robot, chunk_steps=1, continuous=True)
    obs = {"observation.state": np.zeros(14)}
    policy.infer(obs)
    assert not robot.commanded_grippers
    for _ in range(4):
        assert policy.infer(obs)[0, 7] == 1.0
        assert robot.grip_force_limits == {"left": 7.0}
        assert robot.commanded_grippers == {"left"}
    assert policy.infer(obs)[0, 7] == 1.0
    assert robot.commanded_grippers == {"left", "right"}
    policy.close()


def test_bad_targets_and_missing_inputs_are_not_skill_errors(rig):
    def malformed(robot):
        yield np.full(16, np.nan)

    def missing(robot):
        robot.wrench("left")
        yield from robot.hold()

    for program in (malformed, missing):
        policy = CodePolicy(program, rig.robot(), chunk_steps=1, continuous=True)
        with pytest.raises(CodePolicyError) as error:
            policy.infer({"observation.state": np.zeros(14)})
        assert not isinstance(error.value, SkillError)
        policy.close()


@pytest.fixture
def remote(rig, monkeypatch):
    """Run the actual worker loop over a local socket with fake stream readers."""
    rig.skills.image = "fake"
    rig.skills.inputs = lambda: {}
    streams = SimpleNamespace(q=0.0, closed=False)

    def read(name, max_age_s):
        if name.endswith("/q") and streams.q is not None:
            return np.full(7, streams.q)

    streams.value = read
    streams.close = lambda: setattr(streams, "closed", True)
    monkeypatch.setattr(isolated, "send_streams", lambda *a: None)
    monkeypatch.setattr(shared, "receive_streams", lambda *a: (streams, None))
    monkeypatch.setattr(worker.Rig, "from_config", lambda *a, **kw: rig)

    class LocalWorker:
        def __init__(self, *args, **kw):
            self.sock, other = socket.socketpair()

            def run():
                with other:
                    try:
                        worker.live(other, rig.skills)
                    except StaleObservation as exc:
                        sandbox.send(other, {"worker_error": str(exc)})

            self.thread = threading.Thread(target=run, daemon=True)
            self.thread.start()

        def receive(self, timeout):
            return sandbox.receive(self.sock, timeout)

        def close(self):
            self.sock.close()
            self.thread.join(2)
            assert not self.thread.is_alive()
            assert streams.closed

    monkeypatch.setattr(isolated, "Worker", LocalWorker)

    def build(source, held=None):
        episode = SimpleNamespace(instruction="test", streams=streams)
        entry = SimpleNamespace(task=None, stream_names={})
        return isolated.RemotePolicy(rig, rig.robot(), episode, source, "test.py", {}, "fake",
                                     entry, None, lambda: False, seed=held or seed(), continuous=True)

    return build, streams


def test_worker_resume_and_skill_error(remote, rig):
    build, streams = remote
    policy = build("""
def run(robot):
    robot.set_grip_force("right", None)
    yield from robot.handoff("check")
    robot.results["measured"] = robot.q("right")[0]
    yield from robot.hold(0.01)
    robot.results["status"] = "problem"
    raise ValueError("recoverable")
""")
    try:
        policy.infer(None)
        assert policy.handoff == "check" and not policy.finished
        assert policy.robot.commanded_grippers == {"left", "right"}
        streams.q = 0.05
        expected = rig.layout.pack_action(seed()["q"], seed()["gripper"], dtype=np.float64)
        np.testing.assert_array_equal(policy.infer(None)[0], expected)
        assert policy.handoff is None and policy.robot.results == {"measured": 0.05}
        assert policy.robot.grip_force_limits == seed()["gripper_force"]
        with pytest.raises(SkillError, match="recoverable"):
            policy.infer(None)
        assert policy.robot.results["status"] == "problem"
    finally:
        policy.close()


def test_worker_preserves_initial_gripper_omission(remote):
    build, _ = remote
    policy = build("""
def run(robot):
    yield from robot.hold(0.01)
    yield from robot.hold(0.01, gripper={"left": 1.0})
""", held={"q": seed()["q"], "gripper": None, "gripper_force": None})
    try:
        policy.infer(None)
        assert not policy.robot.commanded_grippers
        assert policy.infer(None)[0, 7] == 1.0
        assert policy.robot.commanded_grippers == {"left"}
        policy.infer(None)
        assert policy.finished
    finally:
        policy.close()


def test_worker_controller_profile_handoff_and_resume(remote):
    build, _ = remote
    policy = build("""
def run(robot):
    robot.switch_controller("left", "cartesian_force")
    robot.set_control_coefficients("right", stiffness_scale=0.6)
    robot.set_wrench("left", [0, 0, 3, 0, 0, 0])
    yield from robot.hold(0.01)
    robot.set_control_coefficients("right", stiffness_scale=0.9)
    yield from robot.handoff("new observation")
    yield from robot.hold(0.01)
    robot.switch_controller("left", "joint_impedance")
    yield from robot.hold(0.01)
""")
    try:
        policy.infer(None)
        first = policy.robot.controllers
        assert first["left"]["wrench"][2] == 3.0
        assert first["right"]["stiffness_scale"] == [0.6] * 7
        policy.infer(None)
        assert policy.handoff == "new observation"
        policy.infer(None)
        assert policy.robot.controllers["left"]["wrench"] == [0] * 6
        assert policy.robot.controllers["right"] == first["right"]
        policy.infer(None)
        assert policy.robot.controllers["left"]["mode"] == "joint_impedance"
        policy.infer(None)
        assert policy.finished
    finally:
        policy.close()


def test_stale_worker_observation_is_fatal(remote):
    build, streams = remote
    policy = build("def run(robot):\n    yield from robot.hold()")
    try:
        streams.q = None
        with pytest.raises(RuntimeError, match="stale") as error:
            policy.infer(None)
        assert not isinstance(error.value, SkillError)
    finally:
        policy.close()


def test_continuous_run_refuses_worker_without_gripper_mask_before_first_step(rig, monkeypatch):
    sent, closed = [], []
    rig.skills.image = "missing-mask"
    rig.skills.inputs = lambda: {}
    fake = SimpleNamespace(sock=None, close=lambda: closed.append(True),
                           receive=lambda _: {"type": "ready", "continuous_version": 1})
    monkeypatch.setattr(isolated, "Worker", lambda *args, **kw: fake)
    monkeypatch.setattr(isolated, "send", lambda _, msg: sent.append(msg))
    monkeypatch.setattr(isolated, "send_streams", lambda *args: None)
    with pytest.raises(RuntimeError, match="rebuild"):
        isolated.RemotePolicy(
            rig, rig.robot(), SimpleNamespace(instruction="", streams=None), "", "test.py", {},
            "fake", SimpleNamespace(task=None, stream_names={}), None, lambda: False,
            seed=seed(), continuous=True)
    assert closed and len(sent) == 1 and sent[0]["continuous"]


def test_worker_cannot_drop_an_inherited_gripper_on_the_first_row(remote, monkeypatch):
    build, _ = remote
    policy = build("def run(robot):\n    yield from robot.hold(0.01)")
    receive = policy.worker.receive

    def missing_right(timeout):
        message = receive(timeout)
        if message["type"] == "target":
            message["commanded_grippers"] = ["left"]
        return message

    monkeypatch.setattr(policy.worker, "receive", missing_right)
    try:
        with pytest.raises(ValueError, match="gripper mask"):
            policy.infer(None)
    finally:
        policy.close()
