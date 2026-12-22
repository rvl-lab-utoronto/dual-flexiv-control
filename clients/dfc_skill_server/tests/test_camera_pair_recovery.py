"""An unmatched stereo capture stops one generator without granting another action."""

import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_decisions import Episode, rig

from dfc_policy_client import Samples
from dfc_skill_server import isolated, shared, worker
from dfc_skill_server.catalog import Entry
from dfc_skill_server.rig import CameraPairUnavailable, StaleObservation
from dfc_skill_server.rollout import Rollout, Skill

_VIEWS = ("cam/static/left", "cam/static/right")


class StereoEpisode(Episode):
    aligned = False
    joint_loss = False

    def __init__(self):
        super().__init__()
        self.stamp = time.monotonic_ns()

    def value(self, stream, max_age_s):
        if self.joint_loss and stream.endswith("/q"):
            return None
        return super().value(stream, max_age_s)

    def timestamps(self, name, k):
        offset = int(not self.aligned and name == _VIEWS[1])
        return np.array([self.stamp - offset])

    def last(self, name, k):
        return Samples(np.zeros((1, 12), np.uint8), self.timestamps(name, k), np.array([0]))

    def latest(self, name):
        return self.last(name, 1)

    def info(self, name):
        return SimpleNamespace(sample_shape=(2, 2, 3), capacity=16, rate_hz=30)

    def close(self):
        pass


def _worker_reply(monkeypatch, ep, robot_rig, continuous):
    """Exercise the live worker entry point on in-memory streams and messages only."""
    job = dict(digest=robot_rig.skills.digest(), rig="fake", sides=list(robot_rig.sides),
               task=None, cameras=_VIEWS, depth={}, rate_hz=100, parameters={}, workspace=False,
               actions=robot_rig.layout.action_names, home={}, mode="off", instruction="test",
               filename="test.py", source="def run(robot):\n    yield from robot.hold(.01)",
               continuous=continuous)
    requests = iter([job, {"type": "step"}])
    replies = []
    monkeypatch.setattr(worker.Rig, "from_config", lambda *args, **kw: robot_rig)
    monkeypatch.setattr(shared, "receive_streams", lambda *args: (ep, None))
    monkeypatch.setattr(worker, "receive", lambda *args: next(requests))
    monkeypatch.setattr(worker, "send", lambda sock, msg: replies.append(msg))
    worker.live(SimpleNamespace(settimeout=lambda *a: None), robot_rig.skills)
    assert [r["type"] for r in replies if r["type"] != "heartbeat"] == ["ready", "skill_error"]
    return next(r for r in replies if r["type"] == "skill_error")


@pytest.mark.parametrize("remote", [False, True])
def test_pair_loss_clears_sequence_and_waits_for_a_fresh_offer(monkeypatch, remote):
    ep, r = StereoEpisode(), rig()
    r.cameras = _VIEWS
    skill = Skill(Entry("pick", "test.py", ""), {}, {})
    decisions = SimpleNamespace(channel=SimpleNamespace(decision_timeout_s=10))
    held = {"q": {s: np.zeros(7) for s in r.sides}, "gripper": {"right": .7}}
    report = {"rows": 420, "results": {}}
    run = Rollout({"pick": skill}, decisions, r, ep, {}, None, None,
                  held, lambda: False, report, None)
    run.skill, run.remaining, run.remote = skill, [skill], remote
    run.robot = SimpleNamespace(results={})
    run.filename, run.source = "test.py", ""
    report["attempts"].append({})
    calls = []
    if remote:
        message = _worker_reply(monkeypatch, ep, r, True)
        monkeypatch.setattr(isolated, "send", lambda *a: None)
        run.policy = isolated.RemotePolicy.__new__(isolated.RemotePolicy)
        run.policy.continuous, run.policy.step_timeout_s = True, 120
        run.policy.robot, run.policy.latencies = run.robot, []
        run.policy.worker = SimpleNamespace(sock=None, receive=lambda _: message,
                                            close=lambda: calls.append("close"))
    else:
        run.policy = SimpleNamespace(infer=lambda _: pytest.fail("unpaired frames reached the skill"),
                                     close=lambda: calls.append("close"))
    run.policy.handoff = None
    window = SimpleNamespace(wait_for_room=lambda: None, drain=lambda: calls.append("drain"))
    assert run.step(lambda: r.observation(ep), window=window) is None
    assert calls == ["drain", "close"]
    assert run.policy is None and not run.remaining
    assert report["rows"] == 420 and report["rollout"]["state"] == "holding"
    assert report["attempts"][0]["success"] is False
    assert held["gripper"] == {"right": .7}
    with pytest.raises(CameraPairUnavailable):
        run._offer()
    ep.aligned, ep.stamp = True, time.monotonic_ns()
    offer = run._offer()
    assert offer["choices"] == ["hold", "pick"]
    assert set(offer["images"]) == set(_VIEWS)


@pytest.mark.parametrize("continuous", [False, True])
def test_stale_joint_is_always_fatal_in_worker(monkeypatch, continuous):
    ep, r = StereoEpisode(), rig()
    r.cameras, ep.aligned, ep.joint_loss = _VIEWS, True, True
    with pytest.raises(StaleObservation, match="joint telemetry"):
        _worker_reply(monkeypatch, ep, r, continuous)


def test_unmatched_pair_remains_fatal_for_standalone_worker(monkeypatch):
    ep, r = StereoEpisode(), rig()
    r.cameras = _VIEWS
    with pytest.raises(CameraPairUnavailable):
        _worker_reply(monkeypatch, ep, r, False)


@pytest.mark.parametrize("joint_loss", [True, False])
def test_native_recovery_does_not_mask_missing_joints_or_stale_pairs(joint_loss):
    ep, r = StereoEpisode(), rig()
    r.cameras, ep.aligned, ep.joint_loss = _VIEWS, True, joint_loss
    if not joint_loss:
        ep.stamp -= 1_000_000_000
    run = Rollout({}, None, r, ep, {}, None, None, {}, lambda: False, {}, None)
    run.policy = SimpleNamespace(handoff=None, infer=lambda _: pytest.fail("stale input accepted"))
    with pytest.raises(StaleObservation, match="joint telemetry" if joint_loss else "camera .* is stale"):
        run.step(lambda: r.observation(ep))


def test_an_operator_stop_ends_the_skill_and_its_sequence_and_holds():
    ep, r = StereoEpisode(), rig()
    skill = Skill(Entry("pick", "test.py", ""), {}, {})
    asked = [True]
    decisions = SimpleNamespace(channel=SimpleNamespace(decision_timeout_s=10),
                                take_interrupt=lambda: bool(asked and asked.pop()))
    held = {"q": {s: np.zeros(7) for s in r.sides}, "gripper": {"right": .7}}
    report = {"rows": 420, "results": {}}
    run = Rollout({"pick": skill}, decisions, r, ep, {}, None, None, held, lambda: False, report, None)
    run.skill, run.remaining, run.remote = skill, [skill], False
    run.robot = SimpleNamespace(results={})
    report["attempts"].append({})
    calls = []
    run.policy = SimpleNamespace(infer=lambda _: pytest.fail("a stopped skill was asked for another row"),
                                 close=lambda: calls.append("close"), handoff=None)
    window = SimpleNamespace(wait_for_room=lambda: None, drain=lambda: calls.append("drain"))
    assert run.step(lambda: pytest.fail("no observation is needed to stop"), window=window) is None
    assert calls == ["drain", "close"]                     # motion already sent finishes, then the hold
    assert run.policy is None and not run.remaining
    assert report["rollout"]["state"] == "holding" and "operator" in report["rollout"]["reason"]
    attempt = report["attempts"][0]
    assert attempt["outcome"] == "interrupted" and attempt["success"] is None
    assert held["gripper"] == {"right": .7} and report["rows"] == 420
