"""``policy.kind=stream``: the gateway and the rollout it feeds.

The policy program's side is the REAL client package (``clients/dfc_policy_client``),
so these tests also pin the two independent protocol implementations together.
"""

from __future__ import annotations

import os
import stat
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import msgpack
import numpy as np
import pytest
from websockets.sync.client import unix_connect

from dual_flexiv_control.configs import StreamPolicyCfg
from dual_flexiv_control.policy import DFCStateActionLayout
from dual_flexiv_control.policy import EvalLoop
from dual_flexiv_control.policy import PolicyUnavailable
from dual_flexiv_control.policy import build_policy
from dual_flexiv_control.policy import stream_gateway
from dual_flexiv_control.policy.stream import StreamPolicy
from dual_flexiv_control.policy.stream import StreamSession
from dual_flexiv_control.policy.stream_gateway import StreamGateway
from dual_flexiv_control.streams.ring import Samples

CLIENT_SRC = str(Path(__file__).resolve().parents[1] / "clients" / "dfc_policy_client" / "src")
if CLIENT_SRC not in sys.path:
    sys.path.insert(0, CLIENT_SRC)

from dfc_policy_client import PolicyClient  # noqa: E402
from dfc_policy_client import ProtocolError  # noqa: E402
from dfc_policy_client import protocol as client_protocol  # noqa: E402

HOME = np.array([0.0, -0.7, 0.0, 1.57, 0.0, 0.7, 0.0])


def _wait(predicate, timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


# ---------------------------------------------------------------------------
# The two protocol implementations agree
# ---------------------------------------------------------------------------


def test_service_and_client_share_one_protocol(tmp_path):
    assert stream_gateway.PROTOCOL_VERSION == client_protocol.PROTOCOL_VERSION
    assert stream_gateway.MAX_MESSAGE_BYTES == client_protocol.MAX_MESSAGE_BYTES
    for name in ("HELLO", "STATUS", "END", "TARGET", "DONE", "END_FINISHED", "END_STOPPED",
                 "END_DONE", "END_BUSY", "END_PROTOCOL", "END_ERROR"):
        assert getattr(stream_gateway, name) == getattr(client_protocol, name), name
    deep = tmp_path / ("y" * 150) / "runtime"
    assert stream_gateway.socket_path(deep) == client_protocol.socket_path(deep)
    assert len(stream_gateway.socket_path(deep)) < 100


# ---------------------------------------------------------------------------
# Gateway
# ---------------------------------------------------------------------------


@pytest.fixture
def gw(tmp_path):
    runtime_dir = tmp_path / "runtime"
    made: list[StreamGateway] = []

    def make(**kwargs) -> StreamGateway:
        params = dict(
            sides=["right"], dof={"right": 7}, home={"right": HOME}, gripper_sides=["right"],
            run_id="run1", streams_dir=str(runtime_dir / "run1" / "streams"), task="demo",
            instruction="hold still", max_duration_s=12.0, command_rate_hz=200.0,
            max_age_ms=50.0, max_joint_vel=1.5,
        )
        params.update(kwargs)
        gateway = StreamGateway(stream_gateway.socket_path(runtime_dir), **params)
        gateway.start({side: HOME for side in params["sides"]})
        made.append(gateway)
        return gateway

    client = PolicyClient(runtime_dir, name="test-program", retry_s=0.02)
    yield SimpleNamespace(make=make, client=client, runtime_dir=runtime_dir)
    for gateway in made:
        gateway.close()


def _raw(gateway: StreamGateway, hello: dict | None = None):
    """A hand-rolled program connection, for sending what the client never would."""
    ws = unix_connect(gateway.path, "ws://localhost/policy", compression=None).__enter__()
    ws.send(msgpack.packb(hello or {"type": "hello", "protocol": 1, "name": "raw", "pid": 1}))
    return ws, msgpack.unpackb(ws.recv(timeout=3.0), raw=False)


def _target(q, **extra) -> bytes:
    return msgpack.packb({"type": "target", "t_ns": time.monotonic_ns(),
                          "q": {"right": [float(x) for x in q]}, **extra})


def test_socket_is_private_and_removed_on_close(gw):
    gateway = gw.make()
    mode = os.stat(gateway.path).st_mode
    assert stat.S_ISSOCK(mode) and stat.S_IMODE(mode) == 0o600
    gateway.close()
    assert not os.path.exists(gateway.path)
    gateway.close()  # idempotent


def test_a_stale_socket_file_from_a_killed_run_is_replaced(gw):
    first = gw.make()
    first._server.shutdown()  # the run died without cleaning up: the file stays
    assert os.path.exists(first.path)
    second = gw.make()
    with gw.client.wait_for_episode(3.0) as episode:
        assert episode.active
    assert second.client_name == "test-program"


def test_program_learns_the_run_from_the_hello(gw):
    gateway = gw.make(dry_run=True)
    with gw.client.wait_for_episode(3.0) as episode:
        assert episode.sides == ["right"] and episode.dof("right") == 7
        np.testing.assert_allclose(episode.home("right"), HOME)
        assert episode.has_gripper("right")
        assert (episode.task, episode.instruction, episode.dry_run) == ("demo", "hold still", True)
        assert episode.command_rate_hz == 200.0 and episode.max_age_ms == 50.0
        assert episode.max_joint_vel == 1.5 and episode.max_duration_s == 12.0
        assert episode.info["run_id"] == "run1"
        assert episode.info["streams_dir"].endswith("run1/streams")
        assert gateway.connected and gateway.client_name == "test-program"


def test_hello_names_the_policy_and_task_and_records_the_programs_entry(gw):
    from dfc_policy_client import PolicyClient as Client

    gateway = gw.make(policy="wooden_jenga", task_name="wooden_jenga_right")
    entry = {"entry": "jenga_take_block", "kind": "program", "arguments": {"max_attempts": 3}}
    client = Client(gw.runtime_dir, name="dfc-program-server", program=entry, retry_s=0.02)
    with client.wait_for_episode(3.0) as episode:
        assert episode.info["policy"] == "wooden_jenga"
        assert (episode.task, episode.task_name) == ("demo", "wooden_jenga_right")
        assert _wait(lambda: gateway.client_program is not None)
        assert gateway.client_program == entry


def test_an_older_client_without_a_program_entry_still_connects(gw):
    gateway = gw.make()
    ws, hello = _raw(gateway)  # a v1 hello with no "program"
    try:
        assert hello["type"] == "hello" and hello["policy"] == "" and hello["task_name"] == ""
        assert gateway.client_program is None
    finally:
        ws.close()


def test_an_oversized_or_odd_program_entry_is_dropped_not_recorded(gw):
    gateway = gw.make()
    ws, hello = _raw(gateway, {"type": "hello", "protocol": 1, "name": "raw", "pid": 1,
                               "program": {"source": "x" * 20000}})
    try:
        assert hello["type"] == "hello" and gateway.client_program is None
    finally:
        ws.close()
    gateway = gw.make()
    ws, hello = _raw(gateway, {"type": "hello", "protocol": 1, "name": "raw", "pid": 1,
                               "program": "not a dict"})
    try:
        assert hello["type"] == "hello" and gateway.client_program is None
    finally:
        ws.close()


def test_accepted_targets_are_handed_over_newest_first(gw):
    gateway = gw.make()
    assert gateway.newest() is None and gateway.silence_s() is None
    with gw.client.wait_for_episode(3.0) as episode:
        episode.command(q={"right": HOME})
        assert _wait(lambda: gateway.accepted == 1)
        first = gateway.newest()
        np.testing.assert_allclose(first.q["right"], HOME)
        assert first.seq == 0 and first.gripper == {}
        assert 0 <= first.received_ns - first.t_ns < 50e6
        episode.command(q={"right": HOME + 0.001}, gripper={"right": 0.8})
        assert _wait(lambda: gateway.accepted == 2)
        second = gateway.newest()
        assert second.seq == 1 and second.gripper == {"right": 0.8}
        np.testing.assert_allclose(second.q["right"], HOME + 0.001)
        assert gateway.rejected == 0 and gateway.silence_s() < 1.0


@pytest.mark.parametrize("payload, reason", [
    (lambda: _target(HOME[:6]), "shape (6,), expected (7,)"),
    (lambda: _target([float("nan")] + [0.0] * 6), "not finite"),
    (lambda: msgpack.packb({"type": "target", "t_ns": time.monotonic_ns(),
                            "q": {"left": [0.0] * 7}}), "arm 'left' is not commanded"),
    (lambda: msgpack.packb({"type": "target", "t_ns": time.monotonic_ns(), "q": {}}),
     "names no arm"),
    (lambda: msgpack.packb({"type": "target", "q": {"right": HOME.tolist()}}), "no integer t_ns"),
    (lambda: msgpack.packb({"type": "target", "t_ns": time.monotonic_ns() + 10**9,
                            "q": {"right": HOME.tolist()}}), "in the future"),
    (lambda: msgpack.packb({"type": "target", "t_ns": time.monotonic_ns(),
                            "q": {"right": ["a"] * 7}}), "not a list of numbers"),
    (lambda: _target(HOME, gripper={"right": 1.5}), "outside [0, 1]"),
    (lambda: _target(HOME, gripper={"right": float("nan")}), "outside [0, 1]"),
    (lambda: _target(HOME, gripper={"right": "closed"}), "not a number"),
    (lambda: _target(HOME, gripper=[1.0]), "gripper must map"),
    (lambda: _target(HOME, gripper_force={"right": 0.0}), "must be positive and finite"),
    (lambda: _target(HOME, gripper_force={"right": -5.0}), "must be positive and finite"),
    (lambda: _target(HOME, gripper_force={"right": float("nan")}), "must be positive and finite"),
    (lambda: _target(HOME, gripper_force={"right": float("inf")}), "must be positive and finite"),
    (lambda: _target(HOME, gripper_force={"right": "hard"}), "gripper_force is not a number"),
    (lambda: _target(HOME, gripper_force={"right": True}), "gripper_force is not a number"),
    (lambda: _target(HOME, gripper_force=[30.0]), "gripper_force must map"),
    (lambda: b"\xc1", "undecodable"),
    (lambda: _target(HOME + 1.0), "jumps 1.000 rad"),
])
def test_bad_targets_are_rejected_with_a_reason_and_never_handed_over(gw, payload, reason):
    gateway = gw.make()
    ws, hello = _raw(gateway)
    try:
        assert hello["type"] == "hello"
        ws.send(payload())
        status = msgpack.unpackb(ws.recv(timeout=3.0), raw=False)
        assert status["type"] == "status" and status["rejected"] == 1
        assert reason in status["last_reject"], status["last_reject"]
        assert gateway.newest() is None and gateway.accepted == 0
        ws.send(_target(HOME))  # the connection survives, and good targets still work
        assert _wait(lambda: gateway.accepted == 1)
    finally:
        ws.close()


def test_a_target_that_arrives_too_old_is_dropped_as_late_not_rejected(gw):
    gateway = gw.make()
    ws, _hello = _raw(gateway)
    try:
        ws.send(msgpack.packb({"type": "target", "t_ns": time.monotonic_ns() - 200_000_000,
                               "q": {"right": HOME.tolist()}}))
        assert _wait(lambda: gateway.late == 1)
        assert gateway.rejected == 0 and gateway.accepted == 0 and gateway.newest() is None
        assert 200.0 <= gateway.max_late_ms < 400.0
        # Still validated first: a late target that is also malformed is a rejection.
        ws.send(msgpack.packb({"type": "target", "t_ns": time.monotonic_ns() - 200_000_000,
                               "q": {"right": [0.0] * 3}}))
        assert _wait(lambda: gateway.rejected == 1) and gateway.late == 1
        gateway.send_status()
        status = None
        for _ in range(3):
            status = msgpack.unpackb(ws.recv(timeout=3.0), raw=False)
            if status.get("late") == 1 and status.get("rejected") == 1:
                break
        assert (status["late"], status["rejected"], status["accepted"]) == (1, 1, 0)
        assert status["max_late_ms"] > 0
        event = status["late_events"][0]
        assert event["where"] == "arrival" and event["age_ms"] > event["limit_ms"]
        assert event["transit_ms"] > event["limit_ms"] and event["waited_ms"] < 5
    finally:
        ws.close()


def test_gripper_targets_are_refused_for_an_arm_without_a_commandable_gripper(gw):
    gateway = gw.make(gripper_sides=[])
    ws, hello = _raw(gateway)
    try:
        assert hello["arms"]["right"]["gripper"] is False
        ws.send(_target(HOME, gripper={"right": 0.5}))
        status = msgpack.unpackb(ws.recv(timeout=3.0), raw=False)
        assert "no gripper" in status["last_reject"]
        ws.send(_target(HOME, gripper_force={"right": 30.0}))
        assert _wait(lambda: gateway.rejected == 2)
        assert "no gripper" in gateway.last_reject
    finally:
        ws.close()


def test_a_grip_force_cap_rides_with_the_target(gw):
    gateway = gw.make()
    with gw.client.wait_for_episode(3.0) as episode:
        episode.command(q={"right": HOME}, gripper={"right": 1.0}, gripper_force={"right": 35})
        assert _wait(lambda: gateway.accepted == 1)
        assert gateway.newest().gripper_force == {"right": 35.0}
        episode.command(q={"right": HOME}, gripper_force={"right": None})  # back to the default
        assert _wait(lambda: gateway.accepted == 2)
        assert gateway.newest().gripper_force == {"right": None}
        episode.command(q={"right": HOME})
        assert _wait(lambda: gateway.accepted == 3)
        assert gateway.newest().gripper_force == {}
        with pytest.raises(ValueError, match="positive number of newtons"):
            episode.command(q={"right": HOME}, gripper_force={"right": 0})
        with pytest.raises(ValueError, match="'left'"):
            episode.command(q={"right": HOME}, gripper_force={"left": 20})
    assert gateway.rejected == 0


def test_jump_guard_scales_with_the_time_since_the_previous_target():
    gateway = StreamGateway("/unused", sides=["right"], dof={"right": 7},
                            max_joint_vel=1.5, jump_margin=1.5, jump_window_s=0.2)
    assert gateway.allowed_jump(0.0) == pytest.approx(1.5 * 1.5 / 200.0)   # one command tick
    assert gateway.allowed_jump(0.02) == pytest.approx(1.5 * 1.5 * 0.02)
    assert gateway.allowed_jump(60.0) == pytest.approx(1.5 * 1.5 * 0.2)    # capped by the window
    assert StreamGateway("/unused", sides=["right"], dof={"right": 7},
                         max_joint_vel=None).allowed_jump(1.0) is None


def test_jump_guard_follows_a_smooth_stream_and_blocks_a_step(gw):
    gateway = gw.make()
    with gw.client.wait_for_episode(3.0) as episode:
        q = HOME.copy()
        for _ in range(40):  # 1 rad/s at 200 Hz: inside the 1.5 rad/s cap
            q[5] += 0.005
            episode.command(q={"right": q})
            time.sleep(0.005)
        assert _wait(lambda: gateway.accepted == 40) and gateway.rejected == 0
        episode.command(q={"right": q + 0.6})
        assert _wait(lambda: gateway.rejected == 1)
        assert _wait(lambda: episode.rejected == 1)  # and the program is told
        assert "jumps 0.600 rad" in episode.status["last_reject"]
        np.testing.assert_allclose(gateway.newest().q["right"], q)  # still the last good one


def test_jump_guard_can_be_disabled(gw):
    gateway = gw.make(max_joint_vel=None)
    with gw.client.wait_for_episode(3.0) as episode:
        assert episode.max_joint_vel is None
        episode.command(q={"right": HOME + 1.0})
        assert _wait(lambda: gateway.accepted == 1)


def test_only_one_program_is_admitted_per_run(gw):
    gateway = gw.make()
    with gw.client.wait_for_episode(3.0) as first:
        assert gw.client.wait_for_episode(timeout_s=0.2) is None  # busy: turned away
        assert first.active and gateway.client_name == "test-program"
    assert _wait(lambda: gateway.lost is not None)
    # The run ends when its program leaves; a newcomer does not get to take over.
    assert gw.client.wait_for_episode(timeout_s=0.2) is None


def test_incompatible_program_is_refused_explicitly(gw):
    gateway = gw.make()
    ws, reply = _raw(gateway, {"type": "hello", "protocol": 99, "name": "old"})
    assert reply["type"] == "end" and reply["reason"] == "protocol"
    assert "protocol 1" in reply["detail"] and "99" in reply["detail"]
    ws.close()
    ws, reply = _raw(gateway, {"type": "target", "q": {}})
    assert reply["reason"] == "protocol" and "hello" in reply["detail"]
    ws.close()
    assert not gateway.connected and gateway.lost is None  # nobody was admitted


def test_client_reports_a_service_on_another_protocol_version(gw, monkeypatch):
    gw.make()
    monkeypatch.setattr(client_protocol, "PROTOCOL_VERSION", 2)
    with pytest.raises(ProtocolError, match="protocol 1"):
        gw.client.wait_for_episode(3.0)


def test_program_disconnecting_is_noticed(gw):
    gateway = gw.make()
    episode = gw.client.wait_for_episode(3.0)
    assert gateway.lost is None
    episode.close()
    assert _wait(lambda: gateway.lost is not None)
    assert "disconnected" in gateway.lost and not gateway.connected


def test_done_carries_the_programs_outcome(gw):
    gateway = gw.make()
    with gw.client.wait_for_episode(3.0) as episode:
        threading.Thread(
            target=lambda: (_wait(lambda: gateway.done is not None), gateway.end("done")),
            daemon=True,
        ).start()
        assert episode.done(success=False, note="dropped it") == "done"
    assert gateway.done == {"success": False, "note": "dropped it"}
    assert gateway.lost is None  # an ended run is not a lost program


def test_done_with_an_error_is_kept_and_is_never_a_success(gw):
    gateway = gw.make()
    with gw.client.wait_for_episode(3.0) as episode:
        threading.Thread(
            target=lambda: (_wait(lambda: gateway.done is not None), gateway.end("done")),
            daemon=True,
        ).start()
        assert episode.done(success=True, note="gave up",
                            error="ValueError: push_m 0.050 m is too deep") == "done"
    assert gateway.done == {"success": False, "note": "gave up",
                            "error": "ValueError: push_m 0.050 m is too deep"}


def test_end_tells_the_program_why_and_admits_nobody_after(gw):
    gateway = gw.make()
    with gw.client.wait_for_episode(3.0) as episode:
        gateway.send_status()
        gateway.end("finished", "the run reached its time limit")
        assert episode.wait(3.0)
        assert (episode.end_reason, episode.end_detail) == (
            "finished", "the run reached its time limit")
    assert gw.client.wait_for_episode(timeout_s=0.2) is None


def test_gateway_rejects_nonsense_configuration():
    with pytest.raises(ValueError, match="at least one arm"):
        StreamGateway("/unused", sides=[], dof={})
    with pytest.raises(ValueError, match="jump_margin"):
        StreamGateway("/unused", sides=["right"], dof={"right": 7}, jump_margin=0.5)
    with pytest.raises(ValueError, match="positive"):
        StreamGateway("/unused", sides=["right"], dof={"right": 7}, max_age_ms=0)


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------


def _samples(vec, age_s: float = 0.0) -> Samples:
    """One joint reading, stamped like a live arm's (``age_s`` ago)."""
    data = np.asarray(vec, dtype=np.float64).reshape(1, -1)
    t_ns = time.monotonic_ns() - int(age_s * 1e9)
    return Samples(data=data, t_ns=np.array([t_ns], np.int64), seq=np.array([0], np.int64))


class _Brain:
    def __init__(self) -> None:
        #: Set to a monotonic time to freeze telemetry there (controller handover).
        self.frozen_at: float | None = None
        self.q = {"left": HOME.copy(), "right": HOME.copy() + 0.1}
        self.commands: list = []
        self.gripper_commands: list = []

    def latest(self, name):
        side, signal = name.split("/")
        assert signal == "q"
        if self.frozen_at is not None:  # the arm controller is not publishing
            return _samples(self.q[side], age_s=time.monotonic() - self.frozen_at)
        return _samples(self.q[side])

    def observe(self):
        return {"n": len(self.commands)}

    def command(self, side, setpoint):
        self.commands.append((side, np.asarray(setpoint, dtype=np.float64).copy(),
                              time.perf_counter()))

    def command_gripper(self, side, value, force_n=None):
        if force_n is None:
            self.gripper_commands.append((side, float(value)))
        else:
            self.gripper_commands.append((side, float(value), float(force_n)))

    def last_q(self, side):
        return next(sp[:7] for s, sp, _t in reversed(self.commands) if s == side)


class _Observer:
    def __init__(self) -> None:
        self.ready = True

    def build(self, snapshot):
        if not self.ready:
            return None
        return {"observation.state": np.zeros(14, dtype=np.float32), "task": "test"}

    def missing(self, snapshot):
        return ["cam/static/left"]


_QPOS = SimpleNamespace(kind="qpos", command={"q_d": 7, "dq_d": 7}, streamed=["q_d", "dq_d"])


@pytest.fixture
def rollout(tmp_path):
    """Build an EvalLoop on a stream policy; ``run()`` starts it on a thread."""
    runtime_dir = tmp_path / "runtime"
    state = SimpleNamespace(runtime_dir=runtime_dir, policies=[], threads=[])

    def make(*, control=("left", "right"), num_timesteps=30, frequency_hz=50.0, initial_q=None,
             max_joint_vel=1.5, **stream_cfg):
        layout = DFCStateActionLayout.bimanual_qpos()
        cfg = SimpleNamespace(kind="stream", stream=StreamPolicyCfg(**{
            "ready_timeout_s": 5.0, "silence_timeout_s": 0.0, **stream_cfg}))
        session = StreamSession(str(runtime_dir), "run1", task="demo", instruction="do it", simulated=True,
                                max_joint_vel=max_joint_vel)
        policy = build_policy(cfg, layout, None, stream_session=session,
                              home_q={"left": HOME, "right": HOME})
        state.policies.append(policy)
        brain, observer, frames = _Brain(), _Observer(), []
        loop = EvalLoop(
            brain, observer, policy, layout,
            control_arms={side: SimpleNamespace(control=_QPOS) for side in control},
            horizon_arms={}, frequency_hz=frequency_hz, command_frequency_hz=200.0,
            num_timesteps=num_timesteps, initial_q=initial_q,
            initial_pose_settle_s=0.0,
            on_step_snapshot=lambda *values: frames.append(values),
        )
        stop = threading.Event()
        result = SimpleNamespace(loop=loop, brain=brain, observer=observer, frames=frames,
                                 policy=policy, stop=stop, error=None, thread=None)

        def run() -> None:
            try:
                loop.run(stop)
            except BaseException as exc:  # noqa: BLE001 - handed to the test
                result.error = exc

        result.thread = threading.Thread(target=run, daemon=True)
        state.threads.append((result.thread, stop))
        result.start = result.thread.start
        result.join = lambda timeout=10.0: result.thread.join(timeout)
        return result

    state.make = make
    state.client = PolicyClient(runtime_dir, name="prog", retry_s=0.02)
    yield state
    for thread, stop in state.threads:
        stop.set()
        thread.join(timeout=5.0)
    for policy in state.policies:
        policy.close()


def test_the_eval_node_reports_how_the_rollout_ended(tmp_path):
    from dual_flexiv_control.policy.loop import EvalNode
    from dual_flexiv_control.run_reports import EVAL_END
    from dual_flexiv_control.run_reports import read_report

    node = SimpleNamespace(runtime=SimpleNamespace(runtime_dir=str(tmp_path)), run_id="run1",
                           _rollout_failure=EvalNode._rollout_failure)
    failed = SimpleNamespace(failure="ValueError: too deep", skill_name="wooden_jenga_sweep")
    EvalNode._report_rollout_end(node, failed, SimpleNamespace(stop_reason="policy_error: x"))
    assert read_report(tmp_path, "run1", EVAL_END) == {
        "failure": "ValueError: too deep", "skill": "wooden_jenga_sweep",
        "stop_reason": "policy_error: x", "ts": pytest.approx(time.time(), abs=60)}
    # No policy was built (or one that never fails): nothing failed.
    EvalNode._report_rollout_end(node, None, None)
    assert read_report(tmp_path, "run1", EVAL_END)["failure"] is None
    EvalNode._report_rollout_end(node, object(), SimpleNamespace(stop_reason=None))
    assert read_report(tmp_path, "run1", EVAL_END)["failure"] is None


def test_unsuccessful_skill_reports_status_and_keeps_the_trial(tmp_path):
    from dual_flexiv_control.policy.loop import EvalNode
    from dual_flexiv_control.run_reports import EVAL_END, read_report

    node = EvalNode.__new__(EvalNode)
    node.runtime = SimpleNamespace(runtime_dir=str(tmp_path))
    node.run_id = "run1"
    cfg = SimpleNamespace(kind="skills", skill=SimpleNamespace(name="jenga_reset"))
    policy = StreamPolicy(cfg, DFCStateActionLayout.bimanual_qpos(), StreamSession(str(tmp_path), "run1"))
    policy.gateway = SimpleNamespace(done={"success": False}, progress={
        "vision": {"count": 0}, "jenga_reset": {"status": "short_of_blocks"},
        "other": {"status": "done"},
    })

    def report():
        node._report_rollout_end(policy, SimpleNamespace(stop_reason="policy_done"))
        return read_report(tmp_path, "run1", EVAL_END)

    ended = report()
    assert ended["unsuccessful_reason"] == "short_of_blocks"
    assert ended["failure"] is None and node._episode_outcome(policy) == (False, "policy")
    policy.gateway.progress = {"jenga_reset": {"status": "invalid_observation", "reason": "table off"}}
    assert report()["unsuccessful_reason"] == "invalid_observation — table off"
    policy.gateway.progress = None
    assert report()["unsuccessful_reason"] == "no result status reported"
    policy.failure = "lost connection"
    assert "unsuccessful_reason" not in report()
    policy.failure = None
    policy.skills = False
    assert "unsuccessful_reason" not in report()
    policy.skills = True
    policy.gateway.done["success"] = True
    assert "unsuccessful_reason" not in report()


def test_a_failed_rollouts_episode_is_labelled_only_by_the_operator():
    from dual_flexiv_control.policy.loop import EvalNode

    def success(policy, selected=None):
        node = SimpleNamespace(_selected_success=lambda: selected,
                               _rollout_failure=EvalNode._rollout_failure)
        return EvalNode._episode_success(node, policy)

    failed = SimpleNamespace(failure="ValueError: too deep", reported_success=False)
    assert success(failed) is None
    assert success(failed, selected=False) is False  # the operator's label stands
    assert success(SimpleNamespace(failure=None, reported_success=False)) is False
    assert success(SimpleNamespace(reported_success=True)) is True
    assert EvalNode._rollout_failure(None) is None
    assert EvalNode._rollout_failure(SimpleNamespace(failure="")) is None


def test_eval_outcome_records_the_source_even_when_both_verdicts_match():
    from dual_flexiv_control.policy.loop import EvalNode

    policy = SimpleNamespace(reported_success=False)
    node = EvalNode.__new__(EvalNode)
    node._eval_result = SimpleNamespace(value=-1)
    assert node._episode_outcome(policy) == (False, "policy")
    node._eval_result.value = 0
    assert node._episode_outcome(policy) == (False, "operator")
    policy.failure = "lost connection"
    node._eval_result.value = -1
    assert node._episode_outcome(policy) == (None, None)
    node._eval_result.value = 1
    assert node._episode_outcome(policy) == (True, "operator")


def test_build_policy_returns_a_stream_policy_and_requires_joint_position_control(tmp_path):
    layout = DFCStateActionLayout.bimanual_qpos()
    cfg = SimpleNamespace(kind="stream", stream=StreamPolicyCfg())
    session = StreamSession(str(tmp_path), "run1")
    policy = build_policy(cfg, layout, None, stream_session=session)
    assert isinstance(policy, StreamPolicy) and policy.streaming
    assert policy.server_metadata == {} and policy.reported_success is None
    policy.close()  # never opened: nothing to close
    with pytest.raises(ValueError, match="session context"):
        build_policy(cfg, layout, None)
    layout.field = lambda side: "eef_vel"
    with pytest.raises(ValueError, match="absolute joint positions"):
        build_policy(cfg, layout, None, stream_session=session)


def test_rollout_holds_then_follows_the_program_and_records_its_targets(rollout):
    run = rollout.make(num_timesteps=20)
    run.start()
    assert _wait(lambda: len(run.brain.commands) > 10)
    # Waiting for a program: every arm holds where it is (no home move configured).
    np.testing.assert_allclose(run.brain.last_q("left"), HOME)
    np.testing.assert_allclose(run.brain.last_q("right"), HOME + 0.1)
    assert run.frames == [] and run.loop.timesteps_done == 0  # nothing recorded while waiting

    with rollout.client.wait_for_episode(3.0) as episode:
        assert episode.sides == ["left", "right"] and not episode.dry_run
        assert episode.max_duration_s == pytest.approx(20 / 50.0)
        target = HOME.copy()
        rate = episode.rate()
        while episode.active:
            target[3] += 0.002  # 0.4 rad/s
            episode.command(q={"left": target})  # the right arm is left alone
            rate.sleep()
        assert episode.end_reason == "finished"
        sent = target.copy()
    run.join()
    assert run.error is None
    assert run.loop.timesteps_done == 20 and len(run.frames) == 20
    assert run.loop.stop_reason is None
    # The arm ends on (one of) the program's last targets; the untouched arm never moved.
    assert abs(run.brain.last_q("left")[3] - sent[3]) < 0.02
    np.testing.assert_allclose(run.brain.last_q("right"), HOME + 0.1)
    # Each recorded frame's action is the target in force then: monotone, on the ramp.
    actions = np.array([frame[1] for frame in run.frames])
    assert np.all(np.diff(actions[:, 3]) >= 0) and actions[-1, 3] > HOME[3] + 0.1
    np.testing.assert_allclose(actions[:, 8:15], np.tile(HOME + 0.1, (20, 1)))
    gateway = run.policy.gateway
    assert run.loop.inferences == gateway.accepted > 20 and gateway.rejected == 0
    assert run.policy.server_metadata["stream"]["program"] == "prog"
    assert run.policy.server_metadata["stream"]["accepted_targets"] == gateway.accepted


def test_setpoints_keep_flowing_at_the_command_rate_between_sparse_targets(rollout):
    run = rollout.make(num_timesteps=25)
    run.start()
    with rollout.client.wait_for_episode(3.0) as episode:
        t0 = time.perf_counter()
        while episode.active:
            episode.command(q={"left": HOME, "right": HOME + 0.1})
            time.sleep(0.1)  # a 10 Hz program
    run.join()
    stamps = np.array([t for side, _sp, t in run.brain.commands if side == "left" and t >= t0])
    assert len(stamps) > 60  # ~0.5 s at 200 Hz, though only ~5 targets were sent
    assert run.policy.gateway.accepted < 12
    assert np.median(np.diff(stamps)) < 0.008  # the deadman keeps being fed
    assert run.policy.max_command_gap_s < 0.09  # never near the 100 ms soft deadman


def test_rollout_starts_from_the_home_the_arm_was_moved_to(rollout):
    run = rollout.make(initial_q={"left": HOME + 0.2, "right": HOME + 0.3}, num_timesteps=5)
    run.brain.q = {"left": HOME + 0.2, "right": HOME + 0.3}  # the home move "arrived"
    run.start()
    with rollout.client.wait_for_episode(3.0) as episode:
        episode.wait(5.0)
    run.join()
    assert run.error is None
    np.testing.assert_allclose(run.brain.last_q("left"), HOME + 0.2)
    np.testing.assert_allclose(run.frames[0][1][0:7], HOME + 0.2)


def test_no_program_is_accepted_while_joint_telemetry_is_frozen(rollout):
    """Seen on the real rig: taking control hands the robot to the native
    controller, which publishes nothing for ~1.7 s. The arm was already within
    tolerance of home, so the stale reading passed the home check, the program
    connected, and its first joint reading was a second old."""
    home = {"left": HOME + 0.2, "right": HOME + 0.3}
    for initial_q in (home, None):  # with a home move, and without one
        run = rollout.make(initial_q=initial_q, num_timesteps=5)
        run.brain.q = {side: q.copy() for side, q in home.items()}  # already at home
        run.brain.frozen_at = time.monotonic() - 1.0  # ...as last reported a second ago
        run.start()
        assert rollout.client.wait_for_episode(0.6) is None, "accepted a program on stale telemetry"
        assert run.thread.is_alive() and run.error is None
        run.brain.frozen_at = None  # the controller is up and publishing
        with rollout.client.wait_for_episode(3.0) as episode:
            assert episode is not None
            episode.wait(5.0)
        run.join()
        assert run.error is None


def test_run_fails_when_the_arm_never_publishes_live_positions(rollout, monkeypatch):
    from dual_flexiv_control.policy import stream as stream_mod

    monkeypatch.setattr(stream_mod, "_ORIGIN_TIMEOUT_S", 0.3)
    run = rollout.make(num_timesteps=5)
    run.brain.frozen_at = time.monotonic() - 1.0
    run.start()
    run.join()
    assert isinstance(run.error, RuntimeError)
    assert "no live joint positions on left/q within 0s" in str(run.error)

    late = rollout.make(initial_q={"left": HOME, "right": HOME + 0.1}, num_timesteps=5)
    late.loop.initial_pose_timeout_s = 0.3
    late.brain.frozen_at = time.monotonic() - 1.0
    late.start()
    late.join()
    assert "published no live joint positions within 0s of taking control" in str(late.error)


def test_an_uncontrolled_arm_does_not_need_live_telemetry_for_a_dry_run(rollout):
    run = rollout.make(control=(), num_timesteps=5)
    run.brain.frozen_at = time.monotonic() - 1.0  # e.g. E-stopped and not streaming
    run.start()
    with rollout.client.wait_for_episode(3.0) as episode:
        assert episode is not None and episode.dry_run
        episode.wait(5.0)
    run.join()
    assert run.error is None


def test_run_fails_clearly_when_no_program_connects(rollout):
    run = rollout.make(ready_timeout_s=0.3)
    run.start()
    run.join()
    assert isinstance(run.error, PolicyUnavailable)
    assert "no policy program connected within 0s" in str(run.error)
    assert "hold_home.py" in str(run.error)
    assert len(run.brain.commands) > 20  # the arm was held throughout the wait
    np.testing.assert_allclose(run.brain.last_q("left"), HOME)
    assert run.frames == []
    assert not os.path.exists(run.policy.gateway.path) or run.policy.close() is None


def test_stop_before_a_program_connects_ends_quietly(rollout):
    run = rollout.make()
    run.start()
    assert _wait(lambda: run.policy.gateway is not None and len(run.brain.commands) > 5)
    run.stop.set()
    run.join()
    assert run.error is None and run.frames == [] and run.loop.stop_reason is None


def test_program_disconnecting_ends_the_run_and_keeps_the_frames(rollout):
    run = rollout.make(num_timesteps=10_000)
    run.start()
    episode = rollout.client.wait_for_episode(3.0)
    target = HOME + 0.01
    for _ in range(40):
        episode.command(q={"left": target, "right": HOME + 0.1})
        time.sleep(0.005)
    episode.close()  # the program crashes / exits mid-episode
    run.join()
    assert run.error is None  # not a failure: the run ends and the episode is saved
    assert run.loop.stop_reason.startswith("policy_disconnected:")
    assert run.policy.failure is None  # a program may simply leave; a skill server may not
    assert 0 < len(run.frames) < 10_000
    np.testing.assert_allclose(run.brain.last_q("left"), target)  # holding the last target


def test_silent_program_ends_the_run_with_the_last_rejection_in_the_reason(rollout):
    run = rollout.make(num_timesteps=10_000, silence_timeout_s=0.3, jump_guard=True)
    run.start()
    with rollout.client.wait_for_episode(3.0) as episode:
        episode.command(q={"left": HOME, "right": HOME + 0.1})
        episode.command(q={"left": HOME + 1.0, "right": HOME + 0.1})  # rejected: a jump
        assert episode.wait(5.0)  # ...and then nothing
        assert episode.end_reason == "stopped" and "policy_silent" in episode.end_detail
    run.join()
    assert run.error is None
    assert run.loop.stop_reason.startswith("policy_silent: no valid target for 0.")
    assert "jumps 1.000 rad" in run.loop.stop_reason
    np.testing.assert_allclose(run.brain.last_q("left"), HOME)  # the jump never reached the arm


def test_done_ends_the_run_and_reports_the_programs_outcome(rollout):
    run = rollout.make(num_timesteps=10_000)
    run.start()
    with rollout.client.wait_for_episode(3.0) as episode:
        episode.command(q={"left": HOME, "right": HOME + 0.1})
        assert episode.done(success=True, note="in the bin") == "done"
    run.join()
    assert run.error is None
    assert run.loop.stop_reason.startswith("policy_done")
    assert run.policy.reported_success is True
    assert run.policy.server_metadata["stream"]["note"] == "in the bin"
    assert run.policy.failure is None and run.policy.server_metadata["stream"]["error"] is None


def test_a_program_that_ends_with_an_error_fails_the_rollout(rollout):
    """Seen on the rig: a skill refused its arguments after 1.5 s and the run was
    reported as a normal finished eval."""
    error = "ValueError: push_m 0.050 m is more than the slender fingertips can enter"
    run = rollout.make(num_timesteps=10_000)
    run.start()
    with rollout.client.wait_for_episode(3.0) as episode:
        episode.command(q={"left": HOME, "right": HOME + 0.1})
        assert episode.done(success=False, note=error, error=error) == "done"
    run.join()
    assert run.error is None  # still a clean end: the frames so far are saved
    assert run.policy.failure == error
    assert run.loop.stop_reason == f"policy_error: {error}"
    assert run.policy.reported_success is False
    assert run.policy.server_metadata["stream"]["error"] == error
    assert run.policy.skill_name is None  # a program, not a skill run


def test_operator_stop_reaches_the_program(rollout):
    run = rollout.make(num_timesteps=10_000)
    run.start()
    with rollout.client.wait_for_episode(3.0) as episode:
        episode.command(q={"left": HOME, "right": HOME + 0.1})
        run.stop.set()
        assert episode.wait(5.0)
        assert episode.end_reason == "stopped"
    run.join()
    assert run.error is None and run.loop.stop_reason is None


def test_gripper_is_untouched_until_the_program_commands_it(rollout):
    run = rollout.make(num_timesteps=10_000)
    run.start()
    with rollout.client.wait_for_episode(3.0) as episode:
        for _ in range(20):
            episode.command(q={"left": HOME, "right": HOME + 0.1})
            time.sleep(0.005)
        assert run.brain.gripper_commands == []  # an omitted gripper must not open a hand
        episode.command(q={"left": HOME, "right": HOME + 0.1}, gripper={"left": 0.9})
        assert _wait(lambda: len(run.brain.gripper_commands) > 0)
        assert {side for side, _v in run.brain.gripper_commands} == {"left"}
        assert run.brain.gripper_commands[-1] == ("left", 0.9)  # fractional target is preserved
    run.join()


def test_a_grip_force_cap_reaches_the_gripper_and_holds_until_reset(rollout):
    run = rollout.make(num_timesteps=10_000)
    run.start()
    with rollout.client.wait_for_episode(3.0) as episode:
        q = {"left": HOME, "right": HOME + 0.1}
        episode.command(q=q, gripper={"left": 1.0}, gripper_force={"left": 35.0})
        assert _wait(lambda: run.brain.gripper_commands[-1:] == [("left", 1.0, 35.0)])
        episode.command(q=q, gripper={"left": 0.5})  # the cap holds until changed
        assert _wait(lambda: run.brain.gripper_commands[-1:] == [("left", 0.5, 35.0)])
        episode.command(q=q, gripper={"left": 0.5}, gripper_force={"left": None})
        assert _wait(lambda: run.brain.gripper_commands[-1:] == [("left", 0.5)])  # configured force
    run.join()


def test_dry_run_validates_and_records_but_posts_nothing(rollout):
    run = rollout.make(control=(), num_timesteps=8)
    run.start()
    with rollout.client.wait_for_episode(3.0) as episode:
        assert episode.dry_run and episode.sides == ["left", "right"]
        while episode.active:
            episode.command(q={"left": HOME + 0.01, "right": HOME + 0.1})
            time.sleep(0.005)
    run.join()
    assert run.error is None
    assert run.brain.commands == [] and run.brain.gripper_commands == []
    assert len(run.frames) == 8
    np.testing.assert_allclose(run.frames[-1][1][0:7], HOME + 0.01)


def test_frames_are_skipped_not_faked_while_the_observation_is_incomplete(rollout):
    run = rollout.make(num_timesteps=6)
    run.observer.ready = False  # e.g. a camera that has not produced a frame yet
    run.start()
    with rollout.client.wait_for_episode(3.0) as episode:
        for _ in range(30):
            episode.command(q={"left": HOME, "right": HOME + 0.1})
            time.sleep(0.005)
        assert run.frames == [] and run.loop.timesteps_done == 0
        assert len(run.brain.commands) > 20  # but the arm is still being commanded
        run.observer.ready = True
        while episode.active:
            episode.command(q={"left": HOME, "right": HOME + 0.1})
            time.sleep(0.005)
    run.join()
    assert len(run.frames) == 6


def test_stream_settings_are_validated():
    with pytest.raises(ValueError, match="max_age_ms"):
        StreamPolicyCfg(max_age_ms=0)
    with pytest.raises(ValueError, match="jump_margin"):
        StreamPolicyCfg(jump_margin=0.9)
    with pytest.raises(ValueError, match="silence_timeout_s"):
        StreamPolicyCfg(silence_timeout_s=-1)
    with pytest.raises(ValueError, match="ready_timeout_s"):
        StreamPolicyCfg(ready_timeout_s=0)


def test_policy_stream_composes_as_a_serverless_qpos_policy():
    from hydra import compose
    from hydra import initialize_config_module
    from omegaconf import OmegaConf

    from dual_flexiv_control.configs import register_configs
    from dual_flexiv_control.dashboard.policy_servers import policy_is_local
    from dual_flexiv_control.dashboard.policy_servers import policy_local_note
    from dual_flexiv_control.session import advertised_policy_profile

    register_configs()
    with initialize_config_module(config_module="dual_flexiv_control.conf", version_base=None):
        cfg = OmegaConf.to_object(compose(
            config_name="config",
            overrides=["rig=bimanual", "policy=stream", "runtime.phase=eval"],
        ))
    assert (cfg.policy.kind, cfg.policy.name, cfg.policy.control.kind) == ("stream", "stream", "qpos")
    assert cfg.policy.stream.max_age_ms == 50.0 and cfg.policy.stream.jump_guard is False
    assert policy_is_local("stream")  # the dashboard offers no host/port and probes nothing
    assert "start it first" in policy_local_note("stream")
    assert not policy_is_local("openpi") and not policy_is_local("does_not_exist")
    assert policy_local_note("openpi") == "local, no server"  # the generic fallback
    assert advertised_policy_profile(cfg) == (None, "stream")


# ---------------------------------------------------------------------------
# End-to-end (sim): the real daemon, the real eval process, a real program
# ---------------------------------------------------------------------------


def _episode_metadata(root: Path) -> list[dict]:
    """Every saved eval episode's annotation under ``root``, in episode order."""
    import json

    found = []
    for path in sorted(root.rglob("meta/dfc.json")):
        episodes = json.loads(path.read_text()).get("episodes") or {}
        found.extend(episodes[key] for key in sorted(episodes, key=int))
    return found


@pytest.mark.slow
def test_stream_policy_end_to_end_in_sim(tmp_path):
    """Program first, then the run: the sim arm follows a streamed sine; a run
    with no program fails clearly; killing the program mid-run ends the run and
    saves the episode."""
    import subprocess

    from dual_flexiv_control.policy.loop import horizon_stream_name
    from dual_flexiv_control.session_socket import SessionClient

    from dfc_policy_client import Streams

    runtime_dir = tmp_path / "runtime"
    datasets = tmp_path / "datasets"
    overrides = [
        "rig=bimanual", "runtime.sim=true", f"runtime.runtime_dir={runtime_dir}",
        f"recording.root={datasets}", f"skill.root={tmp_path / 'skills'}",
        "runtime.save_grace_s=60",
        "arms.left.control_enabled=true",
        "arms.left.rate_hz=200", "arms.right.rate_hz=200",
        "arms.left.control_attach_timeout_s=5", "arms.right.control_attach_timeout_s=5",
        "cameras.wrist_left.width=64", "cameras.wrist_left.height=48",
        "cameras.wrist_right.width=64", "cameras.wrist_right.height=48",
        "cameras.static.width=64", "cameras.static.height=48",
        "task.eval.num_timesteps=60",          # 4 s at 15 Hz
        "policy.stream.ready_timeout_s=4",
        # Both arms stream here; the rig's scene calibration covers only the
        # right arm (and is not in this tmp runtime), so run this sim test ungated.
        "depth.static.calibration_file=''",
    ]
    log_path = tmp_path / "daemon.log"
    with open(log_path, "w") as logf:
        daemon = subprocess.Popen(
            [sys.executable, "-m", "dual_flexiv_control.session", "--detached",
             "--on-orphan=shutdown", *overrides],
            stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
        )
    program = None
    program_log = tmp_path / "program.log"
    owner = None

    def tail() -> str:
        text = log_path.read_text()[-4000:]
        if program_log.exists():
            text += "\n--- program ---\n" + program_log.read_text()[-2000:]
        return text

    def start_eval() -> int:
        deadline = time.monotonic() + 90.0
        while True:  # arms/cameras may still be starting or winding down
            reply = owner.request(
                {"cmd": "start", "phase": "eval", "task": "default", "policy": "stream"},
                timeout_s=30.0,
            )
            if reply["state"]["state"] == "eval":
                return reply["state"]["run_seq"]
            assert time.monotonic() < deadline, (reply, tail())
            time.sleep(1.0)

    def wait_ended(run_seq: int, timeout_s: float = 120.0) -> dict:
        state = owner.wait_state(
            lambda s: s.get("state") == "viewing"
            and (s.get("last_outcome") or {}).get("run_seq") == run_seq,
            timeout_s,
        )
        assert state is not None, tail()
        return state["last_outcome"]

    try:
        deadline = time.monotonic() + 90.0
        while True:
            assert daemon.poll() is None, tail()
            owner = SessionClient(runtime_dir, owner=True, ping_period_s=0.5)
            if owner.connect():
                break
            assert time.monotonic() < deadline, tail()
            time.sleep(0.2)
        assert owner.wait_state(lambda s: s.get("state") == "viewing", 90.0), tail()

        # 1. No program is running: the run holds the arm, then fails saying so.
        outcome = wait_ended(start_eval())
        assert outcome["outcome"] == "crashed", outcome
        assert "no policy program connected within 4s" in log_path.read_text()
        assert _episode_metadata(datasets) == []

        # 2. The program is started FIRST and waits; it knows nothing but the runtime dir.
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["PYTHONPATH"] = CLIENT_SRC
        example = Path(CLIENT_SRC).parent / "examples" / "sine_joint.py"
        with open(program_log, "w") as plog:
            program = subprocess.Popen(
                [sys.executable, str(example), str(runtime_dir),
                 "--joint", "5", "--amplitude", "0.08", "--period", "2.0"],
                stdout=plog, stderr=subprocess.STDOUT, env=env,
            )
        time.sleep(1.0)
        assert program.poll() is None, tail()

        streams = Streams.open(runtime_dir)
        run_seq = start_eval()
        seen: list[float] = []
        ghost: list[float] = []
        while owner.state.get("state") == "eval" and owner.state.get("run_seq") == run_seq:
            q = streams.value("left/q", max_age_s=0.5)
            if q is not None:
                seen.append(float(q[5]))
            if streams.has(horizon_stream_name("left")):
                target = streams.value(horizon_stream_name("left"), max_age_s=0.5)
                if target is not None:
                    ghost.append(float(target[5]))
            time.sleep(0.01)
        outcome = wait_ended(run_seq)
        assert outcome["outcome"] == "finished", (outcome, tail())
        # The sim arm really followed the program: joint 5 swung both ways about home.
        swing = np.array(seen)
        assert swing.max() - swing.min() > 0.1, (swing.min(), swing.max(), tail())
        # The dashboard's 3D viewer draws its target "ghost" from this stream: the
        # program's targets reach it too, with no viewer change.
        assert len(ghost) > 20 and max(ghost) - min(ghost) > 0.1, (len(ghost), tail())
        episodes = _episode_metadata(datasets)
        assert len(episodes) == 1, tail()
        first = episodes[0]
        assert first["policy"]["kind"] == "stream" and first["policy"]["name"] == "stream"
        assert first["policy"]["joint_interpolation"] is None
        served = first["policy"]["server"]["stream"]
        assert served["program"] == "sine_joint"
        assert served["accepted_targets"] > 300 and served["rejected_targets"] == 0, served
        # Video-encoder start-up stalls this process once, at the first frame: a
        # few targets arrive late then. Nothing like a steady stream of them.
        assert served["late_targets"] < 60, served
        assert served["max_command_gap_ms"] < 400.0, served  # far below the hard deadman
        assert served["slow_command_ticks"] < 20, served
        assert first["rollout"]["completed"] and first["rollout"]["recorded_timesteps"] == 60
        assert first["rollout"]["stop_reason"] is None
        assert program.poll() is None, f"the program must outlive the run:\n{tail()}"
        assert "episode ended: finished" in program_log.read_text()

        # 3. Same program, next run; it is killed mid-episode.
        run_seq = start_eval()
        assert _wait(lambda: "commanding left" in program_log.read_text().split(
            "episode ended: finished")[-1], 60.0), tail()
        time.sleep(1.5)
        program.kill()
        program.wait(timeout=10.0)
        outcome = wait_ended(run_seq)
        assert outcome["outcome"] == "finished", (outcome, tail())
        second = _episode_metadata(datasets)[-1]
        assert len(_episode_metadata(datasets)) == 2
        assert second["rollout"]["stop_reason"].startswith("policy_disconnected"), second["rollout"]
        assert not second["rollout"]["completed"]
        assert 0 < second["rollout"]["recorded_timesteps"] < 60
        # The run ended like any other eval (control released, no arm fault) and
        # the hardware session carries on. (The sim arm plays a synthetic idle wave
        # once released, so a physical "stays put" check belongs on hardware.)
        assert "arm_fault" not in outcome, outcome
        assert streams.latest("left/q").age_s() < 0.5
        assert owner.state["state"] == "viewing" and not owner.state.get("arms_down")
        assert not os.path.exists(stream_gateway.socket_path(runtime_dir))

        # 4. A program that ends with an error (what the skill server sends when a
        #    skill raises): the run is failed, with the error, not "eval finished".
        run_seq = start_eval()
        error = "ValueError: push_m 0.050 m is more than the slender fingertips can enter"
        refusing = PolicyClient(runtime_dir, name="refuses", retry_s=0.05)
        episode = refusing.wait_for_episode(60.0)
        assert episode is not None, tail()
        with episode:
            held = episode.wait_q("left")
            for _ in range(60):
                episode.command(q={"left": held})
                time.sleep(0.01)
            assert episode.done(success=False, note=error, error=error) == "done"
        outcome = wait_ended(run_seq)
        assert outcome["outcome"] == "failed", (outcome, tail())
        assert outcome["exitcode"] == 0 and outcome["error"] == error, outcome
        assert error in outcome["detail"] and "finished" not in outcome["detail"], outcome
        assert len(_episode_metadata(datasets)) == 3, tail()
        third = _episode_metadata(datasets)[-1]
        assert third["rollout"]["stop_reason"] == f"policy_error: {error}", third["rollout"]
        assert third["policy"]["server"]["stream"]["error"] == error
        # Saved, marked as a failed run, and not labelled a failure of the task.
        assert third["rollout"]["failed"] is True and third["rollout"]["failure"] == error
        assert third["metrics"] == {}
        assert "saved to the dataset, marked as a failed run" in outcome["detail"], outcome
        assert first["rollout"]["failed"] is False and second["rollout"]["failed"] is False
        streams.close()
    finally:
        if program is not None and program.poll() is None:
            program.kill()
        if owner is not None:
            try:
                owner.request({"cmd": "shutdown"}, timeout_s=10.0)
            except Exception:  # noqa: BLE001 - fall through to terminate
                pass
            owner.close()
        try:
            daemon.wait(timeout=60.0)
        except subprocess.TimeoutExpired:
            daemon.terminate()
            try:
                daemon.wait(timeout=30.0)
            except subprocess.TimeoutExpired:
                daemon.kill()


# ---------------------------------------------------------------------------
# Skill runs (policy.kind=skills): how they fail
# ---------------------------------------------------------------------------


SKILL_ERROR = "StaleDataError: stream 'right/q': newest sample is 0.21s old (limit 0.2s)"


@pytest.fixture
def skill_server():
    """A stand-in skill server: accepts any skill, then behaves as asked.

    ``error``: one target, then ``done`` with an error (what the real server
    sends when a skill raises); ``vanish``: one target, then it disconnects;
    ``hold``: keeps holding the origin until the run ends it.
    """
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.server import serve

    state = SimpleNamespace(behaviour="error", servers=[], accept={}, start_frame=None, end_frame=None,
                            metadata={}, initial_hold=False)

    def handler(ws):
        ws.send(msgpack.packb({"serving_backend": stream_gateway.SKILL_BACKEND,
                               "protocol": stream_gateway.SKILL_PROTOCOL_VERSION, **state.metadata}))
        state.hello = hello = msgpack.unpackb(ws.recv(timeout=5.0), raw=False)
        if state.behaviour == "refuse":
            ws.send(msgpack.packb({"type": "refused", "reason": "profile unavailable"}))
            return
        ws.send(msgpack.packb({"type": "accept", "skill": hello["skill"], "commit": "c0ffee",
                               "arguments": hello.get("arguments") or {}, **state.accept}))
        try:
            state.start_frame = start = msgpack.unpackb(ws.recv(timeout=5.0), raw=False)
        except ConnectionClosed:
            return  # The gateway refused a changed contract before START.

        def target():
            ws.send(msgpack.packb({"type": "target", "t_ns": time.monotonic_ns(),
                                   "q": start["origin"]}))

        try:
            if state.behaviour == "ordered":
                for i in range(1, start["lookahead_steps"] + 1):
                    q = {s: (np.asarray(v) + i * 0.001).tolist() for s, v in start["origin"].items()}
                    ws.send(msgpack.packb({"type": "target", "t_ns": time.monotonic_ns(),
                                           "order": [0, i], "q": q, "gripper": {"right": i / 10},
                                           **getattr(state, "extra_target", {})}))
            else:
                target()
            if state.initial_hold:
                ws.send(msgpack.packb({"type": "progress", "results": {
                    "_rollout": {"state": "holding", "attempt": 0}}}))
            if state.behaviour == "vanish":
                return
            if state.behaviour == "error":
                ws.send(msgpack.packb({"type": "done", "success": False, "note": SKILL_ERROR,
                                       "error": SKILL_ERROR}))
            if state.behaviour == "done":
                ws.send(msgpack.packb({"type": "done", "success": True}))
            if state.behaviour in ("exit", "invalid_exit", "exit_fault"):
                ws.send(msgpack.packb({"type": "done", "agent_exit": True,
                                       "success": True if state.behaviour == "invalid_exit" else None,
                                       "error": SKILL_ERROR if state.behaviour == "exit_fault" else None}))
            while True:
                try:
                    message = msgpack.unpackb(ws.recv(timeout=0.01), raw=False)
                except TimeoutError:
                    if state.behaviour == "hold":
                        target()
                    continue
                if message.get("type") == "end":
                    state.end_frame = message
                    return
                if message.get("type") == "status" and "order" in message:
                    if message.get("workspace_rejections") and not hasattr(state, "refusal"):
                        state.refusal = message
                        epoch, posted = message["order"]
                        q = {s: (np.asarray(v) - .001).tolist() for s, v in start["origin"].items()}
                        ws.send(msgpack.packb({"type": "target", "t_ns": time.monotonic_ns(),
                                               "order": [epoch, posted + 1], "q": q}))
                    state.posted = message["order"]
                    state.controllers = message.get("controllers", {})
        except ConnectionClosed:
            return

    def start(behaviour: str, **accept) -> int:
        state.behaviour = behaviour
        state.accept = accept
        server = serve(handler, "127.0.0.1", 0, compression=None)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        state.servers.append(server)
        return server.socket.getsockname()[1]

    state.start = start
    yield state
    for server in state.servers:
        server.shutdown()


def _skill_run(rollout, port: int, *, continuous=False, **make):
    run = rollout.make(**make)
    run.policy.cfg = SimpleNamespace(
        kind="skills", host="127.0.0.1", port=port, name="skills", stream=run.policy.cfg.stream,
        skill=SimpleNamespace(name="wooden_jenga_sweep", arguments={"push_m": 0.03},
                              commit="c0ffee", continuous=continuous, connect_timeout_s=2.0))
    run.policy.skills = True
    return run


def test_measured_origin_refusal_is_reported_without_starting_a_skill(rollout):
    from unittest.mock import Mock

    from dual_flexiv_control.policy.loop import EvalNode
    from dual_flexiv_control.run_reports import EVAL_END, read_report
    from dual_flexiv_control.session import classify_outcome

    run = _skill_run(rollout, 0, continuous=True, control=("right",))
    reason = "right: outside the joint limits at the target (controller and URDF soft bounds)"
    gate = SimpleNamespace(check=Mock(return_value=reason), close=Mock())
    run.policy._workspace_gate = lambda *_: gate
    run.start()
    run.join()
    assert not run.thread.is_alive() and run.error is None
    gate.check.assert_called_once()
    np.testing.assert_array_equal(gate.check.call_args.args[0]["right"], run.brain.q["right"])
    assert run.policy.gateway is None and not run.frames
    assert not run.brain.commands and not run.brain.gripper_commands

    run.policy.close()
    gate.close.assert_called_once()
    node = EvalNode.__new__(EvalNode)
    node.runtime = SimpleNamespace(runtime_dir=str(rollout.runtime_dir))
    node.run_id = "run1"
    node._report_rollout_end(run.policy, run.loop)
    report = read_report(rollout.runtime_dir, node.run_id, EVAL_END)
    assert report["failure"] == f"workspace gate refused the stream origin: {reason}"
    outcome, detail = classify_outcome("eval", 0, False, report["failure"], saved=False)
    assert outcome == "failed" and reason in detail


def test_auto_agent_skips_remote_manual_and_unconfirmed_rollouts(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from dual_flexiv_control.policy import auto_agent

    policy = SimpleNamespace(cfg=SimpleNamespace(host="other-host"),
                             session=SimpleNamespace(runtime_dir=tmp_path))
    peer = {"attached": False}
    gw = SimpleNamespace(server_metadata={"agent": peer}, accepted_run={"launch_id": "a" * 32},
                         progress=None, accepted=0, lost=None, done=None)
    stop = threading.Event()
    resolve = Mock(return_value=("fable", ["test"]))
    launch = Mock(side_effect=OSError("process could not start"))
    monkeypatch.setattr(auto_agent, "_command", resolve)
    monkeypatch.setattr(auto_agent.subprocess, "Popen", launch)
    start = auto_agent.AutoAgent.start
    assert start(policy, gw, stop) is None
    policy.cfg.host = "localhost"
    peer["attached"] = True
    assert start(policy, gw, stop) is None
    peer["attached"] = False
    gw.accepted_run = {}
    assert start(policy, gw, stop) is None
    resolve.assert_not_called()

    gw.accepted_run = {"launch_id": "a" * 32}
    handle = start(policy, gw, stop)
    gw.progress = {"_rollout": {"state": "holding", "attempt": 0}}
    time.sleep(0.2)
    handle.close()
    resolve.assert_not_called()  # no accepted target yet
    launch.assert_not_called()
    gw.accepted = 1
    handle = start(policy, gw, stop)
    assert _wait(lambda: launch.called)
    handle.close()
    launch.assert_called_once()
    assert not stop.is_set()


def test_auto_agent_answers_once_and_disconnects_on_stop(rollout, skill_server, monkeypatch):
    """Real eval, gateway, agent subprocess and sockets. Only the provider and rig are fake."""
    import json
    from dataclasses import replace
    from tempfile import TemporaryDirectory

    from websockets.exceptions import ConnectionClosed
    from websockets.sync.server import unix_serve

    launch_id = "b" * 32
    skill_server.metadata = {"agent": {"mode": "continuous", "attached": False}}
    skill_server.initial_hold = True
    port = skill_server.start("hold", agent_mode="continuous", profile="wooden_jenga_sweep",
                              launch_id=launch_id)
    run = _skill_run(rollout, port, continuous=True)
    replies = []
    disconnected = threading.Event()

    def decision(ws):
        assert ws.request.headers["X-DFC-Launch-Id"] == launch_id
        assert ws.request.headers["X-DFC-Agent-Model"] == "anthropic%3Aclaude-fable-5-2"
        ws.send(json.dumps({"type": "decision", "run_id": launch_id, "id": "first",
                            "question": "Choose", "choices": ["hold", "test"], "context": {},
                            "images": {"left": "private-image"}, "timeout_s": 10}))
        replies.append(json.loads(ws.recv(timeout=3)))
        with pytest.raises(ConnectionClosed):
            ws.recv(timeout=4)
        disconnected.set()

    with TemporaryDirectory() as root:
        run.policy.session = replace(run.policy.session, runtime_dir=root)
        directory = Path(root) / "agent"
        directory.mkdir(mode=0o700)
        (directory / "auto-attach.yaml").write_text("agent: fable\n")
        script = directory / "fake-agent"
        agent_src = str(Path(CLIENT_SRC).parents[1] / "dfc_agent" / "src")
        script.write_text(f"""#!{sys.executable}
import sys, os
from unittest.mock import MagicMock
from types import SimpleNamespace
sys.path[:0] = [{CLIENT_SRC!r}, {agent_src!r}]
assert 'PYTHONPATH' not in os.environ
assert '--send-images' not in sys.argv
sys.modules['anthropic'] = fake = MagicMock()
fake.Anthropic.return_value.messages.create.return_value = SimpleNamespace(
    stop_reason='end_turn', content=[SimpleNamespace(type='text', text='{{"choice":"hold"}}')])
from dfc_agent.cli import main
raise SystemExit(main())
""")
        script.chmod(0o700)
        monkeypatch.setenv("DFC_AGENT_BIN", str(script))
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
        with unix_serve(decision, str(directory / "agent.sock")) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                run.start()
                assert _wait(lambda: replies, timeout_s=5), run.error
                assert replies == [{"type": "choice", "id": "first", "choice": "hold",
                                    "model": "anthropic:claude-fable-5-2"}]
                assert run.thread.is_alive() and not run.brain.gripper_commands
            finally:
                run.stop.set()
                run.join(timeout=2)
                server.shutdown()
            assert not run.thread.is_alive() and run.error is None
            assert disconnected.wait(1)


def _native_handover(rollout, skill_server, behaviour="hold"):
    """A real gateway with synthetic native controllers, no hardware or arm threads."""
    from dataclasses import replace

    from dual_flexiv_control.interfaces.flexiv import joint_limits_stream_name
    from dual_flexiv_control.interfaces.flexiv.source import _rdk_mode_code

    port = skill_server.start(behaviour, agent_mode="continuous", profile="wooden_jenga_sweep")
    run = _skill_run(rollout, port, continuous=True, num_timesteps=1, silence_timeout_s=0.2)
    run.policy.session = replace(run.policy.session, simulated=False)
    run.gate = SimpleNamespace(check=lambda *_: None, source_error=lambda: None, close=lambda: None)
    run.policy._workspace_gate = lambda *_: run.gate
    for arm in run.loop.control_arms.values():
        arm.rt_streaming = True
        arm.control = SimpleNamespace(**vars(_QPOS), mode="NRT_JOINT_IMPEDANCE")
    run.phase = {"left": "idle", "right": "idle"}
    modes = {"idle": _rdk_mode_code("IDLE"), "primitive": _rdk_mode_code("NRT_PRIMITIVE_EXECUTION"),
             "ready": _rdk_mode_code("NRT_JOINT_IMPEDANCE")}
    frozen = {}

    def latest(name):
        side, signal = name.split("/")
        if name == joint_limits_stream_name(side):
            return _samples([-3.] * 7 + [3.] * 7)
        phase = run.phase[side]
        if phase == "blackout":
            return frozen[name]
        if signal == "q":
            samples = _samples(run.brain.q[side], age_s=0.3 if phase == "stale_q" else 0.0)
        else:
            assert signal == "status"
            # Python advertises control_active before native control is ready.
            mode = modes["ready"] if phase in ("stale_q", "estop") else modes[phase]
            samples = _samples([1., float(phase == "estop"), 1., 1., mode])
        frozen[name] = samples
        return samples

    run.brain.latest = latest
    return run


@pytest.mark.parametrize("fault", [None, "stale", "partial", "stop"])
def test_ordered_control_loop_checks_freshness_and_posts_before_ack(rollout, skill_server, fault):
    run = _native_handover(rollout, skill_server, "ordered")
    skill_server.accept["ordered_rate_hz"] = 100
    run.gate.sides = run.gate.rig_sides = ["left", "right"]
    run.gate.scene_sha256, run.gate.coverage = "synthetic", {}
    run.phase.update(left="ready", right="ready")
    run.policy.cfg.stream.max_age_ms = 200
    paused, release = threading.Event(), threading.Event()

    def check(_q, _previous=None):
        if threading.current_thread().name == "dfc-collision":
            paused.set()
            assert release.wait(2)

    run.gate.check = check
    run.start()
    try:
        assert paused.wait(2)
        count = len(run.brain.commands)
        assert _wait(lambda: len(run.brain.commands) >= count + 4)
        assert not run.brain.gripper_commands
        if fault == "stale":
            run.phase["right"] = "stale_q"
        elif fault == "partial":
            executor = run.loop.action_executor
            step = executor.step

            def incomplete(row, **kwargs):
                action, commands = step(row, **kwargs)
                commands.pop("left")
                return action, commands

            executor.step = incomplete
        elif fault == "stop":
            run.stop.set()
        release.set()
        if fault is None:
            assert _wait(lambda: getattr(skill_server, "posted", None) == [0, 3])
        elif fault != "stop":
            assert _wait(lambda: run.policy.failure)
    finally:
        release.set()
        run.stop.set()
        run.join(timeout=3)
    assert run.error is None and not run.thread.is_alive()
    if fault is None:
        assert run.policy.gateway.accepted == 3
        right = [v[0] for side, v, _ in run.brain.commands if side == "right"]
        np.testing.assert_allclose(np.unique(right), run.brain.q["right"][0] + np.arange(4) * 0.001)
        assert run.policy.server_metadata["stream"]["lookahead"]["capacity"] == 3
    else:
        assert run.policy.gateway.accepted == 0 and not run.brain.gripper_commands
        if fault == "stale":
            assert "stale joint telemetry" in run.policy.failure
        elif fault == "partial":
            assert "pack a complete" in run.policy.failure


def test_continuous_controller_ack_is_independent_of_order_credit(rollout, skill_server):
    from dataclasses import replace

    run = _native_handover(rollout, skill_server, "ordered")
    run.policy.session = replace(run.policy.session, dynamic_control=True)
    skill_server.accept["ordered_rate_hz"] = 100
    skill_server.extra_target = {"controllers": {
        "left": {"mode": "cartesian_force"}, "right": {"mode": "joint_impedance",
                                                         "stiffness_scale": 0.6}}}
    run.gate.sides = run.gate.rig_sides = ["left", "right"]
    run.gate.scene_sha256, run.gate.coverage = "synthetic", {}
    run.phase.update(left="ready", right="ready")
    run.policy.cfg.stream.max_age_ms = 200
    run.policy.cfg.stream.silence_timeout_s = 2
    stopped = threading.Event()
    released = threading.Event()
    requests = {}
    run.brain.stop_arms = stopped.set
    run.brain.request_controller = lambda side, row: requests.update({side: row.copy()})

    def feedback(side):
        if side == "left" and not released.is_set():
            return SimpleNamespace(n=0)
        return _samples(np.r_[requests[side], np.zeros(7)])

    run.brain.applied_controller = feedback
    run.start()
    try:
        assert _wait(lambda: getattr(skill_server, "posted", None) == [0, 3])
        assert skill_server.hello["dynamic_control"] == 1
        assert set(skill_server.controllers) == {"right"}
        np.testing.assert_array_equal(run.brain.last_q("left"), run.brain.q["left"])
        np.testing.assert_allclose(run.brain.last_q("right"), run.brain.q["right"] + 0.003)
        released.set()
        assert _wait(lambda: "left" in skill_server.controllers)
        assert skill_server.controllers["left"]["mode"] == "cartesian_force"
        assert skill_server.controllers["right"]["stiffness_scale"] == [0.6] * 7
    finally:
        run.stop.set()
        run.join(timeout=3)
    assert stopped.is_set() and run.error is None


def test_continuous_native_handover_holds_until_both_controllers_are_ready(rollout, skill_server):
    run = _native_handover(rollout, skill_server)
    run.start()

    def still_waiting():
        posted = len(run.brain.commands)
        assert _wait(lambda: len(run.brain.commands) >= posted + 8)
        assert skill_server.start_frame is None and not run.frames
        assert not run.brain.gripper_commands

    still_waiting()
    run.phase.update(left="blackout", right="blackout")
    time.sleep(0.27)  # Longer than the live sender's 0.2 s telemetry watchdog.
    still_waiting()
    run.phase.update(left="primitive", right="primitive")
    still_waiting()  # MoveJ telemetry alone doesn't signal impedance control.
    run.phase["left"] = "ready"
    still_waiting()
    run.phase.update(left="stale_q", right="ready")
    still_waiting()  # The earlier-ready arm must still be reporting fresh q.
    run.phase["left"] = "ready"
    assert _wait(lambda: len(run.frames) >= 3)
    run.stop.set()
    run.join(timeout=2)
    assert not run.thread.is_alive() and run.error is None and not run.policy.failure
    assert skill_server.start_frame["type"] == "start"
    for side, command, _ in run.brain.commands:
        np.testing.assert_allclose(command[:7], run.brain.q[side])
    for side, target in skill_server.start_frame["origin"].items():
        np.testing.assert_allclose(target, run.brain.q[side])
    assert not run.brain.gripper_commands


@pytest.mark.parametrize("ending", ["stop", "timeout", "refuse", "estop", "workspace"])
def test_continuous_native_handover_can_end_before_start(rollout, skill_server, monkeypatch, ending):
    from dual_flexiv_control.policy import stream

    if ending == "timeout":
        monkeypatch.setattr(stream, "_ORIGIN_TIMEOUT_S", 0.15)
    run = _native_handover(rollout, skill_server, "refuse" if ending == "refuse" else "hold")
    run.start()
    if ending in ("stop", "estop", "workspace"):
        assert _wait(lambda: len(run.brain.commands) >= 8)
        if ending == "stop":
            run.stop.set()
        elif ending == "estop":
            run.phase["left"] = "estop"
        else:
            run.gate.source_error = lambda: "geometry changed"
    run.join(timeout=2)
    assert not run.thread.is_alive()
    if ending == "stop":
        assert run.error is None and run.policy.failure is None
    else:
        assert isinstance(run.error, PolicyUnavailable)
        reason = {"timeout": "timed out", "refuse": "profile unavailable", "estop": "E-stop",
                  "workspace": "geometry changed"}[ending]
        assert reason in str(run.error)
    if ending == "refuse":
        assert not run.brain.commands
    else:
        assert run.brain.commands
    assert skill_server.start_frame is None and not run.frames
    assert not run.brain.gripper_commands


def test_continuous_rollout_holds_measured_origin_past_horizon_until_stop(rollout, skill_server):
    port = skill_server.start("hold", agent_mode="continuous", profile="wooden_jenga_sweep",
                              launch_id="b" * 32, summary="x" * 70000)
    run = _skill_run(rollout, port, continuous=True, num_timesteps=2,
                     initial_q={"left": HOME + 0.3, "right": HOME + 0.4})
    run.start()
    assert _wait(lambda: len(run.frames) >= 8)
    assert run.thread.is_alive()
    run.stop.set()
    run.join()
    assert run.error is None and run.policy.failure is None
    assert _wait(lambda: skill_server.end_frame is not None)
    assert skill_server.end_frame["reason"] == stream_gateway.END_STOPPED
    assert run.loop.timesteps_done == len(run.frames)
    assert skill_server.hello["max_duration_s"] is None
    assert skill_server.hello["agent_mode"] == "continuous"
    assert skill_server.hello["profile"] == "wooden_jenga_sweep"
    for side, target in skill_server.start_frame["origin"].items():
        np.testing.assert_allclose(target, run.brain.q[side])
    assert run.brain.commands and not run.brain.gripper_commands
    for side, command, _ in run.brain.commands:
        np.testing.assert_allclose(command[:7], run.brain.q[side])
    recorded = run.policy.server_metadata["skill"]
    assert recorded["profile"] == "wooden_jenga_sweep" and recorded["name"] is None
    assert recorded["launch_id"] == "b" * 32 and recorded["commit"] == "c0ffee"
    assert run.policy.server_metadata["stream"]["program_entry"]["skill"] is None


@pytest.mark.parametrize(("continuous", "accept"), [
    (True, {}),  # Legacy server.
    (False, {"agent_mode": "continuous", "profile": "wooden_jenga_sweep"}),
    (True, {"agent_mode": "continuous", "profile": "different"}),
    (True, {"agent_mode": "continuous", "profile": "wooden_jenga_sweep", "commit": "other"}),
])
def test_skill_gateway_refuses_contract_change_before_start(rollout, skill_server, continuous, accept):
    run = _skill_run(rollout, skill_server.start("hold", **accept),
                     continuous=continuous, num_timesteps=1)
    run.start()
    run.join(timeout=2)
    assert isinstance(run.error, PolicyUnavailable)
    assert "changed" in str(run.error)
    assert skill_server.start_frame is None
    assert not run.brain.commands and not run.brain.gripper_commands


@pytest.mark.parametrize(("behaviour", "reason"), [
    ("vanish", "policy_disconnected:"), ("error", "policy_error:"), ("silent", "policy_silent:"),
    ("done", "policy_error:"), ("exit", "policy_error:"), ("invalid_exit", "policy_error:"),
    ("exit_fault", "policy_error:"),
])
def test_continuous_rollout_keeps_stream_watchdogs(rollout, skill_server, behaviour, reason):
    port = skill_server.start(behaviour, agent_mode="continuous", profile="wooden_jenga_sweep")
    run = _skill_run(rollout, port, continuous=True, num_timesteps=1, silence_timeout_s=0.2)
    run.start()
    run.join(timeout=2)
    assert not run.thread.is_alive()
    assert run.error is None and run.policy.failure
    assert run.loop.stop_reason.startswith(reason)
    assert "agent_exit" not in skill_server.hello
    if behaviour != "vanish":
        assert _wait(lambda: skill_server.end_frame is not None)
        assert skill_server.end_frame["reason"] == stream_gateway.END_ERROR
        assert skill_server.end_frame["detail"] == run.loop.stop_reason


@pytest.mark.parametrize("fault", ["workspace_gate", "eef_out_of_bounds"])
def test_continuous_safety_fault_reaches_server_as_error(rollout, skill_server, monkeypatch, fault):
    port = skill_server.start("hold", agent_mode="continuous", profile="wooden_jenga_sweep")
    run = _skill_run(rollout, port, continuous=True, num_timesteps=1)
    if fault == "workspace_gate":
        gate = SimpleNamespace(check=lambda *_: None, close=lambda: None,
                               source_error=lambda: "geometry changed" if len(run.frames) >= 3 else None)
        monkeypatch.setattr(run.policy, "_workspace_gate", lambda *_: gate)
    else:
        run.loop.eef_bounds = {"left": (np.zeros(3), np.ones(3))}
        latest = run.brain.latest

        def sample(name):
            if name == "left/eef":
                return _samples([2.0 if len(run.frames) >= 3 else 0.5, 0.5, 0.5])
            return latest(name)

        monkeypatch.setattr(run.brain, "latest", sample)
    run.start()
    run.join(timeout=2)
    assert not run.thread.is_alive() and run.error is None
    assert run.policy.failure.startswith(fault)
    assert _wait(lambda: skill_server.end_frame is not None)
    assert skill_server.end_frame["reason"] == stream_gateway.END_ERROR
    assert skill_server.end_frame["detail"] == run.loop.stop_reason


def test_continuous_stop_during_connection_posts_no_target(rollout, skill_server, monkeypatch):
    port = skill_server.start("hold", agent_mode="continuous", profile="wooden_jenga_sweep")
    run = _skill_run(rollout, port, continuous=True)
    connect = run.policy.open

    def stop_during_handshake(**kwargs):
        gateway = connect(**kwargs)
        run.stop.set()
        return gateway

    monkeypatch.setattr(run.policy, "open", stop_during_handshake)
    run.start()
    run.join(timeout=2)
    assert not run.thread.is_alive() and run.error is None
    assert not run.brain.commands and not run.brain.gripper_commands


def test_a_skill_that_ends_with_an_error_fails_the_rollout(rollout, skill_server):
    run = _skill_run(rollout, skill_server.start("error"), num_timesteps=10_000)
    run.start()
    run.join()
    assert run.error is None
    assert run.policy.failure == SKILL_ERROR
    assert run.policy.skill_name == "wooden_jenga_sweep"
    assert run.loop.stop_reason == f"policy_error: {SKILL_ERROR}"
    assert run.policy.server_metadata["skill"]["name"] == "wooden_jenga_sweep"


def test_a_skill_server_that_disconnects_fails_the_rollout(rollout, skill_server):
    run = _skill_run(rollout, skill_server.start("vanish"), num_timesteps=10_000)
    run.start()
    run.join()
    assert run.error is None
    assert run.policy.failure is not None
    assert run.policy.failure.startswith("policy_disconnected:")


def test_a_skill_cut_off_by_the_time_limit_fails_the_rollout(rollout, skill_server):
    run = _skill_run(rollout, skill_server.start("hold"), num_timesteps=10)
    run.start()
    run.join()
    assert run.error is None and run.loop.timesteps_done == 10
    assert "did not finish within the run's time limit" in run.policy.failure


def test_the_operator_stopping_a_skill_is_not_a_failure(rollout, skill_server):
    run = _skill_run(rollout, skill_server.start("hold"), num_timesteps=10_000)
    run.start()
    assert _wait(lambda: run.policy.gateway is not None and run.policy.gateway.accepted > 3)
    run.stop.set()
    run.join()
    assert run.error is None
    assert run.policy.failure is None


def test_auto_agent_images_require_explicit_opt_in(tmp_path):
    import socket

    from dual_flexiv_control.policy.auto_agent import _command

    tmp_path.chmod(0o700)
    settings = tmp_path / "auto-attach.yaml"
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(tmp_path / "agent.sock"))
        settings.write_text("agent: opus\n")
        assert "--send-images" not in _command(tmp_path, "launch")[1]
        assert "--design-reviewer" not in _command(tmp_path, "launch")[1]
        settings.write_text("agent: opus\ndesign_reviewer: /opt/dfc/scripts/dfc-reflect\n")
        assert _command(tmp_path, "launch")[1][-2:] == ["--design-reviewer", "/opt/dfc/scripts/dfc-reflect"]
        settings.write_text("agent: opus\ndesign_reviewer: true\n")
        with pytest.raises(ValueError, match="design_reviewer"):
            _command(tmp_path, "launch")
        settings.write_text("agent: opus\nsend_images: 'false'\n")
        with pytest.raises(ValueError, match="send_images"):
            _command(tmp_path, "launch")
        settings.write_text("agent: opus\nsend_images: true\n")
        assert "--send-images" in _command(tmp_path, "launch")[1]


def test_auto_agent_stops_child_when_gateway_finishes(monkeypatch, tmp_path):
    from unittest.mock import MagicMock
    from dual_flexiv_control.policy import auto_agent

    gateway = SimpleNamespace(progress={"_rollout": {"state": "holding"}}, accepted=1,
                              done=None, lost=None)
    child = MagicMock()
    child.__enter__.return_value = child
    child.poll.return_value = None
    def start(*args, **kwargs):
        gateway.done = {"error": "controller stopped"}
        return child
    monkeypatch.setattr(auto_agent, "_command", lambda *a: ("opus", ["fake"]))
    monkeypatch.setattr(auto_agent.subprocess, "Popen", start)
    agent = auto_agent.AutoAgent(tmp_path, "a" * 32, gateway, threading.Event())
    agent._thread.start()
    agent._thread.join(timeout=2)
    assert not agent._thread.is_alive()
    child.wait.assert_called_once_with(timeout=0.5)
    child.terminate.assert_called_once_with()
    child.kill.assert_not_called()


def test_auto_agent_follows_the_agent_switch_during_a_rollout(monkeypatch, tmp_path):
    from unittest.mock import MagicMock
    from dual_flexiv_control import agent_loop
    from dual_flexiv_control.policy import auto_agent

    directory = tmp_path / "agent"
    directory.mkdir(mode=0o700)
    agent_loop.switch(tmp_path, False)
    gateway = SimpleNamespace(progress={"_rollout": {"state": "holding", "attempt": 0}}, accepted=1,
                              done=None, lost=None)
    children = []

    def launch(*args, **kwargs):
        child = MagicMock()
        child.poll.return_value = None
        children.append(child)
        return child

    monkeypatch.setattr(auto_agent, "_command", lambda *a: ("opus", ["fake"]))
    monkeypatch.setattr(auto_agent.subprocess, "Popen", launch)
    agent = auto_agent.AutoAgent(directory, "a" * 32, gateway, threading.Event())
    agent._thread.start()
    try:
        time.sleep(0.8)
        assert not children  # switched off: the rollout holds with nobody attached
        # An operator ran skills meanwhile. Switching on still attaches at the next hold.
        gateway.progress = {"_rollout": {"state": "holding", "attempt": 3}}
        agent_loop.switch(tmp_path, True)
        assert _wait(lambda: len(children) == 1, timeout_s=3)
        agent_loop.switch(tmp_path, False)
        assert _wait(lambda: children[0].terminate.called, timeout_s=3)
        # An agent that exits by itself is not started again while the switch stays on.
        agent_loop.switch(tmp_path, True)
        assert _wait(lambda: len(children) == 2, timeout_s=3)
        children[1].poll.return_value = 1
        time.sleep(0.8)
        assert len(children) == 2
    finally:
        agent.close()


def test_ordered_gate_refusal_returns_credit_and_allows_a_checked_replacement(rollout, skill_server):
    from dual_flexiv_control.policy.workspace_gate import TargetRefusal

    run = _native_handover(rollout, skill_server, "ordered")
    skill_server.accept["ordered_rate_hz"] = 100
    run.gate.sides = run.gate.rig_sides = ["left", "right"]
    run.gate.scene_sha256, run.gate.coverage = "synthetic", {}
    run.phase.update(left="ready", right="ready")
    run.policy.cfg.stream.max_age_ms = 200
    origin = run.brain.q["right"].copy()
    checked = []

    def check(q, previous=None):
        if threading.current_thread().name == "dfc-collision":
            checked.append((previous["right"].copy(), q["right"].copy()))
            if q["right"][0] > origin[0]:
                return TargetRefusal("workspace gate: camera mount clearance")

    run.gate.check = check
    run.start()
    try:
        assert _wait(lambda: getattr(skill_server, "posted", None) == [1, 1])
        assert skill_server.refusal["order"] == [1, 0]
        assert "camera mount" in skill_server.refusal["last_reject"]
        assert run.thread.is_alive() and not run.policy.failure
    finally:
        run.stop.set()
        run.join(timeout=3)
    assert run.error is None and not run.policy.failure
    assert len(checked) == 2
    np.testing.assert_allclose(checked[1], [origin, origin - .001])
    assert not run.brain.gripper_commands
    assert run.policy.gateway.rejected == 1 and run.policy.gateway.accepted == 1
    assert all(v[0] <= origin[0] for side, v, _ in run.brain.commands if side == "right")
