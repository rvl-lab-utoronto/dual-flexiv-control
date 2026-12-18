"""PolicyClient / Episode against a stand-in for the control service's gateway."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time

import numpy as np
import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import unix_serve

from conftest import publish_manifest
from dfc_policy_client import PolicyClient
from dfc_policy_client import ProtocolError
from dfc_policy_client import Rate
from dfc_policy_client import StaleDataError
from dfc_policy_client import protocol

HOME = [0.0, -0.7, 0.0, 1.57, 0.0, 0.7, 0.0]


def _wait(predicate, timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


class FakeGateway:
    """Speaks the service side of the protocol; one commanding client at a time."""

    def __init__(self, path: str, streams_dir: str, **hello) -> None:
        self.path = path
        self.hello = {
            "type": "hello", "protocol": protocol.PROTOCOL_VERSION, "run_id": "run1",
            "streams_dir": streams_dir, "task": "demo", "instruction": "hold still",
            "dry_run": False, "max_duration_s": 30.0, "sides": ["right"],
            "arms": {"right": {"dof": 7, "home": HOME, "gripper": True}},
            "limits": {"command_rate_hz": 200.0, "max_age_ms": 50.0, "max_joint_vel": 1.5},
        }
        self.hello.update(hello)
        self.received: list[dict] = []
        self.client_hello: dict | None = None
        self.conn = None
        self.disconnected = threading.Event()
        self.refuse: dict | None = None
        self._server = unix_serve(self._handle, path, compression=None)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def _handle(self, ws) -> None:
        try:
            first = protocol.decode(ws.recv())
            if self.refuse is not None:
                ws.send(protocol.encode(self.refuse))
                return
            if self.conn is not None:
                ws.send(protocol.encode({"type": "end", "reason": "busy", "detail": ""}))
                return
            self.client_hello = first
            self.conn = ws
            ws.send(protocol.encode(self.hello))
            for frame in ws:
                self.received.append(protocol.decode(frame))
        except ConnectionClosed:
            pass
        finally:
            if self.conn is ws:
                self.conn = None
                self.disconnected.set()

    def send(self, message: dict) -> None:
        self.conn.send(protocol.encode(message))

    def end(self, reason: str, detail: str = "") -> None:
        conn = self.conn
        conn.send(protocol.encode({"type": "end", "reason": reason, "detail": detail}))
        conn.close()

    def targets(self) -> list[dict]:
        return [m for m in self.received if m["type"] == "target"]

    def close(self) -> None:
        self._server.shutdown()
        self._thread.join(timeout=2.0)


@pytest.fixture
def sockdir():
    d = tempfile.mkdtemp(prefix="dfcp-")  # short: sun_path is ~107 bytes
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def rig(tmp_path, shm_dir, make_ring, sockdir):
    streams_dir = tmp_path / "runtime" / "run1" / "streams"
    q = make_ring("dfc_run1_right_q", capacity=16, dim=7)
    publish_manifest(streams_dir, "right/q", "dfc_run1_right_q", q)
    path = os.path.join(sockdir, "policy.sock")
    made: list[FakeGateway] = []

    def gateway(**hello) -> FakeGateway:
        made.append(FakeGateway(path, str(streams_dir), **hello))
        return made[-1]

    client = PolicyClient(tmp_path / "runtime", socket=path, name="test-program",
                          retry_s=0.02, shm_dir=str(shm_dir))
    yield type("Rig", (), dict(gateway=staticmethod(gateway), client=client, q=q, path=path))
    for g in made:
        g.close()


def test_socket_path_is_short_stable_and_distinct_per_runtime_dir(tmp_path):
    deep = tmp_path / ("x" * 120) / "runtime"
    path = protocol.socket_path(deep)
    assert len(path) < 100
    assert path == protocol.socket_path(str(deep) + "/")
    assert path != protocol.socket_path(tmp_path / "other")
    assert "dfc-policy-" in os.path.basename(path)


def test_waiting_for_a_run_times_out_when_none_starts(rig):
    t0 = time.monotonic()
    assert rig.client.wait_for_episode(timeout_s=0.15) is None
    assert 0.1 < time.monotonic() - t0 < 2.0
    assert list(rig.client.episodes(timeout_s=0.05)) == []


def test_a_gateway_that_drops_the_connection_mid_handshake_means_keep_waiting(rig):
    """A run that just ended still has its socket for an instant: it accepts and
    hangs up. The program must go on waiting, not crash."""
    import socket

    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(rig.path)
    listener.listen(4)
    stop = threading.Event()

    def hang_up() -> None:
        listener.settimeout(0.05)
        while not stop.is_set():
            try:
                conn, _addr = listener.accept()
            except OSError:
                continue
            conn.close()

    thread = threading.Thread(target=hang_up, daemon=True)
    thread.start()
    try:
        assert rig.client.wait_for_episode(timeout_s=0.3) is None  # several attempts, no raise
    finally:
        stop.set()
        thread.join(timeout=2.0)
        listener.close()
        os.unlink(rig.path)
    # ...and the same program then joins the next run normally.
    gw = rig.gateway()
    with rig.client.wait_for_episode(3.0) as episode:
        assert episode.active and gw.client_hello["name"] == "test-program"


def test_a_peer_that_is_not_a_gateway_at_all_means_keep_waiting(rig):
    import socket

    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(rig.path)
    listener.listen(4)

    def garbage() -> None:
        try:
            conn, _addr = listener.accept()
            conn.recv(4096)
            conn.sendall(b"this is not HTTP\r\n\r\n")
            conn.close()
        except OSError:
            pass

    thread = threading.Thread(target=garbage, daemon=True)
    thread.start()
    try:
        assert rig.client._try_connect() is None
    finally:
        thread.join(timeout=2.0)
        listener.close()
        os.unlink(rig.path)


def test_connects_when_a_run_starts_later(rig):
    found: list = []
    thread = threading.Thread(target=lambda: found.append(rig.client.wait_for_episode(5.0)))
    thread.start()
    time.sleep(0.1)  # the program is already waiting, as the lifecycle requires
    gw = rig.gateway()
    thread.join(timeout=5.0)
    episode = found[0]
    try:
        assert episode is not None and episode.active
        assert gw.client_hello["name"] == "test-program"
        assert gw.client_hello["protocol"] == protocol.PROTOCOL_VERSION
        assert gw.client_hello["pid"] == os.getpid()
    finally:
        episode.close()


def test_episode_exposes_what_the_service_announced(rig):
    rig.gateway(dry_run=True)
    with rig.client.wait_for_episode(2.0) as episode:
        assert episode.sides == ["right"]
        assert (episode.task, episode.instruction) == ("demo", "hold still")
        assert episode.dry_run is True
        assert episode.dof("right") == 7 and episode.has_gripper("right")
        assert episode.home("right").tolist() == HOME
        assert episode.command_rate_hz == 200.0 and episode.max_age_ms == 50.0
        assert episode.rate().period_s == pytest.approx(0.005)
        assert episode.rate(10).period_s == pytest.approx(0.1)


def test_command_sends_a_timestamped_absolute_target(rig):
    gw = rig.gateway()
    with rig.client.wait_for_episode(2.0) as episode:
        before = time.monotonic_ns()
        assert episode.command(q={"right": np.asarray(HOME)}, gripper={"right": 0.25}) is True
        assert _wait(lambda: len(gw.targets()) == 1)
        target = gw.targets()[0]
        assert target["q"] == {"right": HOME}
        assert target["gripper"] == {"right": 0.25}
        assert before <= target["t_ns"] <= time.monotonic_ns()
        episode.command(q={"right": HOME})
        assert _wait(lambda: len(gw.targets()) == 2)
        assert "gripper" not in gw.targets()[1]  # omitted, so the gripper holds


@pytest.mark.parametrize("enabled", [True, False])
def test_controller_changes_require_matching_arm_and_capability(rig, enabled):
    gw = rig.gateway(**({"dynamic_control": 1} if enabled else {}))
    controls = {"right": {"mode": "cartesian_force"}}
    with rig.client.wait_for_episode(2.0) as episode:
        if enabled:
            with pytest.raises(ValueError, match="matching arm"):
                episode.command({"right": HOME}, controllers={"left": controls["right"]})
            episode.command({"right": HOME}, controllers=controls)
            assert _wait(lambda: len(gw.targets()) == 1)
            assert gw.targets()[0]["controllers"] == controls
        else:
            with pytest.raises(ValueError, match="does not support"):
                episode.command({"right": HOME}, controllers=controls)
            assert not gw.targets()


@pytest.mark.parametrize("q, gripper, match", [
    ({"right": [0.0] * 6}, None, "6 values, expected 7"),
    ({"right": [float("nan")] + [0.0] * 6}, None, "not finite"),
    ({"right": [float("inf")] + [0.0] * 6}, None, "not finite"),
    ({"left": [0.0] * 7}, None, "does not command arm 'left'"),
    ({}, None, "at least one arm"),
    ({"right": HOME}, {"right": 1.5}, r"must be in \[0, 1\]"),
    ({"right": HOME}, {"left": 0.5}, "does not command arm 'left'"),
])
def test_nonsense_targets_raise_and_are_never_sent(rig, q, gripper, match):
    gw = rig.gateway()
    with rig.client.wait_for_episode(2.0) as episode:
        with pytest.raises(ValueError, match=match):
            episode.command(q=q, gripper=gripper)
        episode.command(q={"right": HOME})  # the episode itself is unharmed
        assert _wait(lambda: len(gw.targets()) == 1)
        assert gw.targets()[0]["q"] == {"right": HOME}


def test_gripper_target_is_refused_for_an_arm_without_one(rig):
    rig.gateway(arms={"right": {"dof": 7, "home": HOME, "gripper": False}})
    with rig.client.wait_for_episode(2.0) as episode:
        with pytest.raises(ValueError, match="no gripper"):
            episode.command(q={"right": HOME}, gripper={"right": 0.5})


def test_home_is_an_error_when_the_task_defines_none(rig):
    rig.gateway(arms={"right": {"dof": 7, "home": None, "gripper": False}})
    with rig.client.wait_for_episode(2.0) as episode:
        with pytest.raises(KeyError, match="no home pose"):
            episode.home("right")


def test_reads_measured_joints_and_refuses_stale_ones(rig):
    rig.gateway()
    with rig.client.wait_for_episode(2.0) as episode:
        with pytest.raises(StaleDataError, match="no sample yet"):
            episode.q("right")
        rig.q.append(np.arange(7.0), t_ns=time.monotonic_ns())
        assert episode.q("right").tolist() == list(range(7))
        assert episode.latest("right/q").n == 1 and episode.last("right/q", 4).n == 1
        rig.q.append(np.zeros(7), t_ns=time.monotonic_ns() - 3_000_000_000)
        with pytest.raises(StaleDataError, match="old"):
            episode.q("right")
        assert episode.q("right", max_age_s=None).tolist() == [0.0] * 7


def test_wait_q_rides_out_a_telemetry_pause_at_the_start_of_a_run(rig):
    rig.gateway()
    with rig.client.wait_for_episode(2.0) as episode:
        rig.q.append(np.zeros(7), t_ns=time.monotonic_ns() - 1_000_000_000)  # pre-handover
        with pytest.raises(StaleDataError, match="old"):
            episode.wait_q("right", timeout_s=0.1)
        timer = threading.Timer(
            0.15, lambda: rig.q.append(np.ones(7), t_ns=time.monotonic_ns()))
        timer.start()
        t0 = time.monotonic()
        assert episode.wait_q("right", timeout_s=3.0).tolist() == [1.0] * 7
        assert 0.1 < time.monotonic() - t0 < 1.0
        timer.join()


def test_the_service_ending_the_run_ends_the_episode(rig):
    gw = rig.gateway()
    episode = rig.client.wait_for_episode(2.0)
    try:
        gw.end("stopped", "operator pressed stop")
        assert episode.wait(2.0)
        assert not episode.active
        assert (episode.end_reason, episode.end_detail) == ("stopped", "operator pressed stop")
        assert episode.command(q={"right": HOME}) is False  # no error, just over
    finally:
        episode.close()


def test_losing_the_connection_ends_the_episode(rig):
    gw = rig.gateway()
    episode = rig.client.wait_for_episode(2.0)
    try:
        gw.conn.close()
        assert episode.wait(2.0)
        assert episode.end_reason == protocol.END_DISCONNECTED
        assert episode.command(q={"right": HOME}) is False
    finally:
        episode.close()


def test_closing_the_episode_disconnects_so_the_service_can_end_the_run(rig):
    gw = rig.gateway()
    episode = rig.client.wait_for_episode(2.0)
    episode.close()
    assert gw.disconnected.wait(2.0)
    assert not episode.active and episode.end_reason == protocol.END_DISCONNECTED
    episode.close()  # idempotent


def test_done_reports_the_outcome_and_returns_the_end_reason(rig):
    gw = rig.gateway()
    with rig.client.wait_for_episode(2.0) as episode:
        def service() -> None:
            assert _wait(lambda: any(m["type"] == "done" for m in gw.received))
            gw.end("done")
        threading.Thread(target=service, daemon=True).start()
        assert episode.done(success=True, note="grasped") == "done"
        done = [m for m in gw.received if m["type"] == "done"][0]
        assert done["success"] is True and done["note"] == "grasped"


def test_agent_exit_is_negotiated_and_ungraded(rig):
    gw = rig.gateway(agent_exit=True)
    with rig.client.wait_for_episode(2.0) as episode:
        with pytest.raises(ValueError):
            episode.done(success=True, agent_exit=True)
        def service():
            assert _wait(lambda: any(m["type"] == "done" for m in gw.received))
            gw.end("agent_exit")
        threading.Thread(target=service, daemon=True).start()
        assert episode.done(agent_exit=True) == "agent_exit"
        assert gw.received == [{"type": "done", "agent_exit": True, "success": None, "note": ""}]


def test_status_tracks_rejected_targets(rig, caplog):
    gw = rig.gateway()
    with rig.client.wait_for_episode(2.0) as episode:
        assert episode.rejected == 0 and episode.late == 0
        with caplog.at_level("WARNING", logger="dfc_policy_client"):
            gw.send({"type": "status", "t_ns": 1, "accepted": 4, "rejected": 2, "late": 3,
                     "last_reject": "right: jump of 0.8 rad exceeds 0.01"})
            assert _wait(lambda: episode.rejected == 2)
            assert episode.late == 3
        assert episode.status["accepted"] == 4
        assert "jump of 0.8 rad" in caplog.text
        assert episode.active  # a rejection is reported, not fatal


def test_a_second_program_is_turned_away_while_one_is_commanding(rig):
    rig.gateway()
    with rig.client.wait_for_episode(2.0) as first:
        assert rig.client.wait_for_episode(timeout_s=0.2) is None
        assert first.active


def test_episodes_yields_run_after_run(rig):
    gw = rig.gateway()
    seen: list[str] = []

    def service() -> None:
        for _ in range(2):
            assert _wait(lambda: gw.conn is not None)
            gw.disconnected.clear()
            gw.end("finished")
            assert gw.disconnected.wait(2.0)

    thread = threading.Thread(target=service, daemon=True)
    thread.start()
    for episode in rig.client.episodes(timeout_s=1.0):
        episode.wait(2.0)
        seen.append(episode.end_reason)
        if len(seen) == 2:
            break
    thread.join(timeout=3.0)
    assert seen == ["finished", "finished"]


def test_an_incompatible_service_is_an_error_not_a_silent_retry(rig):
    rig.gateway(protocol=99)
    with pytest.raises(ProtocolError, match="protocol 99"):
        rig.client.wait_for_episode(2.0)


def test_a_service_refusing_our_protocol_is_reported(rig):
    gw = rig.gateway()
    gw.refuse = {"type": "end", "reason": "protocol", "detail": "service speaks protocol 2"}
    with pytest.raises(ProtocolError, match="service speaks protocol 2"):
        rig.client.wait_for_episode(2.0)


def test_a_malformed_hello_is_a_protocol_error(rig):
    rig.gateway(arms={"right": {"dof": 7, "home": [0.0] * 3}})
    with pytest.raises(ProtocolError, match="malformed hello"):
        rig.client.wait_for_episode(2.0)


def test_decode_rejects_frames_that_are_not_messages():
    with pytest.raises(ProtocolError, match="text"):
        protocol.decode("hello")
    with pytest.raises(ProtocolError, match="undecodable"):
        protocol.decode(b"\xc1")
    with pytest.raises(ProtocolError, match="not a map"):
        protocol.decode(protocol.encode([1, 2]))  # type: ignore[arg-type]
    assert protocol.decode(protocol.encode({"type": "status"})) == {"type": "status"}


def test_rate_paces_without_drift_and_recovers_from_an_overrun():
    rate = Rate(200.0)
    t0 = time.monotonic()
    for _ in range(40):
        rate.sleep()
    elapsed = time.monotonic() - t0
    assert 0.19 < elapsed < 0.26  # 40 ticks at 5 ms
    time.sleep(0.05)  # a long stall must not be repaid with a burst of zero-length ticks
    t1 = time.monotonic()
    rate.sleep()
    rate.sleep()
    assert time.monotonic() - t1 > 0.004
    with pytest.raises(ValueError):
        Rate(0)


def test_package_does_not_import_the_control_service():
    import subprocess
    import sys

    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    code = ("import sys, dfc_policy_client, dfc_policy_client.cli;"
            "bad=[m for m in sys.modules if m.split('.')[0] in "
            "('dual_flexiv_control','flexivrdk','hydra','omegaconf','torch','lerobot')];"
            "print(bad); sys.exit(1 if bad else 0)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": src})
    assert out.returncode == 0, out.stdout + out.stderr
