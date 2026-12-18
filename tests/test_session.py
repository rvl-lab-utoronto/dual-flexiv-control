"""The session daemon: protocol units + the sim end-to-end state machine.

The end-to-end test spawns the REAL daemon (``python -m dual_flexiv_control.session``,
all sim) and drives it exactly like the dashboard does — JSON lines on stdin,
state from ``session.json`` — through VIEWING → COLLECTION → stop/save → VIEWING →
EVAL (serverless ``policy.kind=hold``) → VIEWING → shutdown, checking the arms'
``control_active`` flag, the recorded dataset, and that no shared memory leaks.
"""

from __future__ import annotations

import json
import glob
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from dual_flexiv_control.session import classify_outcome
from dual_flexiv_control.session import parse_command
from dual_flexiv_control.session import read_state
from dual_flexiv_control.session import run_overrides
from dual_flexiv_control.session import state_path


# ---------------------------------------------------------------------------
# Protocol units (fast)
# ---------------------------------------------------------------------------


def test_parse_command_accepts_json_dicts_only():
    assert parse_command('{"cmd": "stop"}') == {"cmd": "stop"}
    assert parse_command('  {"cmd": "start", "phase": "eval", "task": "t"} \n') == {
        "cmd": "start", "phase": "eval", "task": "t"
    }
    assert parse_command("") is None
    assert parse_command("not json") is None
    assert parse_command('["cmd"]') is None
    assert parse_command('{"nocmd": 1}') is None


def test_classify_outcome_matrix():
    assert classify_outcome("collection", 0, stopping=True)[0] == "saved"
    assert classify_outcome("collection", 0, stopping=False)[0] == "finished"
    assert classify_outcome("eval", 0, stopping=True)[0] == "stopped"
    assert classify_outcome("eval", 0, stopping=False)[0] == "finished"
    assert classify_outcome("skill", 0, stopping=True)[0] == "stopped"
    assert classify_outcome("skill", 0, stopping=False)[0] == "finished"
    assert classify_outcome("home_pose", 0, stopping=True)[0] == "stopped"
    assert classify_outcome("home_pose", 0, stopping=False)[0] == "finished"
    assert classify_outcome("collection", 3, stopping=False)[0] == "crashed"
    outcome, detail = classify_outcome("skill", 1, stopping=False)
    assert outcome == "crashed" and "start pose" in detail
    outcome, detail = classify_outcome("collection", 2, stopping=True)
    assert outcome == "stopped-error" and "code 2" in detail


def test_a_failed_rollout_is_reported_as_failed_with_its_error():
    error = "ValueError: push_m 0.050 m is more than the slender fingertips can enter"
    outcome, detail = classify_outcome(
        "eval", 0, stopping=False, failure=error, skill="wooden_jenga_sweep")
    assert outcome == "failed"
    assert detail.startswith("skill run failed — wooden_jenga_sweep: ValueError: push_m")
    assert "saved to the dataset" in detail and "finished" not in detail
    outcome, detail = classify_outcome("eval", 0, stopping=False, failure=error + ".", saved=False)
    assert outcome == "failed" and "policy program reported an error" in detail
    assert "enter. No episode was saved." in detail
    # The operator's stop after the failure does not turn it into a normal stop.
    assert classify_outcome("eval", 0, stopping=True, failure=error)[0] == "failed"
    # Unchanged without a failure, and a crash stays a crash.
    assert classify_outcome("eval", 0, stopping=False, failure=None)[0] == "finished"
    assert classify_outcome("eval", 1, stopping=False, failure=error)[0] == "crashed"


def _reaped_eval(tmp_path, monkeypatch, *, reports: dict, run_started_ts: float = 1.0,
                 pending: bool = False):
    """A daemon whose eval consumer has just exited cleanly, reaped once."""
    from dual_flexiv_control import session as sess
    from dual_flexiv_control.run_reports import write_report

    class Process:
        exitcode = 0

        def is_alive(self):
            return False

        def join(self):
            pass

    for name, payload in reports.items():
        write_report(tmp_path, "test-run", name, payload)
    monkeypatch.setattr(sess, "cleanup_sub", lambda *_a, **_kw: 0)
    daemon = sess.SessionDaemon.__new__(sess.SessionDaemon)
    daemon.config = SimpleNamespace(runtime=SimpleNamespace(runtime_dir=str(tmp_path)))
    daemon.run_id = "test-run"
    daemon.state = SimpleNamespace(
        run_seq=2, last_outcome=None, state=sess.EVAL, task="wooden_jenga_sweep",
        phase=sess.EVAL, run_started_ts=run_started_ts, message=None, pending=None,
        eval_saved_episode=None, eval_next=False, eval_success=None,
    )
    daemon.run = sess._ActiveRun(
        phase=sess.EVAL, task="wooden_jenga_sweep", proc=Process(), stop_event=None,
        command_sides=["right"],
        start_cmd={"cmd": "start", "phase": "eval", "task": "wooden_jenga_sweep",
                   "launch": {"skill": "wooden_jenga_sweep", "arguments": {"push_m": 0.05}}},
    )
    daemon.pending = None
    if pending:
        daemon.pending = sess._PendingStart(
            cmd={"cmd": "start", "phase": "collection", "task": "t"}, after_success_run_seq=2)
        daemon.state.pending = {"phase": "collection", "task": "t", "skill": None,
                                "after_success_run_seq": 2}
    assert daemon._reap_consumer() is True
    return daemon


def test_a_skill_run_that_ended_with_an_error_is_recorded_as_failed(tmp_path, monkeypatch):
    """The 2026-12-10 rig case: the skill raised, the eval exited cleanly and
    ``last_outcome`` said "eval finished — rollout episode saved"."""
    from dual_flexiv_control.run_reports import EVAL_END
    from dual_flexiv_control.run_reports import SAVED_EPISODE

    error = "ValueError: push_m 0.050 m is more than the slender fingertips can enter"
    daemon = _reaped_eval(tmp_path, monkeypatch, pending=True, reports={
        SAVED_EPISODE: {"repo_id": "dfc/wooden_jenga_sweep_eval", "episode_index": 1},
        EVAL_END: {"failure": error, "skill": "wooden_jenga_sweep",
                   "stop_reason": f"policy_error: {error}"},
    })
    outcome = daemon.state.last_outcome
    assert outcome["outcome"] == "failed" and outcome["exitcode"] == 0
    assert outcome["error"] == error and outcome["skill"] == "wooden_jenga_sweep"
    assert error in outcome["detail"] and "wooden_jenga_sweep" in outcome["detail"]
    assert "saved to the dataset, marked as a failed run" in outcome["detail"]
    assert daemon.state.eval_saved_episode["episode_index"] == 1
    # A start queued for after a successful run does not follow a failed one.
    assert daemon.pending is None and "cancelled" in daemon.state.message


def test_unsuccessful_reset_keeps_the_episode_and_skips_continuation(tmp_path, monkeypatch):
    from dual_flexiv_control.run_reports import EVAL_END, SAVED_EPISODE

    daemon = _reaped_eval(tmp_path, monkeypatch, pending=True, reports={
        EVAL_END: {"skill": "jenga_reset", "failure": None, "unsuccessful_reason": "short_of_blocks"},
        SAVED_EPISODE: {"episode_index": 12},
    })
    outcome = daemon.state.last_outcome
    assert outcome["outcome"] == "unsuccessful"
    assert "error" not in outcome and "short_of_blocks" in outcome["detail"]
    assert daemon.state.eval_saved_episode["episode_index"] == 12 and daemon.pending is None


def test_a_rollout_that_did_not_fail_still_finishes(tmp_path, monkeypatch):
    from dual_flexiv_control.run_reports import EVAL_END

    clean = _reaped_eval(tmp_path / "clean", monkeypatch, reports={
        EVAL_END: {"failure": None, "skill": "wooden_jenga_sweep", "stop_reason": None}})
    assert clean.state.last_outcome["outcome"] == "finished"
    assert "error" not in clean.state.last_outcome
    # A report left by an earlier run of this session is not this run's.
    stale = _reaped_eval(tmp_path / "stale", monkeypatch, run_started_ts=time.time() + 60,
                         reports={EVAL_END: {"failure": "old", "skill": "x"}})
    assert stale.state.last_outcome["outcome"] == "finished"


def test_dropout_watchdog_distinguishes_finalizing_from_real_dropout(
    tmp_path, monkeypatch
):
    """An intentional arm handoff may precede a long recording finalization."""
    import threading

    from dual_flexiv_control import session as sess

    config, overrides = _compose_config(tmp_path)
    daemon = sess.SessionDaemon(config, overrides)
    released = threading.Event()
    daemon.run = sess._ActiveRun(
        phase="eval",
        task="t",
        proc=None,
        stop_event=threading.Event(),
        command_sides=["left"],
        control_released_event=released,
        watchdog_armed=True,
        active_sides={"left"},
    )
    monkeypatch.setattr(daemon, "_arm_status", lambda _side: [0.0, 0.0, 0.0])
    stops = []
    monkeypatch.setattr(daemon, "_handle_stop", lambda: stops.append(True))

    released.set()
    daemon._watch_arm_dropout()
    assert stops == []

    released.clear()
    daemon._watch_arm_dropout()
    assert stops == [True]


def test_run_overrides_repin_task_and_phase():
    got = run_overrides(
        ["rig=bench", "runtime.sim=true", "task=old", "runtime.phase=eval"],
        task="handover",
        phase="collection",
    )
    assert got == ["rig=bench", "runtime.sim=true", "task=handover", "runtime.phase=collection"]
    # Value overrides under task.* are session-wide and survive the re-pin.
    got = run_overrides(["task.eval.num_timesteps=10"], task="t", phase="eval")
    assert got == ["task.eval.num_timesteps=10", "task=t", "runtime.phase=eval"]


def test_home_pose_is_a_valid_task_run_phase():
    from dual_flexiv_control.session import SessionDaemon

    assert SessionDaemon._validate_start(
        {"cmd": "start", "phase": "home_pose", "task": "handover"}
    ) is None


def test_run_overrides_extra_repins_matching_session_override():
    got = run_overrides(
        ["rig=bench", "policy.port=1111"],
        task="t", phase="eval", extra=["policy.port=8000"],
    )
    assert got == ["rig=bench", "task=t", "runtime.phase=eval", "policy.port=8000"]


def test_state_file_roundtrip(tmp_path):
    from dual_flexiv_control.session import SessionState
    from dual_flexiv_control.session import StateFile

    sf = StateFile(state_path(tmp_path))
    state = SessionState(pid=123, run_id="r1", rig="bench", sim=True)
    sf.write(state)
    raw = read_state(tmp_path)
    assert raw is not None
    assert (raw["pid"], raw["run_id"], raw["rig"], raw["sim"]) == (123, "r1", "bench", True)
    assert raw["state"] == "viewing"
    assert raw["heartbeat_ts"] > 0
    sf.remove()
    assert read_state(tmp_path) is None
    sf.remove()  # idempotent


def test_force_feedback_command_fans_out_to_every_factr_leader(monkeypatch):
    """The dashboard command uses each side's bodyless FACTR control route."""
    from dual_flexiv_control import session as sess

    requests = []

    class Response:
        status = 200

        def read(self):
            return b"{}"

    class Connection:
        def __init__(self, host, port, timeout):
            self.address = host, port, timeout

        def request(self, method, route):
            requests.append((*self.address, method, route))

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr("http.client.HTTPConnection", Connection)
    daemon = sess.SessionDaemon.__new__(sess.SessionDaemon)
    daemon.config = SimpleNamespace(
        runtime=SimpleNamespace(sim=False),
        factr=SimpleNamespace(servers={
            "left": SimpleNamespace(host="leader-a", port=5000, request_timeout_s=0.5),
            "right": SimpleNamespace(host="leader-b", port=5001, request_timeout_s=0.7),
        }),
    )
    daemon.state = SimpleNamespace(message=None)

    daemon._handle_force_feedback(enable=True)
    daemon._handle_force_feedback(enable=False)

    assert requests == [
        ("leader-a", 5000, 0.5, "POST", "/enable_force_feedback_left"),
        ("leader-b", 5001, 0.7, "POST", "/enable_force_feedback_right"),
        ("leader-a", 5000, 0.5, "POST", "/disable_force_feedback_left"),
        ("leader-b", 5001, 0.7, "POST", "/disable_force_feedback_right"),
    ]
    assert daemon.state.message == "force feedback disabled — leader(s) left, right"

    requests.clear()
    daemon._handle_force_feedback(enable=True, side="right")
    assert requests == [
        ("leader-b", 5001, 0.7, "POST", "/enable_force_feedback_right")
    ]

    requests.clear()
    daemon.run = None
    daemon._handle_leader_torque(enable=True, side="left")
    assert requests == [
        ("leader-a", 5000, 0.5, "POST", "/enable_grav_comp_left")
    ]

    requests.clear()
    daemon._handle_leader_torque(enable=True, side="middle")
    assert requests == []
    assert "unknown leader side" in daemon.state.message


def test_task_leader_enable_prepares_null_space_and_feedback_before_master(
    monkeypatch,
):
    """All leaders receive the task target before any master torque turns on."""
    from dual_flexiv_control import session as sess

    requests = []

    class Response:
        status = 200

        def read(self):
            return b"{}"

    class Connection:
        def __init__(self, host, port, timeout):
            self.address = host, port, timeout

        def request(self, method, route, body=None, headers=None):
            requests.append((*self.address, method, route, body, headers))

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr("http.client.HTTPConnection", Connection)
    targets = {
        "left": [0.1] * 7,
        "right": [-0.2] * 7,
    }
    monkeypatch.setattr(
        sess,
        "compose_config",
        lambda _overrides: SimpleNamespace(
            task=SimpleNamespace(
                collection=SimpleNamespace(start_qpos=targets)
            )
        ),
    )
    servers = {
        "left": SimpleNamespace(
            host="leader-a", port=5000, request_timeout_s=0.5, dof=8
        ),
        "right": SimpleNamespace(
            host="leader-b", port=5001, request_timeout_s=0.7, dof=8
        ),
    }
    daemon = sess.SessionDaemon.__new__(sess.SessionDaemon)
    daemon.config = SimpleNamespace(
        runtime=SimpleNamespace(sim=False),
        factr=SimpleNamespace(servers=servers),
    )
    daemon.overrides = ["rig=bimanual"]
    daemon.state = SimpleNamespace(message=None)
    daemon.run = None
    daemon.pending = None

    daemon._handle_leaders(enable=True, task="replug")

    routes = [request[4] for request in requests]
    assert routes == [
        "/null_space_left",
        "/enable_force_feedback_left",
        "/null_space_right",
        "/enable_force_feedback_right",
        "/enable_grav_comp_left",
        "/enable_grav_comp_right",
    ]
    null_payloads = {
        request[4]: json.loads(request[5])
        for request in requests
        if request[4].startswith("/null_space_")
    }
    assert null_payloads == {
        "/null_space_left": {
            "enabled": True,
            "target_dfc_rad": targets["left"],
        },
        "/null_space_right": {
            "enabled": True,
            "target_dfc_rad": targets["right"],
        },
    }
    assert (
        "gravity/static friction and master torque ramping"
        in daemon.state.message
    )

    requests.clear()
    daemon._handle_leaders(enable=False)
    assert [request[4] for request in requests] == [
        "/disable_grav_comp_left",
        "/disable_grav_comp_right",
        "/disable_force_feedback_left",
        "/null_space_left",
        "/disable_force_feedback_right",
        "/null_space_right",
    ]
    disabled_null_payloads = [
        json.loads(request[5])
        for request in requests
        if request[4].startswith("/null_space_")
    ]
    assert disabled_null_payloads == [{"enabled": False}, {"enabled": False}]
    assert "force feedback and null space disabled" in daemon.state.message


def test_task_leader_enable_refuses_missing_task_null_space_target(monkeypatch):
    from dual_flexiv_control import session as sess

    monkeypatch.setattr(
        sess,
        "compose_config",
        lambda _overrides: SimpleNamespace(
            task=SimpleNamespace(
                collection=SimpleNamespace(start_qpos={"left": [0.1] * 7})
            )
        ),
    )
    daemon = sess.SessionDaemon.__new__(sess.SessionDaemon)
    daemon.config = SimpleNamespace(
        runtime=SimpleNamespace(sim=False),
        factr=SimpleNamespace(
            servers={
                side: SimpleNamespace(
                    host="localhost",
                    port=5000 + index,
                    request_timeout_s=0.5,
                    dof=8,
                )
                for index, side in enumerate(("left", "right"))
            }
        ),
    )
    daemon.overrides = ["rig=bimanual"]
    daemon.state = SimpleNamespace(message=None)
    daemon.run = None
    daemon.pending = None
    posted = []
    monkeypatch.setattr(
        daemon,
        "_post_factr_control",
        lambda *_args, **_kwargs: posted.append((_args, _kwargs)),
    )

    daemon._handle_leaders(enable=True, task="replug")

    assert posted == []
    assert "collection.start_qpos" in daemon.state.message
    assert "right" in daemon.state.message


def test_explicit_gripper_command_is_queued_only_while_idle():
    import queue

    from dual_flexiv_control import session as sess
    from dual_flexiv_control.interfaces.flexiv.interface import GripperCommand

    daemon = sess.SessionDaemon.__new__(sess.SessionDaemon)
    arm = SimpleNamespace(
        name="Lauer",
        gripper=SimpleNamespace(enabled=True, name="Flexiv-GN01"),
    )
    daemon.config = SimpleNamespace(arms={"left": arm})
    daemon.state = SimpleNamespace(message=None)
    daemon.run = None
    daemon.pending = None
    daemon.session_qs = {"left": queue.Queue()}
    daemon._arms_still_in_control = lambda: []
    daemon._down_sides = lambda: set()

    daemon._handle_gripper({"cmd": "gripper", "side": "left", "action": "home"})
    assert daemon.session_qs["left"].get_nowait() == GripperCommand(action="home")
    assert daemon.state.message == "home gripper requested for Lauer (left)"

    daemon.run = object()
    daemon._handle_gripper({"cmd": "gripper", "side": "left", "action": "open"})
    assert "during a run" in daemon.state.message
    assert daemon.session_qs["left"].empty()


def test_interface_executes_manual_gripper_actions_without_automatic_home():
    from dual_flexiv_control.configs import GripperCfg
    from dual_flexiv_control.interfaces.flexiv.interface import FlexivInterface
    from dual_flexiv_control.interfaces.flexiv.interface import GripperCommand
    from dual_flexiv_control.interfaces.flexiv.source import FakeFlexivSource

    source = FakeFlexivSource("sim")
    node = FlexivInterface.__new__(FlexivInterface)
    node.name = "flexiv:left"
    node._source = source
    node.arm = SimpleNamespace(gripper=GripperCfg(enabled=True, name="G"))

    node._run_gripper_command(GripperCommand("close"))
    assert source.last_gripper == 1.0
    assert source.gripper_home_count == 0

    node._run_gripper_command(GripperCommand("home"))
    assert source.gripper_home_count == 1
    assert source.last_gripper is None


# ---------------------------------------------------------------------------
# End-to-end (sim): the daemon's whole state machine
# ---------------------------------------------------------------------------


def _spawn_daemon(tmp_path) -> tuple[subprocess.Popen, Path, Path]:
    """The real daemon in sim on a bimanual rig, left arm control-enabled."""
    runtime_dir = tmp_path / "runtime"
    datasets = tmp_path / "datasets"
    overrides = [
        "rig=bimanual",
        "runtime.sim=true",
        f"runtime.runtime_dir={runtime_dir}",
        f"recording.root={datasets}",
        f"skill.root={tmp_path / 'skills'}",
        "skill.start_timeout_s=15",
        "runtime.save_grace_s=60",
        "arms.left.control_enabled=true",
        "arms.left.rate_hz=200",
        "arms.right.rate_hz=200",
        "arms.left.control_attach_timeout_s=5",
        "arms.right.control_attach_timeout_s=5",
        # Light sim cameras so spawn + video encode stay fast.
        "cameras.wrist_left.width=64", "cameras.wrist_left.height=48",
        "cameras.wrist_right.width=64", "cameras.wrist_right.height=48",
        "cameras.static.width=64", "cameras.static.height=48",
        # Serverless eval: repeat the measured joint positions, tiny horizon.
        "policy.kind=hold",
        "task.eval.num_timesteps=10",
    ]
    log_path = tmp_path / "daemon.log"
    logf = open(log_path, "w")
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "dual_flexiv_control.session", *overrides],
            stdin=subprocess.PIPE,
            stdout=logf,
            stderr=subprocess.STDOUT,
            text=True,
        )
    finally:
        logf.close()
    return proc, runtime_dir, log_path


def _send(proc: subprocess.Popen, cmd: dict) -> None:
    proc.stdin.write(json.dumps(cmd) + "\n")
    proc.stdin.flush()


def _wait_state(runtime_dir, want: str, timeout_s: float, log_path=None) -> dict:
    deadline = time.monotonic() + timeout_s
    raw = None
    while time.monotonic() < deadline:
        raw = read_state(runtime_dir)
        if raw is not None and raw.get("state") == want:
            return raw
        time.sleep(0.1)
    tail = ""
    if log_path is not None and os.path.isfile(log_path):
        tail = "".join(open(log_path, errors="replace").readlines()[-25:])
    raise AssertionError(
        f"daemon never reached state {want!r} (last: {raw!r})\n--- daemon log ---\n{tail}"
    )


def _left_control_active(runtime_dir) -> bool | None:
    from dual_flexiv_control.dashboard.arms import ArmInfo
    from dual_flexiv_control.dashboard.arms import read_arm_status

    info = ArmInfo(side="left", name="Lauer", serial="", dof=7)
    status = read_arm_status(info, runtime_dir=str(runtime_dir))
    return status.control_active if status.source == "live" else None


@pytest.mark.slow
def test_session_daemon_full_lifecycle_sim(tmp_path):
    """VIEWING → collection (arms controlling) → stop/save → VIEWING →
    eval (hold policy, self-finishing) → VIEWING → bad task refused → EOF shutdown."""
    proc, runtime_dir, log_path = _spawn_daemon(tmp_path)
    try:
        # -- boots into VIEWING with the arms live (read-only) -----------------
        raw = _wait_state(runtime_dir, "viewing", 60.0, log_path)
        run_id = raw["run_id"]  # scope the shm-leak check to THIS daemon's segments
        # (other sessions on this host may create/destroy their own dfc_* concurrently)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and _left_control_active(runtime_dir) is None:
            time.sleep(0.2)
        assert _left_control_active(runtime_dir) is False, (
            "left arm must be live and IDLE in viewing"
        )
        # This test expects the complete recording schema. Wait for every view.
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and (read_state(runtime_dir) or {}).get("cameras_down"):
            time.sleep(0.2)
        assert not (read_state(runtime_dir) or {}).get("cameras_down"), (
            "sim cameras never started producing"
        )

        # -- collection: arms enter control, frames record, stop saves ---------
        _send(proc, {"cmd": "start", "phase": "collection", "task": "default"})
        _wait_state(runtime_dir, "collection", 30.0, log_path)
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and _left_control_active(runtime_dir) is not True:
            time.sleep(0.2)
        assert _left_control_active(runtime_dir) is True, (
            "left arm never entered its control session during collection"
        )
        time.sleep(2.0)  # record some frames
        _send(proc, {"cmd": "stop"})
        raw = _wait_state(runtime_dir, "viewing", 90.0, log_path)
        assert raw["last_outcome"]["outcome"] == "saved", raw["last_outcome"]
        assert raw["last_outcome"]["phase"] == "collection"
        # The dataset landed under the session's recording root (task default →
        # repo_id dfc/bimanual) and the arm is back IDLE with telemetry flowing.
        assert (tmp_path / "datasets" / "dfc" / "bimanual").is_dir()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and _left_control_active(runtime_dir) is not False:
            time.sleep(0.2)
        assert _left_control_active(runtime_dir) is False

        # -- eval: hold policy, finishes on its own ------------------------------
        _send(proc, {"cmd": "start", "phase": "eval", "task": "default"})
        _wait_state(runtime_dir, "eval", 30.0, log_path)
        raw = _wait_state(runtime_dir, "viewing", 60.0, log_path)
        assert raw["last_outcome"]["outcome"] == "finished", raw["last_outcome"]
        assert raw["last_outcome"]["phase"] == "eval"

        # -- skill: teach-and-repeat replay, finishes on its own ------------------
        # Teach a short trajectory (as the dashboard's 🎓 Teach would save it);
        # the sim arm tracks commanded q, so convergence + replay run through.
        import numpy as np

        from dual_flexiv_control import skills as skills_mod

        traj = np.linspace(0.0, 0.2, 20)[:, None] * np.ones(7)
        skills_mod.save_skill(
            skills_mod.Skill(name="taught", fps=15.0, q={"left": traj}),
            tmp_path / "skills",
        )
        _send(proc, {
            "cmd": "start", "phase": "skill", "task": "default", "skill": "taught"
        })
        _wait_state(runtime_dir, "skill", 30.0, log_path)
        assert read_state(runtime_dir)["task"] == "default"
        raw = _wait_state(runtime_dir, "viewing", 60.0, log_path)
        assert raw["last_outcome"]["outcome"] == "finished", raw["last_outcome"]
        assert raw["last_outcome"]["phase"] == "skill"
        assert (
            tmp_path / "datasets" / "dfc" / "bimanual_skill_taught"
        ).is_dir()

        # -- reset + collect: collection is success-gated daemon-side ---------
        _send(proc, {
            "cmd": "start",
            "phase": "skill",
            "task": "default",
            "skill": "taught",
            "on_success": {
                "cmd": "start",
                "phase": "collection",
                "task": "default",
            },
        })
        raw = _wait_state(runtime_dir, "skill", 30.0, log_path)
        assert raw["pending"] == {
            "phase": "collection",
            "task": "default",
            "skill": None,
            "after_success_run_seq": raw["run_seq"],
        }
        _wait_state(runtime_dir, "collection", 60.0, log_path)
        time.sleep(0.5)
        _send(proc, {"cmd": "stop"})
        raw = _wait_state(runtime_dir, "viewing", 90.0, log_path)
        assert raw["last_outcome"]["outcome"] == "saved", raw["last_outcome"]
        assert raw["last_outcome"]["phase"] == "collection"

        # -- an unknown skill is refused with a message; the session survives ----
        _send(proc, {
            "cmd": "start", "phase": "skill", "task": "default",
            "skill": "no_such_skill",
        })
        deadline = time.monotonic() + 15.0
        msg = None
        while time.monotonic() < deadline:
            raw = read_state(runtime_dir)
            msg = (raw or {}).get("message")
            if msg:
                break
            time.sleep(0.2)
        assert msg and "start failed" in msg and "no_such_skill" in msg
        assert read_state(runtime_dir)["state"] == "viewing"

        # -- a bad task is refused with a message; the session survives ---------
        _send(proc, {"cmd": "start", "phase": "collection", "task": "no_such_task"})
        deadline = time.monotonic() + 15.0
        msg = None
        while time.monotonic() < deadline:
            raw = read_state(runtime_dir)
            msg = (raw or {}).get("message")
            if msg:
                break
            time.sleep(0.2)
        assert msg and "start failed" in msg
        assert read_state(runtime_dir)["state"] == "viewing"

        # -- stdin EOF == shutdown: clean exit, state file + shm swept ----------
        proc.stdin.close()
        proc.wait(timeout=60.0)
        assert proc.returncode == 0, f"daemon exited {proc.returncode}"
        assert read_state(runtime_dir) is None, "session.json must be removed on shutdown"
        from dual_flexiv_control.streams.registry import sanitize

        leaked = glob.glob(f"/dev/shm/dfc_{sanitize(run_id)}_*")
        assert not leaked, f"leaked shm segments: {leaked}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10.0)


def _compose_config(tmp_path, extra=(), sim=True):
    """A validated sim config for in-process daemon tests (no @hydra.main)."""
    from hydra import compose
    from hydra import initialize_config_module
    from omegaconf import OmegaConf

    from dual_flexiv_control.configs import register_configs

    register_configs()
    overrides = [
        "rig=bimanual",
        f"runtime.sim={'true' if sim else 'false'}",
        f"runtime.runtime_dir={tmp_path}/runtime",
        "arms.left.rate_hz=200", "arms.right.rate_hz=200",
        "cameras.wrist_left.width=64", "cameras.wrist_left.height=48",
        "cameras.wrist_right.width=64", "cameras.wrist_right.height=48",
        "cameras.static.width=64", "cameras.static.height=48",
        *extra,
    ]
    with initialize_config_module(config_module="dual_flexiv_control.conf", version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    config = OmegaConf.to_object(cfg)
    config.runtime.runtime_dir = str(tmp_path / "runtime")
    return config, overrides


def _free_closed_port() -> int:
    """A localhost port with nothing listening (connect gets refused)."""
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# ---------------------------------------------------------------------------
# Arm supervision (WS1) + recovery commands (WS4), in-process
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_arm_death_is_not_fatal_and_respawns(tmp_path, monkeypatch):
    """A dead arm must not kill the session: its streams are swept, its session
    queue drained (a stale EnterControl must never fire on respawn), starts that
    need it are refused, and it respawns to IDLE telemetry. Mid-run, its death
    stops the run instead. reconnect_arm / respawn_camera replace nodes on
    demand and are refused while a run needs them."""
    from dual_flexiv_control import session as sess
    from dual_flexiv_control.interfaces.flexiv.interface import EnterControl

    config, overrides = _compose_config(
        tmp_path, extra=["arms.left.control_enabled=true", "arms.left.rate_hz=100"]
    )
    monkeypatch.setattr(sess, "_ARM_RESPAWN_S", 0.5)
    monkeypatch.setattr(sess, "_ARM_FRESH_S", 5.0)
    monkeypatch.setattr(sess, "_CAMERA_BOOT_GRACE_S", 10.0)
    daemon = sess.SessionDaemon(config, overrides)
    try:
        daemon.start_hardware()

        def _tend_until(cond, timeout_s, msg):
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                daemon._tend_arms()
                daemon._tend_cameras()
                if cond():
                    return
                time.sleep(0.2)
            raise AssertionError(
                f"{msg} (arms_down={daemon.state.arms_down}, "
                f"cameras_down={daemon.state.cameras_down})"
            )

        _tend_until(
            lambda: daemon.state.arms_down == [] and daemon.state.cameras_down == [],
            60.0, "hardware never came up",
        )

        # -- idle death: swept, drained, refused, respawned ---------------------
        victim = next(u for u in daemon.arms if u.side == "left")
        old_pid = victim.proc.pid
        daemon.session_qs["left"].put(EnterControl())  # stale message to drain
        time.sleep(0.3)  # let the queue's feeder thread deliver it
        victim.proc.kill()
        victim.proc.join(timeout=10.0)
        daemon._tend_arms()
        assert victim.node.name in daemon.state.arms_down
        assert daemon._registry.get("left/status") is None, "dead arm's streams not swept"
        try:
            stale = daemon.session_qs["left"].get_nowait()
        except Exception:  # noqa: BLE001 - queue.Empty (mp re-exports it)
            stale = None
        assert stale is None, "stale EnterControl survived the drain"

        daemon._handle_start({"cmd": "start", "phase": "collection", "task": "default"})
        assert daemon.run is None
        assert "arm(s)" in (daemon.state.message or "")

        _tend_until(lambda: daemon.state.arms_down == [], 60.0,
                    "dead arm never respawned/recovered")
        assert victim.proc.pid != old_pid, "arm proc was not replaced"
        assert daemon._arms_alive()

        # -- mid-run death stops the run; no respawn while the run is active ----
        stop_event = daemon.ctx.Event()
        consumer = daemon.ctx.Process(target=time.sleep, args=(60,), name="collection")
        consumer.start()
        daemon.run = sess._ActiveRun(
            phase="collection", task="t", proc=consumer,
            stop_event=stop_event, command_sides=["left"],
        )
        daemon.state.state = sess.COLLECTION

        # Recovery commands are refused while the run needs the hardware.
        daemon._handle_reconnect_arm({"cmd": "reconnect_arm", "side": "left"})
        assert "during a run" in (daemon.state.message or "")
        daemon._handle_respawn_camera(
            {"cmd": "respawn_camera", "name": daemon.cameras[0].node.name}
        )
        assert "during a" in (daemon.state.message or "")

        dead_pid = victim.proc.pid
        victim.proc.kill()
        victim.proc.join(timeout=10.0)
        daemon._tend_arms()
        assert daemon.run.stopping, "arm death mid-run must stop the run"
        assert "died mid-run" in (daemon.state.message or "")
        daemon._tend_arms()
        assert not victim.proc.is_alive() and victim.proc.pid == dead_pid, (
            "arm must not respawn while a run is active"
        )
        consumer.terminate()
        consumer.join(timeout=10.0)
        assert daemon._reap_consumer()
        assert daemon.run is None
        _tend_until(lambda: daemon.state.arms_down == [], 60.0,
                    "arm never respawned after the run was reaped")

        # -- reconnect_arm replaces a LIVE node immediately ----------------------
        live_pid = victim.proc.pid
        daemon._handle_reconnect_arm({"cmd": "reconnect_arm", "side": "left"})
        assert victim.proc.pid != live_pid, "reconnect_arm did not replace the node"
        assert "reconnecting" in (daemon.state.message or "")
        daemon._handle_reconnect_arm({"cmd": "reconnect_arm", "side": "nope"})
        assert "unknown arm" in (daemon.state.message or "")

        # -- respawn_camera replaces a camera immediately (no pacing) ------------
        cam = daemon.cameras[0]
        cam_pid = cam.proc.pid
        daemon._handle_respawn_camera({"cmd": "respawn_camera", "name": cam.node.name})
        assert cam.proc.pid != cam_pid, "respawn_camera did not replace the node"
        daemon._handle_respawn_camera({"cmd": "respawn_camera", "name": "zed:nope"})
        assert "unknown camera" in (daemon.state.message or "")

        _tend_until(
            lambda: daemon.state.arms_down == [] and daemon.state.cameras_down == [],
            60.0, "hardware never recovered after recovery commands",
        )
    finally:
        daemon._teardown()


# ---------------------------------------------------------------------------
# Preflight (WS2)
# ---------------------------------------------------------------------------


def test_preflight_run_gates(tmp_path):
    """preflight_run: hold-eval/skill/collection pass here (collection's leader
    liveness is judged on the factr/<side> streams by the daemon's start gate,
    not an HTTP probe); a remote eval policy with nothing listening is refused."""
    from dual_flexiv_control.session import preflight_run

    port = _free_closed_port()
    cfg_hold, _ = _compose_config(tmp_path, extra=["policy.kind=hold", "runtime.phase=eval"])
    assert preflight_run(cfg_hold, "eval") is None
    assert preflight_run(cfg_hold, "skill") is None

    cfg_remote, _ = _compose_config(
        tmp_path,
        extra=["runtime.phase=eval", "policy.kind=remote",
               "policy.host=127.0.0.1", f"policy.port={port}"],
    )
    msg = preflight_run(cfg_remote, "eval")
    assert msg is not None and "not reachable" in msg and str(port) in msg

    cfg_col, _ = _compose_config(tmp_path, extra=["runtime.phase=collection"])
    assert preflight_run(cfg_col, "collection") is None  # stream gate lives elsewhere
    assert preflight_run(cfg_col, "home_pose") is None


def test_advertised_policy_control_kind_reads_canonical_metadata(
    tmp_path, monkeypatch
):
    from dual_flexiv_control import policy
    from dual_flexiv_control.session import advertised_policy_profile
    from dual_flexiv_control.session import advertised_policy_control_kind
    from dual_flexiv_control.policy_artifact import canonical_dfc_policy_contract

    config, _ = _compose_config(tmp_path, extra=["runtime.phase=eval"])
    metadata = {
        "policy_contract": canonical_dfc_policy_contract(output_space="delta_qpos").to_dict(),
        "policy_artifact": {
            "training_config": {"job_name": "delta qpos replug/70"},
        },
    }
    monkeypatch.setattr(policy, "probe_policy_metadata", lambda *_a, **_kw: metadata)

    assert advertised_policy_control_kind(config) == "delta_qpos"
    assert advertised_policy_profile(config) == (
        "delta_qpos", "delta qpos replug/70"
    )


def test_advertised_policy_profile_rejects_standard_server_for_rtc(
    tmp_path, monkeypatch
):
    from dual_flexiv_control import policy
    from dual_flexiv_control.policy_artifact import canonical_dfc_policy_contract
    from dual_flexiv_control.session import advertised_policy_profile

    config, _ = _compose_config(
        tmp_path,
        extra=["runtime.phase=eval", "policy=openpi_rtc"],
    )
    metadata = {
        "policy_contract": canonical_dfc_policy_contract(
            output_space="qpos"
        ).to_dict()
    }
    monkeypatch.setattr(policy, "probe_policy_metadata", lambda *_a, **_kw: metadata)

    with pytest.raises(ValueError, match="relaunch.*OpenPI RTC"):
        advertised_policy_profile(config)


def test_policy_eval_repo_id_uses_task_namespace_and_safe_policy_name():
    from dual_flexiv_control.session import policy_eval_repo_id

    assert policy_eval_repo_id(
        task_name="replug",
        collection_repo_id="dfc/replug-demos",
        policy_name="delta qpos replug/70",
    ) == "dfc/replug_eval_delta-qpos-replug-70"
    assert policy_eval_repo_id(
        task_name="pick task",
        collection_repo_id="pick",
        policy_name="OpenPI π0.5",
    ) == "pick-task_eval_OpenPI-0.5"


def test_factr_stale_sides_judges_the_leader_streams(tmp_path):
    """The collection start gate reads the factr/<side> streams: absent -> stale,
    stale sample -> stale, fresh sample -> ok. No factr node (rig without
    leaders) -> nothing to gate."""
    import time as _time

    import numpy as np

    from dual_flexiv_control import session as sess
    from dual_flexiv_control.interfaces.factr import factr_stream_name
    from dual_flexiv_control.streams.spec import StreamSpec
    from dual_flexiv_control.streams.stream import StreamWriter

    config, overrides = _compose_config(tmp_path)
    daemon = sess.SessionDaemon(config, overrides)
    assert daemon._factr_stale_sides() == []  # no factr unit -> gate open

    # Fabricate the unit (no live process needed: the gate only reads streams).
    daemon.factr = sess._FactrUnit(
        node=None, proc=None, stop_event=None, spawned_at=0.0
    )
    sides = list(config.factr.servers)
    assert set(daemon._factr_stale_sides()) == set(sides)  # no streams yet

    writers = []
    try:
        for i, side in enumerate(sides):
            w = StreamWriter.create(
                StreamSpec(name=factr_stream_name(side), dim=8, capacity=64,
                           dtype="float64", rate_hz=100.0),
                daemon.run_id, daemon._registry,
            )
            writers.append(w)
            # left gets a FRESH sample; every other side a stale one.
            age_ns = 0 if i == 0 else int(60e9)
            w.write(np.zeros(8), _time.monotonic_ns() - age_ns)
        stale = daemon._factr_stale_sides()
        assert sides[0] not in stale
        assert set(stale) == set(sides[1:])
    finally:
        for w in writers:
            w.close()
            w.unlink()


def test_preflight_refusal_blocks_start_before_entercontrol(tmp_path, monkeypatch):
    """A preflight refusal must leave the session untouched: no consumer, no
    EnterControl on any arm's session queue, the reason in state.message."""
    from dual_flexiv_control import session as sess

    config, overrides = _compose_config(
        tmp_path,
        extra=["arms.left.control_enabled=true",
               f"recording.root={tmp_path}/datasets"],
    )
    daemon = sess.SessionDaemon(config, overrides)
    composed = []

    def refuse(run_config, _phase):
        composed.append(run_config)
        return "start refused — test gate"

    monkeypatch.setattr(sess, "preflight_run", refuse)
    daemon._handle_start({
        "cmd": "start",
        "phase": "collection",
        "task": "default",
        "control_enabled": {"left": True, "right": False},
    })
    assert daemon.run is None
    assert daemon.state.message == "start refused — test gate"
    assert composed[0].arms["left"].control_enabled is True
    assert composed[0].arms["right"].control_enabled is False
    assert daemon.session_qs["left"].empty(), "EnterControl must not fire on a refused start"


def test_follower_control_blocker_is_fail_safe():
    """READY/disabled followers may enter control; safety/error states may not."""
    import numpy as np

    from dual_flexiv_control.session import follower_control_blocker

    assert follower_control_blocker(np.array([1.0, 0.0])) is None   # READY
    assert follower_control_blocker(np.array([4.0, 0.0])) is None   # NOT_ENABLED
    assert follower_control_blocker(np.array([1.0, 1.0])) == "E-stop pressed"
    assert "critical fault" in follower_control_blocker(np.array([7.0, 0.0]))
    assert follower_control_blocker(None) == "status unavailable"


def _finish_start(daemon, timeout_s: float = 10.0) -> None:
    """Drive an eval start to its end, as the daemon's loop would.

    The policy-server handshake runs on a worker thread; the start resumes on
    the loop (``_tend_pending``) once it has answered.
    """
    deadline = time.monotonic() + timeout_s
    while daemon.pending is not None and time.monotonic() < deadline:
        daemon._tend_pending()
        time.sleep(0.002)
    assert daemon.pending is None, "the queued start never fired"


def _left_only_daemon(tmp_path, monkeypatch, *extra):
    """An idle one-arm sim daemon whose consumer build is captured, not spawned."""
    import numpy as np

    from dual_flexiv_control import session as sess

    overrides = [
        "rig=left_only", "runtime.sim=true", f"runtime.runtime_dir={tmp_path}/runtime",
        "arms.left.control_enabled=true", *extra,
    ]
    daemon = sess.SessionDaemon(sess.compose_config(overrides), overrides)
    built: list = []

    class _Consumer:
        name = "eval"
        drive_sides = None

    def _build(run_config, _run_id, *, task_name=None, unavailable_cameras=()):
        built.append(run_config)
        return _Consumer()

    monkeypatch.setattr(sess, "build_consumer", _build)
    # Refuse at the last gate: these tests are about getting there, not spawning.
    monkeypatch.setattr(sess, "preflight_run", lambda _cfg, _phase: "test stop")
    monkeypatch.setattr(daemon, "_arm_status", lambda _side: np.array([1.0, 0.0, 0.0, 0.0, 0.0]))
    return daemon, built


def test_eval_start_does_not_block_the_daemon_on_a_slow_policy_server(tmp_path, monkeypatch):
    """The handshake used to run inline: an unreachable server froze the loop
    (heartbeat, replies, Stop) for its whole timeout."""
    import threading

    from dual_flexiv_control import session as sess

    daemon, built = _left_only_daemon(tmp_path, monkeypatch, "policy.host=slowhost",
                                      "policy.port=8123")
    answer = threading.Event()
    probed = []

    def slow_profile(run_config):
        probed.append(threading.current_thread().name)
        assert answer.wait(10.0)
        return None, "openpi"

    monkeypatch.setattr(sess, "advertised_policy_profile", slow_profile)

    t0 = time.monotonic()
    daemon._handle_start({"cmd": "start", "phase": "eval", "task": "default"})
    assert time.monotonic() - t0 < 2.0, "the start handler waited on the policy server"
    assert daemon.state.message == "checking the policy server at slowhost:8123…"
    assert daemon.state.pending == {"phase": "eval", "task": "default", "skill": None}
    assert daemon.pending.probe is not None and not built
    # The loop keeps ticking while the server is silent: nothing fires, nothing expires.
    for _ in range(20):
        assert daemon._tend_pending() is False
    assert daemon.pending is not None and daemon.pending.deadline is None
    assert probed == ["dfc-policy-probe"]  # on the worker, not this thread

    answer.set()
    _finish_start(daemon)
    assert len(built) == 1 and built[0].policy.name == "openpi"
    assert daemon.state.pending is None
    assert daemon.state.message == "test stop"  # reached (and was refused by) the last gate
    assert len(probed) == 1  # the answer was reused, not fetched again


def test_code_as_policy_with_a_skill_runs_on_the_skill_server(tmp_path, monkeypatch):
    """A ``stream`` start that names a skill goes to the skill server (profile
    ``skills``): the daemon checks the skill there and the run carries it."""
    from dual_flexiv_control.policy import skill_server

    daemon, built = _left_only_daemon(tmp_path, monkeypatch)
    asked = []

    def check(host, port, skill, arguments, timeout_s=3.0):
        asked.append((host, int(port), skill, dict(arguments)))
        return ({"serving_backend": "dfc-skill-server"},
                {"skill": skill, "arguments": {"amplitude": 0.02}, "commit": "c" * 40,
                 "needs": {"task": None, "streams": {}}})

    monkeypatch.setattr(skill_server, "check_skill", check)
    daemon._handle_start({"cmd": "start", "phase": "eval", "task": "default", "policy": "stream",
                          "launch": {"skill": "wave", "arguments": {"amplitude": 0.02}}})
    _finish_start(daemon)
    assert asked == [("127.0.0.1", 28100, "wave", {"amplitude": 0.02})]
    assert len(built) == 1 and built[0].policy.kind == "skills"
    assert built[0].policy.skill.name == "wave" and built[0].policy.name == "wave"
    assert not built[0].policy.skill.continuous and built[0].task.eval.move_to_home


@pytest.mark.parametrize("policy", ["auto", "stream"])
def test_checked_continuous_profile_skips_home_before_eval_node_build(tmp_path, monkeypatch, policy):
    from dual_flexiv_control.policy import profiles
    from dual_flexiv_control.policy import skill_server

    daemon, built = _left_only_daemon(tmp_path, monkeypatch)
    metadata = {"serving_backend": "dfc-skill-server", "agent": {"mode": "continuous"}}
    monkeypatch.setattr(profiles, "probe_server", lambda *_: (metadata, "websocket"))
    resolved = {"skill": "table", "profile": "table", "commit": "c" * 40,
                "agent_mode": "continuous", "needs": {"sides": ["left"]}}
    monkeypatch.setattr(skill_server, "check_skill", lambda *a, **k: (metadata, resolved))
    command = {"cmd": "start", "phase": "eval", "task": "default", "policy": policy,
               "launch": {"skill": "table", "continuous": True}}
    daemon._handle_start(command)
    _finish_start(daemon)
    assert len(built) == 1 and built[0].policy.skill.continuous
    assert not built[0].task.eval.move_to_home
    assert built[0].policy.skill.name == "table" and built[0].policy.name == "table"

    resolved.pop("agent_mode")  # An older endpoint would launch a finite skill.
    daemon._handle_start(command)
    _finish_start(daemon)
    assert len(built) == 1 and "continuous" in daemon.state.message


def test_eval_start_reports_a_failed_policy_handshake(tmp_path, monkeypatch):
    from dual_flexiv_control import session as sess

    daemon, built = _left_only_daemon(tmp_path, monkeypatch)

    def refused(_run_config):
        raise ConnectionRefusedError("policy server localhost:8000 refused the connection")

    monkeypatch.setattr(sess, "advertised_policy_profile", refused)
    daemon._handle_start({"cmd": "start", "phase": "eval", "task": "default"})
    _finish_start(daemon)
    assert daemon.state.message == (
        "start failed: policy server localhost:8000 refused the connection")
    assert not built and daemon.run is None and daemon.state.pending is None


def test_stop_cancels_an_eval_start_that_is_still_probing(tmp_path, monkeypatch):
    import threading

    from dual_flexiv_control import session as sess

    daemon, built = _left_only_daemon(tmp_path, monkeypatch)
    answer = threading.Event()
    monkeypatch.setattr(
        sess, "advertised_policy_profile",
        lambda _cfg: (answer.wait(10.0), (None, "openpi"))[1],
    )
    daemon._handle_start({"cmd": "start", "phase": "eval", "task": "default"})
    probe = daemon.pending.probe
    daemon._handle_stop()
    assert daemon.state.message == "queued start cancelled"
    assert daemon.pending is None and daemon.state.pending is None
    answer.set()  # the server answers after all...
    assert probe.done.wait(5.0)
    assert daemon._tend_pending() is False  # ...and nothing starts
    assert not built and daemon.run is None


def test_a_second_eval_start_replaces_the_one_still_probing(tmp_path, monkeypatch):
    import threading

    from dual_flexiv_control import session as sess

    daemon, built = _left_only_daemon(tmp_path, monkeypatch)
    answers = {"first": threading.Event(), "second": threading.Event()}

    def profile(run_config):
        assert answers[run_config.policy.host].wait(10.0)
        return None, f"policy_on_{run_config.policy.host}"

    monkeypatch.setattr(sess, "advertised_policy_profile", profile)
    daemon._handle_start({"cmd": "start", "phase": "eval", "task": "default", "host": "first"})
    daemon._handle_start({"cmd": "start", "phase": "eval", "task": "default", "host": "second"})
    assert daemon.state.message == "checking the policy server at second:8000…"
    answers["first"].set()  # the abandoned handshake finishing changes nothing
    time.sleep(0.05)
    assert daemon._tend_pending() is False and not built
    answers["second"].set()
    _finish_start(daemon)
    assert [cfg.policy.name for cfg in built] == ["policy_on_second"]


def test_eval_start_with_a_serverless_policy_stays_synchronous(tmp_path, monkeypatch):
    from dual_flexiv_control import session as sess

    daemon, built = _left_only_daemon(tmp_path, monkeypatch)
    for policy in ("stream",):
        daemon._handle_start(
            {"cmd": "start", "phase": "eval", "task": "default", "policy": policy})
        assert daemon.pending is None  # nothing to wait for: no server to ask
        assert built[-1].policy.kind == policy
    assert daemon.state.message == "test stop"


def test_eval_follower_error_forces_dry_run(tmp_path, monkeypatch):
    """An unsafe follower keeps policy/viz alive but removes every write path."""
    import numpy as np

    from dual_flexiv_control import session as sess

    # Compose directly instead of using the bimanual E2E fixture: this unit only
    # needs one control-capable follower and no hardware processes are started.
    overrides = [
        "rig=left_only",
        "runtime.sim=true",
        f"runtime.runtime_dir={tmp_path}/runtime",
        "arms.left.control_enabled=true",
    ]
    config = sess.compose_config(overrides)
    daemon = sess.SessionDaemon(config, overrides)
    built = []

    class _Consumer:
        name = "eval"
        drive_sides = None

    def _build(run_config, _run_id, *, task_name=None, unavailable_cameras=()):
        assert task_name == "default"
        built.append(run_config)
        return _Consumer()

    monkeypatch.setattr(sess, "build_consumer", _build)
    monkeypatch.setattr(
        sess, "advertised_policy_profile", lambda _cfg: (None, "openpi")
    )
    monkeypatch.setattr(sess, "preflight_run", lambda _cfg, _phase: "test stop")
    monkeypatch.setattr(
        daemon, "_arm_status",
        lambda _side: np.array([1.0, 1.0, 0.0, 0.0, 0.0]),
    )

    daemon._handle_start({"cmd": "start", "phase": "eval", "task": "default"})
    _finish_start(daemon)

    assert built and all(not arm.control_enabled for arm in built[0].arms.values())
    assert daemon.run is None
    assert daemon.session_qs["left"].empty(), "dry eval must not send EnterControl"


def test_eval_server_metadata_recomposes_matching_controller(tmp_path, monkeypatch):
    """A delta-qpos checkpoint must replace the endpoint policy's qpos default."""
    import numpy as np

    from dual_flexiv_control import session as sess

    overrides = [
        "rig=left_only",
        "runtime.sim=true",
        f"runtime.runtime_dir={tmp_path}/runtime",
        "arms.left.control_enabled=true",
    ]
    config = sess.compose_config(overrides)
    daemon = sess.SessionDaemon(config, overrides)
    built = []

    class _Consumer:
        name = "eval"
        drive_sides = None

    def _build(run_config, _run_id, *, task_name=None, unavailable_cameras=()):
        built.append(run_config)
        return _Consumer()

    monkeypatch.setattr(
        sess,
        "advertised_policy_profile",
        lambda _cfg: ("delta_qpos", "delta_qpos_fr_replug_70"),
    )
    monkeypatch.setattr(sess, "build_consumer", _build)
    monkeypatch.setattr(sess, "preflight_run", lambda _cfg, _phase: "test stop")
    monkeypatch.setattr(
        daemon,
        "_arm_status",
        lambda _side: np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
    )

    daemon._handle_start({"cmd": "start", "phase": "eval", "task": "default"})
    _finish_start(daemon)

    assert built
    assert built[0].policy.control.kind == "delta_qpos"
    assert built[0].policy.require_server_contract is True
    assert built[0].policy.name == "delta_qpos_fr_replug_70"
    assert built[0].task.eval.repo_id == "dfc/default_eval_delta_qpos_fr_replug_70"
    assert built[0].arms["left"].control.kind == "delta_qpos"


def test_delta_qpos_eval_entercontrol_uses_shared_joint_command_path(tmp_path, monkeypatch):
    import threading

    import numpy as np

    from dual_flexiv_control import session as sess

    overrides = [
        "rig=left_only",
        "runtime.sim=true",
        f"runtime.runtime_dir={tmp_path}/runtime",
        "arms.left.control_enabled=true",
    ]
    config = sess.compose_config(overrides)
    daemon = sess.SessionDaemon(config, overrides)

    class Consumer:
        name = "eval"
        drive_sides = None

        def bind_control_released_event(self, event):
            self.control_released_event = event

        def bind_eval_result(self, result):
            self.eval_result = result

    class Process:
        pid = 123
        exitcode = None

        def start(self):
            pass

    class Context:
        @staticmethod
        def Event():
            return threading.Event()

        @staticmethod
        def Value(_kind, value):
            return SimpleNamespace(value=value)

        @staticmethod
        def Process(**kwargs):
            return Process()

    daemon.ctx = Context()
    monkeypatch.setattr(
        sess,
        "advertised_policy_profile",
        lambda _cfg: ("delta_qpos", "delta_qpos_fr_replug_70"),
    )
    monkeypatch.setattr(
        sess, "build_consumer", lambda *_a, **_kw: Consumer()
    )
    monkeypatch.setattr(sess, "preflight_run", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        daemon,
        "_arm_status",
        lambda _side: np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
    )

    daemon._handle_start({"cmd": "start", "phase": "eval", "task": "default"})
    _finish_start(daemon)

    command = daemon.session_qs["left"].get(timeout=2.0)
    assert command.control.kind == "delta_qpos"
    assert not hasattr(command, "initial_q")


# ---------------------------------------------------------------------------
# Switch + pending queue (WS3), in-process units
# ---------------------------------------------------------------------------


def test_validate_start_matrix():
    from dual_flexiv_control.session import SessionDaemon

    v = SessionDaemon._validate_start
    assert v({"cmd": "start", "phase": "collection", "task": "t"}) is None
    assert v({"cmd": "switch", "phase": "eval", "task": "t", "port": 8000}) is None
    assert v({
        "cmd": "start", "phase": "eval", "task": "t",
        "control_enabled": {"left": True, "right": False},
    }) is None
    assert v({"cmd": "start", "phase": "skill", "task": "t", "skill": "s1"}) is None
    assert v({
        "cmd": "start", "phase": "skill", "task": "t", "skill": "reset",
        "on_success": {"cmd": "start", "phase": "collection", "task": "t"},
    }) is None
    assert "bad start" in v({"cmd": "start", "phase": "bogus", "task": "t"})
    assert "bad start" in v({"cmd": "start", "phase": "collection"})  # no task
    assert "bad start" in v({"cmd": "start", "phase": "skill", "skill": "s1"})
    assert "skill" in v({"cmd": "start", "phase": "skill"})  # no skill name
    assert "port" in v({"cmd": "start", "phase": "eval", "task": "t", "port": 99999})
    assert "host" in v({"cmd": "start", "phase": "eval", "task": "t", "host": "bad host"})
    assert "policy" in v({"cmd": "start", "phase": "eval", "task": "t", "policy": "../x"})
    assert "control_enabled" in v({
        "cmd": "start", "phase": "eval", "task": "t",
        "control_enabled": {"left": 1},
    })
    assert "on_success" in v({
        "cmd": "start", "phase": "skill", "task": "t", "skill": "reset",
        "on_success": {"cmd": "stop"},
    })
    assert "nested" in v({
        "cmd": "start", "phase": "skill", "task": "t", "skill": "reset",
        "on_success": {
            "cmd": "start", "phase": "collection", "task": "t",
            "on_success": {"cmd": "start", "phase": "eval", "task": "t"},
        },
    })


def test_success_continuation_fires_only_after_a_clean_run(tmp_path, monkeypatch):
    from dual_flexiv_control import session as sess

    class Process:
        def __init__(self, exitcode):
            self.exitcode = exitcode

        def is_alive(self):
            return False

        def join(self):
            pass

    def daemon_with(exitcode):
        daemon = sess.SessionDaemon.__new__(sess.SessionDaemon)
        daemon.config = SimpleNamespace(
            runtime=SimpleNamespace(runtime_dir=str(tmp_path))
        )
        daemon.run_id = "test-run"
        daemon.state = SimpleNamespace(
            run_seq=7,
            last_outcome=None,
            state=sess.SKILL,
            task="replug",
            phase=sess.SKILL,
            run_started_ts=1.0,
            message=None,
            pending={
                "phase": "collection",
                "task": "replug",
                "skill": None,
                "after_success_run_seq": 7,
            },
        )
        daemon.run = sess._ActiveRun(
            phase=sess.SKILL,
            task="replug",
            proc=Process(exitcode),
            stop_event=None,
            command_sides=["left", "right"],
        )
        daemon.pending = sess._PendingStart(
            cmd={"cmd": "start", "phase": "collection", "task": "replug"},
            after_success_run_seq=7,
        )
        return daemon

    monkeypatch.setattr(sess, "cleanup_sub", lambda *_a, **_kw: 0)

    successful = daemon_with(0)
    assert successful._reap_consumer() is True
    assert successful.pending is not None
    started = []
    successful._arms_still_in_control = lambda: []
    successful._handle_start = lambda cmd: started.append(cmd)
    assert successful._tend_pending() is True
    assert started == [
        {"cmd": "start", "phase": "collection", "task": "replug"}
    ]

    crashed = daemon_with(1)
    assert crashed._reap_consumer() is True
    assert crashed.pending is None
    assert crashed.state.pending is None
    assert "cancelled" in crashed.state.message


def test_switch_and_pending_lifecycle(tmp_path, monkeypatch):
    """switch: starts immediately when idle; queues + stops the run when busy;
    the queued start fires once idle, is abandoned past the wind-down deadline,
    and is cancelled by stop."""
    import threading

    from dual_flexiv_control import session as sess

    config, overrides = _compose_config(tmp_path)
    daemon = sess.SessionDaemon(config, overrides)
    started: list = []
    monkeypatch.setattr(
        daemon, "_handle_start", lambda cmd: started.append(cmd), raising=False
    )

    # Malformed switch: refused outright, nothing queued.
    daemon._handle_switch({"cmd": "switch", "phase": "bogus", "task": "t"})
    assert daemon.pending is None and "bad start" in daemon.state.message

    # Idle: a switch is just a start.
    daemon._handle_switch({"cmd": "switch", "phase": "eval", "task": "t"})
    assert started and started[-1]["phase"] == "eval" and daemon.pending is None

    # Active run: switch stops it and queues the start (deadline arms post-reap).
    run = sess._ActiveRun(
        phase="collection", task="t", proc=None,
        stop_event=threading.Event(), command_sides=["left"],
    )
    daemon.run = run
    daemon.state.state = sess.COLLECTION
    daemon._handle_switch({"cmd": "switch", "phase": "eval", "task": "t"})
    assert run.stopping and run.stop_event.is_set()
    assert daemon.pending is not None and daemon.pending.deadline is None
    assert daemon.state.pending == {"phase": "eval", "task": "t", "skill": None}
    assert "switching to eval" in daemon.state.message

    # Still running: nothing fires.
    n_started = len(started)
    assert daemon._tend_pending() is False
    assert len(started) == n_started

    # Run reaped, arms still winding down: deadline arms; expiry abandons it.
    daemon.run = None
    monkeypatch.setattr(daemon, "_arms_still_in_control", lambda: ["left"], raising=False)
    monkeypatch.setattr(sess, "_PENDING_WINDDOWN_S", 0.1)
    assert daemon._tend_pending() is False  # arms busy, deadline just armed
    assert daemon.pending.deadline is not None
    time.sleep(0.15)
    assert daemon._tend_pending() is True
    assert daemon.pending is None and daemon.state.pending is None
    assert "abandoned" in daemon.state.message
    assert len(started) == n_started

    # Queued start fires the moment the arms go idle.
    monkeypatch.setattr(daemon, "_arms_still_in_control", lambda: [], raising=False)
    daemon._handle_switch({"cmd": "switch", "phase": "collection", "task": "t2"})
    assert started[-1]["task"] == "t2"  # idle again: fired immediately

    # stop cancels a queued switch.
    daemon._set_pending({"cmd": "switch", "phase": "eval", "task": "t"}, deadline=None)
    daemon._handle_stop()
    assert daemon.pending is None and daemon.state.pending is None
    assert "cancelled" in daemon.state.message


def test_cancel_eval_marks_only_the_active_launch_before_stopping(tmp_path):
    from dual_flexiv_control import session as sess

    config, overrides = _compose_config(tmp_path)
    daemon = sess.SessionDaemon(config, overrides)
    daemon.state.state, daemon.state.run_seq = sess.EVAL, 7
    launch = "a" * 32
    cmd = dict(cmd="cancel_eval", run_id=daemon.run_id, run_seq=7, launch_id=launch)
    root = tmp_path / "runtime" / "agent" / "reflections"
    status = root / launch / "status.json"
    stops = []

    def observe_stop():
        stops.append(json.loads(status.read_text()))

    daemon.run = sess._ActiveRun(phase=sess.EVAL, task="blocks", proc=None,
                                 stop_event=SimpleNamespace(set=observe_stop), command_sides=[])
    for change in ({"run_seq": 6}, {"run_id": "other"}, {"launch_id": "../bad"}):
        daemon._dispatch_command("cancel_eval", {**cmd, **change})
        assert not status.exists() and not stops and not daemon.run.stopping
    daemon._dispatch_command("cancel_eval", cmd)
    assert daemon.run.stopping and daemon.state.state == sess.SAVING
    assert len(stops) == 1 and stops[0]["status"] == "skipped" and stops[0]["launch_id"] == launch
    daemon._dispatch_command("cancel_eval", {**cmd, "launch_id": "b" * 32})
    assert list(root.iterdir()) == [status.parent] and len(stops) == 1


def test_restart_replays_exact_active_start_after_stop(tmp_path):
    import threading

    from dual_flexiv_control import session as sess

    config, overrides = _compose_config(tmp_path)
    daemon = sess.SessionDaemon(config, overrides)
    start_cmd = {
        "cmd": "start",
        "phase": "skill",
        "task": "t",
        "skill": "reset",
        "control_enabled": {"left": True, "right": False},
        "on_success": {
            "cmd": "start",
            "phase": "collection",
            "task": "t",
        },
    }
    run = sess._ActiveRun(
        phase="skill",
        task="t",
        proc=None,
        stop_event=threading.Event(),
        command_sides=["left"],
        start_cmd=start_cmd,
    )
    daemon.run = run
    daemon.state.state = sess.SKILL

    daemon._handle_restart()

    assert run.stopping and run.stop_event.is_set()
    assert daemon.pending is not None
    assert daemon.pending.cmd == start_cmd
    assert "resetting skill" in daemon.state.message


def test_eval_outcome_updates_shared_recorder_value():
    from types import SimpleNamespace

    from dual_flexiv_control import session as sess

    daemon = sess.SessionDaemon.__new__(sess.SessionDaemon)
    result = SimpleNamespace(value=-1)
    daemon.run = sess._ActiveRun(
        phase=sess.EVAL,
        task="pick",
        proc=None,
        stop_event=None,
        command_sides=[],
        eval_result=result,
    )
    daemon.state = SimpleNamespace(message=None, eval_success=None)

    daemon._handle_eval_success({"success": True})
    assert result.value == 1
    assert daemon.state.eval_success is True

    daemon._handle_eval_success({"success": False})
    assert result.value == 0
    assert daemon.state.eval_success is False

    daemon._handle_eval_success({"success": "yes"})
    assert result.value == 0
    assert "bad eval outcome" in daemon.state.message


@pytest.mark.slow
def test_switch_collection_to_eval_sim(tmp_path):
    """End-to-end atomic switch: one command takes a live collection run through
    saving (episode committed) into an eval run, with zero manual retries."""
    proc, runtime_dir, log_path = _spawn_daemon(tmp_path)

    def _wait(pred, timeout_s, what):
        deadline = time.monotonic() + timeout_s
        raw = None
        while time.monotonic() < deadline:
            raw = read_state(runtime_dir)
            if raw is not None and pred(raw):
                return raw
            time.sleep(0.1)
        tail = ""
        if os.path.isfile(log_path):
            tail = "".join(open(log_path, errors="replace").readlines()[-30:])
        raise AssertionError(f"never observed: {what} (last: {raw!r})\n{tail}")

    try:
        _wait_state(runtime_dir, "viewing", 60.0, log_path)
        _wait(lambda r: not r.get("cameras_down") and not r.get("arms_down"),
              30.0, "hardware up")

        _send(proc, {"cmd": "start", "phase": "collection", "task": "default"})
        _wait_state(runtime_dir, "collection", 30.0, log_path)
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and _left_control_active(runtime_dir) is not True:
            time.sleep(0.2)
        assert _left_control_active(runtime_dir) is True
        time.sleep(1.0)  # record some frames

        _send(proc, {"cmd": "switch", "phase": "eval", "task": "default"})
        # The collection episode commits…
        raw = _wait(
            lambda r: (r.get("last_outcome") or {}).get("phase") == "collection",
            120.0, "collection outcome recorded",
        )
        assert raw["last_outcome"]["outcome"] == "saved", raw["last_outcome"]
        # …and the eval run starts on its own and finishes (hold policy).
        raw = _wait(
            lambda r: (r.get("last_outcome") or {}).get("phase") == "eval",
            120.0, "eval ran after the switch",
        )
        assert raw["last_outcome"]["outcome"] == "finished", raw["last_outcome"]
        # A switch with all cameras online still uses the task's normal dataset.
        assert (tmp_path / "datasets" / "dfc" / "bimanual").is_dir()

        proc.stdin.close()
        proc.wait(timeout=60.0)
        assert proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10.0)


@pytest.mark.slow
def test_eval_records_without_any_camera(tmp_path, monkeypatch):
    """A camera outage must not stall attach, the first observation, or saving."""
    from dual_flexiv_control import session as sess

    config, overrides = _compose_config(tmp_path, extra=[
        f"recording.root={tmp_path / 'datasets'}", "policy.kind=hold",
        "task.eval.num_timesteps=10", "task.eval.move_to_home=false",
    ])
    daemon = sess.SessionDaemon(config, overrides)
    monkeypatch.setattr(sess, "_CAMERA_RESPAWN_S", 120.0)
    try:
        daemon.start_hardware()
        for unit in daemon.cameras:
            unit.stop_event.set()
        for unit in daemon.cameras:
            unit.proc.join(timeout=10)
            assert not unit.proc.is_alive()
        daemon._tend_cameras()
        assert len(daemon.state.cameras_down) == 3
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            daemon._tend_arms()
            if not daemon.state.arms_down:
                break
            time.sleep(0.1)

        daemon._handle_start({"cmd": "start", "phase": "eval", "task": "default"})
        assert daemon.run is not None, daemon.state.message
        daemon.run.proc.join(timeout=60)
        assert daemon._reap_consumer()
        assert daemon.state.last_outcome["outcome"] == "finished", daemon.state.last_outcome
        saved = Path(daemon.state.eval_saved_episode["dataset_dir"])
        assert saved.name.endswith("__without_static__wrist_left__wrist_right")
        info = json.loads((saved / "meta" / "info.json").read_text())
        assert info["total_frames"] > 0
        assert not any(k.startswith("observation.images.") for k in info["features"])
    finally:
        daemon._teardown()


@pytest.mark.slow
def test_camera_death_is_not_fatal_and_respawns(tmp_path, monkeypatch):
    """A dead camera reads as down, launches continue with the other cameras,
    the arms stay up, and the camera respawns
    and recovers. Exercises the daemon's internals in-process (no subprocess)."""
    from hydra import compose
    from hydra import initialize_config_module
    from omegaconf import OmegaConf

    from dual_flexiv_control import session as sess
    from dual_flexiv_control.configs import register_configs

    register_configs()
    overrides = [
        "rig=bimanual",
        "runtime.sim=true",
        f"runtime.runtime_dir={tmp_path}/runtime",
        "arms.left.rate_hz=200", "arms.right.rate_hz=200",
        "cameras.wrist_left.width=64", "cameras.wrist_left.height=48",
        "cameras.wrist_right.width=64", "cameras.wrist_right.height=48",
        "cameras.static.width=64", "cameras.static.height=48",
    ]
    with initialize_config_module(config_module="dual_flexiv_control.conf", version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    config = OmegaConf.to_object(cfg)
    config.runtime.runtime_dir = str(tmp_path / "runtime")

    monkeypatch.setattr(sess, "_CAMERA_RESPAWN_S", 0.5)
    monkeypatch.setattr(sess, "_CAMERA_BOOT_GRACE_S", 10.0)
    monkeypatch.setattr(sess, "_CAMERA_FRESH_S", 1.0)
    monkeypatch.setattr(sess, "_CAMERA_KILL_GRACE_S", 0.2)
    daemon = sess.SessionDaemon(config, overrides)
    try:
        daemon.start_hardware()

        def _tend_until(cond, timeout_s, msg):
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                daemon._tend_cameras()
                if cond():
                    return
                time.sleep(0.2)
            raise AssertionError(f"{msg} (cameras_down={daemon.state.cameras_down})")

        # All three sim cameras come up producing.
        _tend_until(lambda: daemon.state.cameras_down == [], 30.0,
                    "cameras never all came up")

        # Kill one camera hard (as a wedged ZED would): session must survive.
        victim = daemon.cameras[0]
        victim.proc.kill()
        victim.proc.join(timeout=10.0)
        _tend_until(lambda: victim.node.name in daemon.state.cameras_down, 15.0,
                    "dead camera never reported down")
        assert daemon._arms_alive(), "arms must be unaffected by a camera death"

        # Reach preflight with a usable recorder while the camera is down.
        built = []
        build = sess.build_consumer

        def capture(*args, **kwargs):
            built.append(build(*args, **kwargs))
            return built[-1]

        monkeypatch.setattr(sess, "build_consumer", capture)
        monkeypatch.setattr(sess, "preflight_run", lambda *_: "test stop")
        daemon._handle_start({"cmd": "start", "phase": "collection", "task": "default"})
        assert daemon.state.message == "test stop"
        assert set(built[0].cameras) == set(config.cameras) - {victim.node.cam_name}
        assert built[0].cfg.repo_id.endswith("__without_" + victim.node.cam_name)

        # The camera respawns (paced) and recovers on its own.
        _tend_until(lambda: daemon.state.cameras_down == [], 30.0,
                    "killed camera never respawned/recovered")

        # Wedge a camera ALIVE (SIGSTOP freezes it mid-loop, like a ZED whose
        # device dropped: process up, frames stale). The supervisor must report
        # it down, then kill + respawn it — a wedged handle never heals in
        # place, so waiting on the old process would show "waiting on camera"
        # forever even after a replug.
        import signal as _signal
        victim = daemon.cameras[1]
        wedged_pid = victim.proc.pid
        os.kill(wedged_pid, _signal.SIGSTOP)
        try:
            _tend_until(lambda: victim.node.name in daemon.state.cameras_down, 20.0,
                        "stalled camera never reported down")
            _tend_until(lambda: daemon.state.cameras_down == [], 30.0,
                        "stalled camera never killed/respawned/recovered")
        finally:
            try:  # unfreeze on failure so teardown/escalation can reap it
                os.kill(wedged_pid, _signal.SIGCONT)
            except ProcessLookupError:
                pass
        assert victim.proc.pid != wedged_pid, "stalled camera was not replaced"
    finally:
        daemon._teardown()


def test_session_manager_backoff_and_give_up_on_boot_crashes(tmp_path, monkeypatch):
    """A daemon that dies at boot must NOT be hot-respawned on every rerun: each
    attempt seizes cameras/arms. ensure() backs off, gives up after 3 early
    deaths (surfacing why), and re-arms on shutdown() (Reset services)."""
    import time as _time

    from dual_flexiv_control.dashboard import session as dsession

    monkeypatch.chdir(tmp_path)
    # The "daemon" exits 3 immediately, like a rig whose camera cannot open.
    monkeypatch.setattr(dsession, "_daemon_cmd", lambda rig, sim: ["bash", "-c", "exit 3"])
    manager = dsession.SessionManager()

    assert manager.ensure("bimanual", sim=False) is True    # spawn #1
    manager._proc.wait(timeout=10.0)                        # let it die

    # Within the backoff window nothing respawns.
    assert manager.ensure("bimanual", sim=False) is False
    view = manager.view()
    assert view.state == "down" and "retrying" in (view.message or "")

    # Age past the backoff to allow attempts #2 and #3.
    for expected_deaths in (2, 3):
        manager._spawned_at = _time.monotonic() - dsession._RESPAWN_BACKOFF_S - 1
        assert manager.ensure("bimanual", sim=False) is True
        manager._proc.wait(timeout=10.0)
        manager._spawned_at = _time.monotonic() - dsession._RESPAWN_BACKOFF_S - 1
        if expected_deaths < 3:
            continue
        # Third early death: give up — no more respawns, message says so.
        assert manager.ensure("bimanual", sim=False) is False
        assert manager._early_deaths == 3
    view = manager.view()
    assert view.state == "down"
    assert "auto-restart paused" in (view.message or "")

    # A different target re-arms (deliberate change)…
    assert manager.ensure("bimanual", sim=True) is True
    manager._proc.wait(timeout=10.0)
    # …and so does shutdown() (the Reset services path).
    manager._early_deaths = 3
    manager._gave_up = True
    manager.shutdown()
    assert manager._gave_up is False and manager._early_deaths == 0
    manager._spawned_at = _time.monotonic() - dsession._RESPAWN_BACKOFF_S - 1
    assert manager.ensure("bimanual", sim=True) is True
    manager._proc.wait(timeout=10.0)


@pytest.mark.slow
def test_session_manager_spawns_views_and_shuts_down(tmp_path, monkeypatch):
    """The dashboard's SessionManager drives a real (sim) daemon: spawn on
    ensure(), read state through view(), refuse a redundant respawn, and shut
    down cleanly (stdin EOF) leaving no state file behind."""
    from dual_flexiv_control.dashboard.session import SessionManager

    # The daemon resolves runtime_dir against its cwd; the manager reads
    # session.json the same way — chdir to the tmp dir so both land there.
    monkeypatch.chdir(tmp_path)
    manager = SessionManager()
    try:
        assert manager.view().state == "down"
        assert manager.ensure("bimanual", sim=True) is True   # spawned
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline and manager.view().state != "viewing":
            time.sleep(0.2)
        view = manager.view()
        assert view.state == "viewing", f"never reached viewing: {view}"
        assert view.rig == "bimanual" and view.sim is True
        assert manager.ensure("bimanual", sim=True) is False  # already matching
        assert manager.send({"cmd": "stop"}) is True          # reachable (no-op stop)
    finally:
        manager.shutdown()
    assert manager.view().state == "down"
    assert read_state(tmp_path / "runtime") is None, "session.json must be swept"


@pytest.mark.slow
def test_second_daemon_on_same_runtime_dir_is_refused(tmp_path):
    """One session per runtime dir: a second daemon must refuse to start."""
    proc, runtime_dir, log_path = _spawn_daemon(tmp_path)
    try:
        _wait_state(runtime_dir, "viewing", 60.0, log_path)
        second = subprocess.run(
            [
                sys.executable, "-m", "dual_flexiv_control.session",
                "runtime.sim=true", f"runtime.runtime_dir={runtime_dir}",
            ],
            capture_output=True, text=True, timeout=60.0,
        )
        assert second.returncode != 0
        assert "already owns" in (second.stderr + second.stdout)
    finally:
        if proc.poll() is None:
            proc.stdin.close()
            try:
                proc.wait(timeout=60.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10.0)


def test_eval_start_with_policy_auto_picks_the_profile_from_the_server(tmp_path, monkeypatch):
    """The daemon, not the dashboard, turns ``auto`` into a profile: an eval
    started any way gets the same answer."""
    from dual_flexiv_control import session as sess
    from dual_flexiv_control.policy import profiles

    from dual_flexiv_control.configs import RTCCfg

    daemon, built = _left_only_daemon(tmp_path, monkeypatch)
    asked = []
    rtc = RTCCfg()  # the server advertises what the openpi_rtc profile expects

    def probe_server(host, port, timeout_s):
        asked.append((host, port))
        return {
            "robot": "dual_flexiv",
            "rtc": {
                "enabled": True, "protocol_version": 1,
                "execution_horizon": rtc.execution_horizon,
                "prefix_attention_schedule": rtc.prefix_attention_schedule,
                "max_guidance_weight": rtc.max_guidance_weight,
            },
            "policy_name": "served_policy",
        }, "websocket"

    monkeypatch.setattr(profiles, "probe_server", probe_server)
    monkeypatch.setattr(
        sess, "advertised_policy_profile",
        lambda _cfg: pytest.fail("auto must not take the configured profile's word"),
    )
    daemon._handle_start(
        {"cmd": "start", "phase": "eval", "task": "default", "policy": "auto", "port": 8123})
    assert daemon.pending.probe is not None and daemon.pending.probe.auto
    _finish_start(daemon)
    assert asked == [("localhost", 8123)]  # the task's host, the operator's port
    assert len(built) == 1
    assert built[0].policy.rtc.enabled and built[0].policy.port == 8123  # openpi_rtc, as picked
    assert built[0].policy.name == "served_policy"
    assert daemon.state.message == "test stop"


def test_eval_start_with_policy_auto_refuses_a_server_it_cannot_place(tmp_path, monkeypatch):
    from dual_flexiv_control import session as sess
    from dual_flexiv_control.policy import profiles

    daemon, built = _left_only_daemon(tmp_path, monkeypatch)
    monkeypatch.setattr(
        profiles, "probe_server", lambda host, port, timeout_s: ({"robot": "franka"}, "websocket"))
    daemon._handle_start({"cmd": "start", "phase": "eval", "task": "default", "policy": "auto"})
    _finish_start(daemon)
    assert not built
    assert "no policy profile could be picked" in daemon.state.message
    assert "by hand" in daemon.state.message

    def down(host, port, timeout_s):
        raise ConnectionRefusedError("refused")

    monkeypatch.setattr(profiles, "probe_server", down)
    daemon._handle_start({"cmd": "start", "phase": "eval", "task": "default", "policy": "auto"})
    _finish_start(daemon)
    assert not built and "is not reachable" in daemon.state.message


def test_dead_depth_producer_is_respawned_and_never_a_camera_fault(tmp_path, monkeypatch):
    """A rig depth producer is supervised by the daemon: a dead process is
    respawned at the camera pace, and it is never part of the health that
    blocks or stops a run."""
    from types import SimpleNamespace

    from dual_flexiv_control import session as sess

    config, overrides = _compose_config(tmp_path)
    daemon = sess.SessionDaemon(config, overrides)
    assert daemon._tend_depth() is False  # no depth producer running: nothing to do

    node = SimpleNamespace(name="stream:static_depth", stream_name="cam/static/depth")
    dead = SimpleNamespace(is_alive=lambda: False, exitcode=1)
    alive = SimpleNamespace(is_alive=lambda: True, exitcode=None)
    daemon.depth["static"] = sess._PolicyStreamUnit(node=node, proc=dead, stop_event=None)
    spawned = []
    monkeypatch.setattr(
        daemon, "_make_policy_stream_unit",
        lambda n: spawned.append(n) or sess._PolicyStreamUnit(
            node=n, proc=alive, stop_event="fresh"),
    )

    daemon._tend_depth()  # just spawned: paced, not respawned yet
    assert not spawned and daemon.depth["static"].announced_down
    daemon.depth["static"].spawned_at -= sess._CAMERA_RESPAWN_S + 1.0
    daemon._tend_depth()
    assert spawned == [node]
    assert daemon.depth["static"].proc is alive
    daemon._tend_depth()  # alive: left alone
    assert spawned == [node]
    assert daemon.state.cameras_down == []
