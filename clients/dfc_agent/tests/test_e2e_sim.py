"""The agent loop against the real control service in simulation.

Everything is real except the model (scripted) and the arm (simulated): the
session daemon, the stream policy and its gateway, the policy client, the shared
streams, and the recording.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from dfc_agent.loop import Agent
from dfc_agent.model import ScriptedModel
from dfc_agent.rig import Rig

MOVE_LEFT = '''\
def run(robot):
    start = robot.q("left")
    goal = start.copy()
    goal[5] += 0.15
    n = robot.steps(1.5)
    for i in range(1, n + 1):
        s = 0.5 - 0.5 * math.cos(math.pi * i / n)
        yield robot.action({"left": start + (goal - start) * s})
    robot.results["commanded_change_rad"] = float(goal[5] - start[5])
'''


@pytest.mark.slow
def test_agent_drives_a_simulated_run_through_the_real_service(tmp_path):
    from dfc_policy_client import PolicyClient, Streams
    from dual_flexiv_control.session_socket import SessionClient
    from dual_flexiv_control.tools.rig_model import base_in_mount

    runtime_dir = tmp_path / "runtime"
    # The simulated gateway also needs a scene. Keep the calibration in
    # this test's private runtime so it never reads the operator's rig.
    calibration = runtime_dir / "calibrations" / "static_stereo.json"
    calibration.parent.mkdir(parents=True)
    table, camera = np.eye(4), np.diag([1., -1., -1., 1.])
    # The Rizon bases are tilted. Place the horizontal table in mount coordinates.
    table[:3, 3] = [0., .65, -.213]
    camera[:3, 3] = [0., .65, .8]
    base = np.linalg.inv(base_in_mount("right"))
    calibration.write_text(json.dumps({
        "side": "right", "table": {"pose": (base @ table).tolist(), "size": [1.6, .96, .1]},
        "T_base_camera": (base @ camera).tolist(), "image_size": [64, 48], "baseline_m": .12,
        "K": [[50, 0, 32], [0, 50, 24], [0, 0, 1]], "T_flange_tcp": np.eye(4).tolist(),
    }))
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
        "task.eval.num_timesteps=150",          # 10 s at 15 Hz: room for a 1.5 s program
        "policy.stream.ready_timeout_s=30",
    ]
    log_path = tmp_path / "daemon.log"
    with open(log_path, "w") as logf:
        daemon = subprocess.Popen(
            [sys.executable, "-m", "dual_flexiv_control.session", "--detached",
             "--on-orphan=shutdown", *overrides],
            stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
        )
    owner = None
    said: list[str] = []

    def tail() -> str:
        return log_path.read_text()[-4000:] + "\n--- agent ---\n" + "\n".join(said)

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

        with Streams.open(runtime_dir) as streams:
            streams.wait_for(["left/q"], timeout_s=30.0)
            # The camera nodes publish a moment after the session reports viewing.
            cameras, deadline = [], time.monotonic() + 60.0
            while time.monotonic() < deadline:
                # Depth now shares the camera prefix. Only RGB views are
                # synchronized inputs to this JPEG-based program agent.
                found = sorted(n for n in streams.names() if n in {"cam/static/left", "cam/static/right"})
                if found and found == cameras:
                    break
                cameras = found
                time.sleep(1.0)
            assert cameras, tail()
            streams.wait_for(cameras, timeout_s=30.0)
        rig = Rig.from_config("bimanual", ["left"], task="default", cameras=cameras, rate_hz=100.0,
                              max_joint_vel=1.0)
        client = PolicyClient(str(runtime_dir), name="dfc_agent")
        model = ScriptedModel([f"```python\n{MOVE_LEFT}```", "DONE: success — joint 6 moved."])
        waiting = threading.Event()

        def say(text: str) -> None:
            said.append(text)
            if "start a stream eval" in text:
                waiting.set()

        agent = Agent(model, rig, system_prompt="Dashboard instructions", open_streams=lambda: Streams.open(runtime_dir),
                      next_episode=lambda: client.wait_for_episode(timeout_s=120.0),
                      out_dir=tmp_path / "sessions", say=say)
        result: dict = {}

        def work() -> None:
            try:
                result["outcome"] = agent.run("Rotate the left arm's sixth joint by 0.15 rad")
            except BaseException as exc:  # surfaced by the assertions below
                result["error"] = exc

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        # The program is written and checked with the arm idle; nothing runs yet.
        assert waiting.wait(60.0), (result, tail())
        assert owner.state.get("state") == "viewing"

        # A person starts the eval; only now does the program reach the arm.
        deadline = time.monotonic() + 90.0
        while True:
            reply = owner.request(
                {"cmd": "start", "phase": "eval", "task": "default", "policy": "stream"},
                timeout_s=30.0)
            if reply["state"]["state"] == "eval":
                run_seq = reply["state"]["run_seq"]
                break
            assert time.monotonic() < deadline, (reply, tail())
            time.sleep(1.0)
        thread.join(timeout=120.0)
        assert not thread.is_alive() and "error" not in result, (result, tail())
        state = owner.wait_state(
            lambda s: s.get("state") == "viewing"
            and (s.get("last_outcome") or {}).get("run_seq") == run_seq, 120.0)
        assert state is not None, tail()
        assert state["last_outcome"]["outcome"] == "finished", (state, tail())

        outcome = result["outcome"]
        assert outcome.status == "success" and outcome.runs == 1, (outcome, tail())
        # The check assumed the same start pose the service then moved the arm to.
        assert not any("did not start from" in text for text in said), tail()
        check = json.loads((outcome.session_dir / "program_01.check.json").read_text())
        d = outcome.session_dir
        assert check["ok"] and check["rows"] == 150
        run = json.loads((d / "program_01.run.json").read_text())
        assert run["error"] is None and run["finished"] and run["rows"] == 150, (run, tail())
        # A few targets arrive late while the recorder's video encoders start (the
        # service's own end-to-end test allows the same); none is rejected.
        assert run["status"]["rejected"] == 0 and run["status"]["accepted"] >= 100, run
        assert run["status"]["late"] < 60, run
        assert run["results"] == {"commanded_change_rad": pytest.approx(0.15)}
        # The simulated arm really went where the program sent it.
        moved = np.array(run["q_after"]["left"]) - np.array(run["q_before"]["left"])
        assert moved[5] == pytest.approx(0.15, abs=0.02), (moved, tail())
        assert np.abs(np.delete(moved, 5)).max() < 0.02, moved
        assert (d / "final.py").read_text() == MOVE_LEFT
        for camera in cameras:
            key = camera[4:].replace("/", "_")
            assert (d / f"program_01.run.after.{key}.jpg").stat().st_size > 0
        # The service recorded the run as driven by this program.
        episodes = []
        for path in sorted(Path(datasets).rglob("meta/dfc.json")):
            saved = json.loads(path.read_text()).get("episodes") or {}
            episodes.extend(saved[key] for key in sorted(saved, key=int))
        assert len(episodes) == 1, tail()
        served = episodes[0]["policy"]["server"]["stream"]
        assert served["program"] == "dfc_agent" and served["rejected_targets"] == 0, served
        assert served["accepted_targets"] >= 100 and served["late_targets"] < 60, served
        # The program finished the episode itself, well before the run's time limit.
        assert episodes[0]["rollout"]["recorded_timesteps"] < 150, episodes[0]["rollout"]
    finally:
        if owner is not None:
            try:
                owner.request({"cmd": "shutdown"}, timeout_s=10.0)
            except Exception:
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
