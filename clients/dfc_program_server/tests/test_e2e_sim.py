"""The program server against the real control service in simulation.

Real: the session daemon, the stream policy and its gateway, the shared streams,
the recording, the policy client, the program server and its HTTP API. Simulated:
the arm and the cameras. The test plays the operator: it arms an entry over
HTTP, runs a preflight, then starts the eval through the session socket.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

NUDGE_LEFT = '''\
"""Turn the left arm's sixth joint by an operator-set amount."""

ENTRY = {"nudge_left": {
    "summary": "Turn joint 6 of the left arm",
    "task": "default",
    "policy": "stream",
    "sides": ["left"],
    "success_status": ["moved"],
    "arguments": {"amount_rad": {"type": "float", "default": 0.05, "min": 0.0, "max": 0.2,
                                 "unit": "rad", "key": "amount_rad"}},
}}


def run(robot):
    start = robot.q("left")
    goal = start.copy()
    goal[5] += robot.parameters["amount_rad"]
    n = robot.steps(1.5)
    for i in range(1, n + 1):
        s = 0.5 - 0.5 * math.cos(math.pi * i / n)
        yield robot.action({"left": start + (goal - start) * s})
    robot.results["nudge"] = {"status": "moved", "commanded_rad": float(goal[5] - start[5])}
'''


def _post(base: str, path: str, body: dict, timeout_s: float = 60.0) -> dict:
    request = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return json.loads(response.read())


@pytest.mark.slow
def test_an_armed_entry_runs_when_a_person_starts_the_eval(tmp_path):
    from dfc_policy_client import Streams
    from dfc_program_server.http import serve
    from dfc_program_server.server import ProgramServer
    from dual_flexiv_control.session_socket import SessionClient

    runtime_dir = tmp_path / "runtime"
    datasets = tmp_path / "datasets"
    programs = tmp_path / "programs"
    programs.mkdir()
    (programs / "nudge_left.py").write_text(NUDGE_LEFT)
    overrides = [
        "rig=bimanual", "runtime.sim=true", f"runtime.runtime_dir={runtime_dir}",
        f"recording.root={datasets}", f"skill.root={tmp_path / 'skills'}",
        "runtime.save_grace_s=60",
        "arms.left.control_enabled=true",
        "arms.left.rate_hz=200", "arms.right.rate_hz=200",
        "arms.left.control_attach_timeout_s=20", "arms.right.control_attach_timeout_s=20",
        "cameras.wrist_left.width=64", "cameras.wrist_left.height=48",
        "cameras.wrist_right.width=64", "cameras.wrist_right.height=48",
        "cameras.static.width=64", "cameras.static.height=48",
        "task.eval.num_timesteps=150",
        "policy.stream.ready_timeout_s=30",
    ]
    log_path = tmp_path / "daemon.log"
    with open(log_path, "w") as logf:
        daemon = subprocess.Popen(
            [sys.executable, "-m", "dual_flexiv_control.session", "--detached",
             "--on-orphan=shutdown", *overrides],
            stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
        )
    owner = server = httpd = None

    def tail() -> str:
        log = server.log.text() if server is not None else ""
        return log_path.read_text()[-4000:] + "\n--- program server ---\n" + log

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
            streams.wait_for(["left/q", "cam/static/left", "cam/static/right"], timeout_s=60.0)

        server = ProgramServer(runtime_dir, program_dirs=[programs], reports_dir=tmp_path / "runs")
        httpd = serve(server, port=0, background=True)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        status = _post(base, "/select", {"entry": "nudge_left", "arguments": {"amount_rad": 0.15}})
        assert status["state"] == "armed" and status["selection"]["rig"] == "bimanual", status
        report = _post(base, "/preflight", {"full": True})
        assert report["ok"] and report["rows"] == 150, report
        time.sleep(1.0)
        assert owner.state.get("state") == "viewing"  # arming and preflight moved nothing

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
        state = owner.wait_state(
            lambda s: s.get("state") == "viewing"
            and (s.get("last_outcome") or {}).get("run_seq") == run_seq, 120.0)
        assert state is not None, tail()
        deadline = time.monotonic() + 30.0
        while server.last_run is None and time.monotonic() < deadline:
            time.sleep(0.2)
        last = server.last_run
        assert last is not None, tail()
        assert last["success"] is True and last["error"] is None and last["finished"], (last, tail())
        assert last["status"]["rejected"] == 0 and last["status"]["accepted"] >= 100, last
        moved = np.array(last["q_after"]["left"]) - np.array(last["q_before"]["left"])
        assert moved[5] == pytest.approx(0.15, abs=0.02), (moved, tail())
        assert server.state == "armed"  # ready for the next run
        assert "policy 'stream'" in server.log.text()  # the service's hello names its policy
        folder = Path(last["folder"])
        assert json.loads((folder / "report.json").read_text())["entry"] == "nudge_left"
        assert (folder / "source.py").read_text() == NUDGE_LEFT

        # The recording says which entry ran, with which arguments.
        episodes = []
        for path in sorted(Path(datasets).rglob("meta/dfc.json")):
            saved = json.loads(path.read_text()).get("episodes") or {}
            episodes.extend(saved[key] for key in sorted(saved, key=int))
        assert len(episodes) == 1, tail()
        served = episodes[0]["policy"]["server"]["stream"]
        assert served["program"] == "dfc-program-server", served
        assert served["program_entry"]["entry"] == "nudge_left", served
        assert served["program_entry"]["arguments"] == {"amount_rad": 0.15}, served
        assert served["reported_success"] is True, served
    finally:
        if httpd is not None:
            httpd.shutdown()
        if server is not None:
            server.close()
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
