"""Simulated bimanual controller handoff through the actual stream and LeRobot stack."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from dual_flexiv_control.control.dynamic import FORCE, JOINT
from dual_flexiv_control.layout import DFCStateActionLayout
from dual_flexiv_control.policy.code import SkillLibrary


PROGRAM = """
def run(robot):
    robot.switch_controller("left", "cartesian_force", wrench=[0, 0, 2, 0, 0, 0])
    robot.set_control_coefficients("right", stiffness_scale=0.5, damping_ratio=0.6)
    yield from robot.hold(0.1)
    robot.set_control_coefficients("left", damping_ratio=0.55)
    robot.set_control_coefficients("right", stiffness_scale=0.7)
    yield from robot.hold(0.1)
    robot.switch_controller("left", "joint_impedance", stiffness_scale=0.5, damping_ratio=0.6)
    robot.switch_controller("right", "cartesian_force")
    robot.set_wrench("right", [0, 0, 2, 0, 0, 0])
    yield from robot.hold(0.1)
    robot.switch_controller("right", "joint_impedance", stiffness_scale=0.5, damping_ratio=0.6)
    yield from robot.hold(0.1)
"""


@pytest.mark.slow
def test_switching_and_recording_both_arms_in_one_rollout(tmp_path, monkeypatch):
    pytest.importorskip("lerobot")
    pq = pytest.importorskip("pyarrow.parquet")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "clients/dfc_policy_client/src"))
    monkeypatch.syspath_prepend(str(root / "clients/dfc_skill_server/src"))
    from dfc_policy_client import PolicyClient
    from dfc_skill_server.execute import run_episode
    from dfc_skill_server.rig import Rig

    runtime = tmp_path / "runtime"
    log = tmp_path / "sim.log"
    options = [
        "rig=bimanual", "runtime.sim=true", "runtime.phase=eval", "policy=stream",
        "runtime.duration_s=30", "task.eval.move_to_home=false", "task.eval.num_timesteps=180",
        "depth.static.calibration_file=''", f"runtime.runtime_dir={runtime}",
        f"recording.root={tmp_path}/datasets", f"hydra.run.dir={tmp_path}/hydra",
        *(f"cameras.{camera}.{dim}={value}" for camera in ("wrist_left", "wrist_right", "static")
          for dim, value in (("width", 64), ("height", 48))),
    ]
    with log.open("w") as out:
        proc = subprocess.Popen([sys.executable, "-m", "dual_flexiv_control.system", *options],
                                cwd=root, stdout=out, stderr=subprocess.STDOUT)
    try:
        episode = PolicyClient(runtime).wait_for_episode(18)
        assert episode, log.read_text()[-2400:]
        with episode:
            assert episode.info["dynamic_control"] == 1
            rig = Rig(DFCStateActionLayout.bimanual_qpos(), skills=SkillLibrary(load=False))
            result = run_episode(episode, rig, PROGRAM, "swap.py", settle_s=0.05)
            assert result["finished"] and not result["error"], (
                result["error"], log.read_text()[-2500:])
            assert not episode.rejected
        assert proc.wait(timeout=30) == 0, log.read_text()[-2400:]
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)

    metadata = next((tmp_path / "datasets").rglob("dfc.json"))
    episodes = json.loads(metadata.read_text())["episodes"]
    assert list(episodes) == ["0"]
    saved = episodes["0"]
    assert saved["control"]["force_limits"]["max_linear_vel"] == 0.02
    assert saved["control"]["force_limits"]["max_command_norm_N"] == 10
    events = saved["control"]["events"]
    times = [e["timestamp_ns"] for e in events]
    assert times == sorted(times)
    directory = metadata.parents[1] / saved["full_rate_proprio"]["path"]
    samples = pq.read_table(directory / "samples.parquet").to_pylist()
    for side, modes in (("left", [FORCE, FORCE, JOINT]), ("right", [JOINT, JOINT, FORCE, JOINT])):
        for kind in ("requested", "applied"):
            changes = [e for e in events if e["side"] == side and e["event"] == kind]
            assert [e["mode"] for e in changes] == modes
            assert changes[-1]["stiffness_unit"] == "startup_scale"
            assert changes[-1]["stiffness"] == [0.5] * 7
            assert changes[-1]["damping_ratio"] == [0.6] * 7
            assert [e["revision"] for e in changes] == list(range(1, len(modes) + 1))
        applied = [s for s in samples if s["stream"] == f"cmd/{side}/controller_applied"]
        assert any(s["values"][24] == 2.0 for s in applied)
        assert applied[-1]["values"][2:9] == [0.5] * 7
        assert all(len(s["values"]) == 35 for s in applied)
        assert np.all(np.diff([s["sequence_index"] for s in applied]) == 1)
