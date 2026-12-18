from __future__ import annotations

import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.interfaces.flexiv.native_rt import controller_args
from dual_flexiv_control.interfaces.flexiv.native_rt import find_controller
from dual_flexiv_control.streams.ring import SharedRingBuffer


def _arm():
    channel = SimpleNamespace(deadman_ms=100.0, deadman_hard_ms=500.0)
    control = SimpleNamespace(
        channel=channel,
        mode="NRT_JOINT_IMPEDANCE",
        joint_impedance=SimpleNamespace(
            K_q_fraction=1.0,
            K_q=[],
            Z_q=[0.8] * 7,
        ),
    )
    gripper = SimpleNamespace(
        enabled=True,
        name="Flexiv-GN01",
        velocity=0.1,
        force=40.0,
        move_rate_hz=15.0,
        deadband=0.02,
        init_on_start=False,
        open_width=None,
        closed_width=0.0,
    )
    return SimpleNamespace(
        serial="Rizon4s-test",
        tool_name="Flexiv-GN01",
        dof=7,
        control=control,
        wrench_frame="local",
        control_safety_check=False,
        control_bootstrap_safety_check=True,
        control_tolerance=0.5,
        verbose_rdk=False,
        rate_hz=200.0,
        gripper=gripper,
    )


def _coeffs():
    return SimpleNamespace(
        max_joint_vel=1.5,
        max_joint_acc=2.0,
        joint_stiffness_scale=1.0 / 3.0,
    )


def test_controller_argv_contains_all_ipc_and_safety_inputs():
    telemetry = {
        "robot_timestamp": "robot_timestamp",
        "q": "q",
        "theta": "theta",
        "dq": "dq",
        "dtheta": "dtheta",
        "tau": "tau",
        "tau_des": "tau_des",
        "tau_dot": "tau_dot",
        "tau_ext": "tau_ext",
        "tau_interact": "tau_interact",
        "temperature": "temperature",
        "flange_pose": "flange_pose",
        "ft_sensor_raw": "ft_sensor_raw",
        "wrench_tcp": "wrench_tcp",
        "wrench_world": "wrench_world",
        "wrench_tcp_raw": "wrench_tcp_raw",
        "wrench_world_raw": "wrench_world_raw",
        "wrench": "wrench",
        "eef": "eef",
        "eef_vel": "eef_vel",
        "status": "status",
        "gripper": "gripper_state",
    }
    args = controller_args(
        Path("/controller"),
        side="right",
        arm=_arm(),
        control=_arm().control,
        coeffs=_coeffs(),
        setpoint_shm="setpoint",
        command_shm="command",
        telemetry_shm=telemetry,
        gripper_shm="gripper",
        factr_shm="factr_left",
        command_eef_shm="command_eef",
        command_q_shm="command_q",
        control_report=Path("/reports/left controller.json"),
    )
    pairs = dict(zip(args[1::2], args[2::2], strict=True))

    assert pairs["--serial"] == "Rizon4s-test"
    assert pairs["--control-report"] == "/reports/left controller.json"
    assert pairs["--tool-name"] == "Flexiv-GN01"
    assert pairs["--setpoint-shm"] == "setpoint"
    assert pairs["--q-shm"] == "q"
    assert pairs["--tau-des-shm"] == "tau_des"
    assert pairs["--wrench-tcp-raw-shm"] == "wrench_tcp_raw"
    assert pairs["--tau-interact-shm"] == "tau_interact"
    assert pairs["--ft-sensor-raw-shm"] == "ft_sensor_raw"
    assert pairs["--status-shm"] == "status"
    assert pairs["--safety-check"] == "0"
    assert pairs["--bootstrap-safety-check"] == "1"
    assert pairs["--deadman-hard-ms"] == "500.0"
    assert pairs["--max-joint-vel"] == "1.5"
    assert pairs["--max-joint-acc"] == "2.0"
    assert pairs["--control-mode"] == "NRT_JOINT_IMPEDANCE"
    assert pairs["--control-rate"] == "200.0"
    assert pairs["--joint-k-fraction"] == "1.0"
    assert pairs["--joint-z"] == "0.8,0.8,0.8,0.8,0.8,0.8,0.8"
    assert float(pairs["--joint-stiffness-scale"]) == pytest.approx(1.0 / 3.0)
    assert pairs["--factr-shm"] == "factr_left"
    assert pairs["--command-eef-shm"] == "command_eef"
    assert pairs["--command-q-shm"] == "command_q"
    assert pairs["--gripper-name"] == "Flexiv-GN01"
    assert pairs["--gripper-state-shm"] == "gripper_state"
    assert pairs["--gripper-state-rate"] == "20.0"
    assert pairs["--gripper-init"] == "0"
    assert pairs["--gripper-closed-width"] == "0.0"
    assert "--gripper-open-width" not in pairs


def test_native_binary_reads_python_ring_abi():
    try:
        executable = find_controller()
    except FileNotFoundError:
        pytest.skip("native controller has not been built")

    name = f"dfc_native_rt_test_{time.monotonic_ns()}"
    ring = SharedRingBuffer.create(name, capacity=4, dim=3, dtype="float64")
    try:
        stamp = time.monotonic_ns()
        ring.append(np.array([1.0, 2.0, 3.0]), stamp)
        result = subprocess.run(
            [
                str(executable),
                "--validate-ring",
                ring.name,
                "--expected-dim",
                "3",
                "--roundtrip",
                "1",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        assert result.returncode == 0, result.stderr
        assert "dim=3" in result.stdout
        assert f"timestamp={stamp}" in result.stdout
        returned = ring.latest()
        assert returned.n == 1
        assert returned.newest_t_ns == stamp + 1
        np.testing.assert_allclose(returned.newest, [1.0, 2.0, 3.0])
    finally:
        ring.close()
        ring.unlink()


def test_native_joint_clipping_selects_nearest_branch():
    try:
        executable = find_controller()
    except FileNotFoundError:
        pytest.skip("native controller has not been built")
    result = subprocess.run(
        [str(executable), "--validate-joint-clipping"],
        check=False,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    assert result.returncode == 0, result.stderr
    assert "ok joint clipping" in result.stdout
