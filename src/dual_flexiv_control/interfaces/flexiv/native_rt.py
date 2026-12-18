"""Launch the RDK 1.8 C++ hardware joint-impedance controller.

The Python arm process owns the shared-memory segments for its whole lifetime.
During a hardware joint control session it releases its Python ``Robot`` handle
and this process temporarily becomes the sole RDK owner, consuming the existing
brain channels and publishing into the existing telemetry rings.
Both qpos and policy-side-accumulated delta_qpos use RDK's bounded NRT joint-impedance
motion generator.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

from ...proprio import GRIPPER_STATE_RATE_HZ


EXECUTABLE = "dfc-flexiv-rt-controller"


def find_controller() -> Path:
    """Resolve the native controller, with a useful source-tree default."""
    override = os.environ.get("DFC_FLEXIV_RT_CONTROLLER")
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override).expanduser())
    installed = shutil.which(EXECUTABLE)
    if installed:
        candidates.append(Path(installed))
    # native_rt.py -> flexiv -> interfaces -> dual_flexiv_control -> src -> repo
    repo = Path(__file__).resolve().parents[4]
    candidates.append(repo / "build" / "native-flexiv-rt" / EXECUTABLE)
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    raise FileNotFoundError(
        "native Flexiv RT controller is not built; run "
        "native/flexiv_rt_controller/build.sh or set DFC_FLEXIV_RT_CONTROLLER"
    )


def _add(args: list[str], key: str, value) -> None:
    args.extend((key, str(value)))


def _vector(values) -> str:
    return ",".join(str(float(value)) for value in values)


def controller_args(
    executable: Path,
    *,
    side: str,
    arm,
    control,
    coeffs,
    setpoint_shm: str,
    command_shm: str,
    telemetry_shm: dict[str, str],
    gripper_shm: str | None,
    factr_shm: str | None = None,
    command_eef_shm: str | None = None,
    command_q_shm: str | None = None,
    control_report: Path | None = None,
    controller_shm: str | None = None,
    controller_applied_shm: str | None = None,
) -> list[str]:
    """Build the sidecar argv without a shell (values remain literal)."""
    args = [str(executable)]
    _add(args, "--serial", arm.serial)
    if control_report is not None:
        _add(args, "--control-report", control_report)
    _add(args, "--dof", arm.dof)
    if arm.tool_name:
        _add(args, "--tool-name", arm.tool_name)
    _add(args, "--setpoint-shm", setpoint_shm)
    _add(args, "--command-shm", command_shm)
    for signal, flag in (
        ("robot_timestamp", "--robot-timestamp-shm"),
        ("q", "--q-shm"),
        ("theta", "--theta-shm"),
        ("dq", "--dq-shm"),
        ("dtheta", "--dtheta-shm"),
        ("tau", "--tau-shm"),
        ("tau_des", "--tau-des-shm"),
        ("tau_dot", "--tau-dot-shm"),
        ("tau_ext", "--tau-ext-shm"),
        ("tau_interact", "--tau-interact-shm"),
        ("temperature", "--temperature-shm"),
        ("flange_pose", "--flange-pose-shm"),
        ("ft_sensor_raw", "--ft-sensor-raw-shm"),
        ("wrench_tcp", "--wrench-tcp-shm"),
        ("wrench_world", "--wrench-world-shm"),
        ("wrench_tcp_raw", "--wrench-tcp-raw-shm"),
        ("wrench_world_raw", "--wrench-world-raw-shm"),
        ("wrench", "--wrench-shm"),
        ("eef", "--eef-shm"),
        ("eef_vel", "--eef-vel-shm"),
        ("status", "--status-shm"),
    ):
        _add(args, flag, telemetry_shm[signal])
    _add(args, "--wrench-frame", arm.wrench_frame)
    _add(args, "--deadman-ms", control.channel.deadman_ms)
    _add(args, "--deadman-hard-ms", control.channel.deadman_hard_ms)
    _add(
        args,
        "--bootstrap-safety-check",
        int(arm.control_bootstrap_safety_check),
    )
    _add(args, "--safety-check", int(arm.control_safety_check))
    _add(args, "--tolerance", arm.control_tolerance)
    _add(args, "--verbose", int(arm.verbose_rdk))
    _add(args, "--max-joint-vel", coeffs.max_joint_vel)
    _add(args, "--max-joint-acc", coeffs.max_joint_acc)
    if (controller_shm is None) != (controller_applied_shm is None):
        raise ValueError("both dynamic controller channels are required")
    if controller_shm is not None:
        _add(args, "--controller-shm", controller_shm)
        _add(args, "--controller-applied-shm", controller_applied_shm)
        limits = coeffs.max_contact_wrench
        _add(args, "--max-contact-wrench", _vector(
            [40.0] * 3 + [12.0] * 3 if limits is None else limits
        ))
        _add(args, "--max-linear-vel", coeffs.max_linear_vel)
        _add(args, "--max-angular-vel", coeffs.max_angular_vel)
        _add(args, "--max-linear-acc", coeffs.max_linear_acc)
        _add(args, "--max-angular-acc", coeffs.max_angular_acc)
    _add(args, "--control-mode", control.mode)
    _add(args, "--control-rate", arm.rate_hz)
    if control.mode != "NRT_JOINT_IMPEDANCE":
        raise ValueError(
            f"native joint control requires NRT_JOINT_IMPEDANCE, got {control.mode!r}"
        )
    impedance = control.joint_impedance
    if impedance is None:
        raise ValueError("NRT_JOINT_IMPEDANCE requires joint_impedance")
    _add(args, "--joint-stiffness-scale", coeffs.joint_stiffness_scale)
    if impedance.K_q_fraction is not None:
        _add(args, "--joint-k-fraction", impedance.K_q_fraction)
    else:
        _add(args, "--joint-k", _vector(impedance.K_q))
    _add(args, "--joint-z", _vector(impedance.Z_q))
    if (factr_shm is None) != (command_eef_shm is None):
        raise ValueError("factr_shm and command_eef_shm must be provided together")
    if factr_shm is not None:
        _add(args, "--factr-shm", factr_shm)
        _add(args, "--command-eef-shm", command_eef_shm)
    if command_q_shm is not None:
        _add(args, "--command-q-shm", command_q_shm)
    if gripper_shm is not None and arm.gripper.enabled and arm.gripper.name:
        _add(args, "--gripper-shm", gripper_shm)
        _add(args, "--gripper-state-shm", telemetry_shm["gripper"])
        _add(args, "--gripper-state-rate", GRIPPER_STATE_RATE_HZ)
        _add(args, "--gripper-name", arm.gripper.name)
        _add(args, "--gripper-velocity", arm.gripper.velocity)
        _add(args, "--gripper-force", arm.gripper.force)
        _add(args, "--gripper-rate", arm.gripper.move_rate_hz)
        _add(args, "--gripper-deadband", arm.gripper.deadband)
        _add(args, "--gripper-init", int(arm.gripper.init_on_start))
        if arm.gripper.open_width is not None:
            _add(args, "--gripper-open-width", arm.gripper.open_width)
        if arm.gripper.closed_width is not None:
            _add(args, "--gripper-closed-width", arm.gripper.closed_width)
    return args


def require_dynamic_controller(executable: Path) -> None:
    """Reject stale binaries which ignore the new channel flags before handoff."""
    try:
        result = subprocess.run(
            [str(executable), "--controller-protocol"],
            capture_output=True, check=True, timeout=2,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            "native controller protocol probe failed; rebuild native/flexiv_rt_controller"
        ) from exc
    if result.stdout.strip() != b"dfc-dynamic-controller-v1":
        raise RuntimeError("native controller does not support dynamic control protocol v1")


def run_controller(args: list[str], stop_event, *, model_socket=None) -> None:
    """Run until STOP/deadman or process shutdown, then require a clean exit."""
    if model_socket is None:
        process = subprocess.Popen(args)
    else:
        # Retain only the parent endpoint after spawn so an exited controller
        # produces immediate EOF, even while the arm process is polling it.
        with model_socket:
            fd = model_socket.fileno()
            process = subprocess.Popen([*args, "--model-fd", str(fd)], pass_fds=(fd,))
    try:
        while process.poll() is None:
            if stop_event.is_set():
                process.terminate()
                break
            time.sleep(0.01)
        try:
            returncode = process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            process.kill()
            returncode = process.wait(timeout=2.0)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2.0)
    if returncode != 0:
        raise RuntimeError(f"native RT controller exited with status {returncode}")
