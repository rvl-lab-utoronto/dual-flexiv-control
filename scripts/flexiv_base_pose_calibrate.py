#!/usr/bin/env python3
"""Estimate a Flexiv base's gravity-observable pose from torque and TCP wrench.

This hardware-facing calibration deliberately moves one arm through a set of
joint postures.  The complete motion/settle/static trace is polled at high rate,
but only low-velocity samples from the final static window at each posture enter
the fit.  Three complementary estimates are produced:

1. ``tau - tau_des`` and Flexiv's own ``Model(robot, gravity_vector)`` identify
   physical gravity expressed in the robot base frame.  RDK documents
   ``tau_des`` as excluding gravity/Coriolis/centrifugal compensation, so this
   subtraction removes settled position-feedback effort from measured torque.
2. ``tau - tau_des - tau_ext`` identifies the equivalent gravity already handled
   by the controller's internal compensation; ``tau_ext`` measures its residual.
3. ``ext_wrench_in_world_raw`` and the model TCP Jacobian independently identify
   the same compensation residual through the TCP-wrench route.

The reported rotation maps robot-base vectors into a gravity-aligned world.  A
gravity experiment cannot observe base translation or yaw, so those values are
never invented: pass mechanically/surveyed values via ``--translation-m`` and
``--yaw-deg`` if a full pose is needed.

Typical use (stop dual-flexiv-control first, clear the workspace, keep E-stop in
reach, and make sure the active Elements tool profile matches the payload)::

    .venv/bin/python scripts/flexiv_base_pose_calibrate.py \
        --serial Rizon4s-062841 --tool Flexiv-GN01

    # Non-interactive acknowledgement, known mount yaw/translation:
    .venv/bin/python scripts/flexiv_base_pose_calibrate.py \
        --serial Rizon4s-062837 --tool Flexiv-GN01 --yes \
        --yaw-deg 90 --translation-m 0.22235 0 0

Outputs are ``samples.npz`` (the lossless high-rate trace) and ``report.json``.

SAFETY: this program enables and moves the robot.  Default postures are small
offsets around the starting configuration and are checked against live joint
limits, but joint limits do not prove the swept volume is collision-free.  Use
``--pose-file`` for cell-specific validated postures.  Ctrl-C calls Robot.Stop().
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from dual_flexiv_control.base_pose_calibration import STANDARD_GRAVITY_M_S2
from dual_flexiv_control.base_pose_calibration import angle_between_vectors_deg
from dual_flexiv_control.base_pose_calibration import fit_gravity_vector
from dual_flexiv_control.base_pose_calibration import generate_relative_calibration_poses
from dual_flexiv_control.base_pose_calibration import gravity_to_base_pose


PHASE_CODES = {"motion": 0, "settle": 1, "static": 2, "return": 3}
VECTOR_FIELDS = (
    "q",
    "dq",
    "dtheta",
    "tau",
    "tau_des",
    "tau_ext",
    "tau_interact",
    "ft_sensor_raw",
    "ext_wrench_in_tcp",
    "ext_wrench_in_tcp_raw",
    "ext_wrench_in_world",
    "ext_wrench_in_world_raw",
    "tcp_pose",
    "tcp_vel",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Move a Flexiv through static poses and estimate base tilt from high-rate "
            "joint torque, external torque, and raw TCP wrench."
        )
    )
    parser.add_argument(
        "--serial",
        required=True,
        help="Flexiv serial (required so a motion script cannot silently select an arm)",
    )
    parser.add_argument(
        "--tool",
        default=None,
        help="Elements tool profile to select and verify before modeling/motion",
    )
    parser.add_argument(
        "--allow-flange",
        action="store_true",
        help="allow active tool 'Flange' (normally rejected because a mounted payload must be modeled)",
    )
    parser.add_argument(
        "--pose-file",
        type=Path,
        help=(
            "JSON posture file: {'unit':'deg|rad','relative':bool,'poses':[[7...],...]}; "
            "a bare list means absolute radians"
        ),
    )
    parser.add_argument(
        "--joint-limit-margin-deg",
        type=float,
        default=2.0,
        help="minimum margin from every live RDK joint limit (default: 2 deg)",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=1000.0,
        help="Robot.states() polling rate in every phase [Hz] (default: 1000)",
    )
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=1.5,
        help="settling time after MoveJ reaches each target (default: 1.5)",
    )
    parser.add_argument(
        "--sample-seconds",
        type=float,
        default=2.0,
        help="static fitting window at each posture (default: 2.0)",
    )
    parser.add_argument(
        "--max-static-speed",
        type=float,
        default=0.02,
        help="reject static samples with any |dq| above this value [rad/s] (default: 0.02)",
    )
    parser.add_argument(
        "--velocity-scale",
        type=int,
        default=20,
        help="Flexiv primitive velocity scale, percent in [1,100] (default: 20)",
    )
    parser.add_argument(
        "--move-timeout",
        type=float,
        default=90.0,
        help="timeout for each MoveJ [s] (default: 90)",
    )
    parser.add_argument(
        "--operational-timeout",
        type=float,
        default=30.0,
        help="timeout while enabling the arm [s] (default: 30)",
    )
    parser.add_argument(
        "--yaw-deg",
        type=float,
        default=0.0,
        help="externally known base yaw in the level world; not estimated (default: 0)",
    )
    parser.add_argument(
        "--translation-m",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=(0.0, 0.0, 0.0),
        help="externally known world translation; not estimated (default: 0 0 0)",
    )
    parser.add_argument(
        "--return-start",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="return to the measured starting joint pose after a successful run (default: true)",
    )
    parser.add_argument(
        "--max-condition",
        type=float,
        default=250.0,
        help="maximum acceptable gravity-fit condition number (default: 250)",
    )
    parser.add_argument(
        "--max-source-disagreement-deg",
        type=float,
        default=8.0,
        help="maximum torque-vs-TCP-wrench direction disagreement (default: 8 deg)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="new output directory (default: calibration_runs/<serial>-<UTC timestamp>)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="connect read-only, show active tool and proposed poses, but do not enable or move",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="acknowledge motion non-interactively (workspace clear and E-stop in reach)",
    )
    parser.add_argument("--verbose-rdk", action="store_true")
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    return args


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    positive = {
        "rate": args.rate,
        "sample-seconds": args.sample_seconds,
        "max-static-speed": args.max_static_speed,
        "move-timeout": args.move_timeout,
        "operational-timeout": args.operational_timeout,
        "max-condition": args.max_condition,
        "max-source-disagreement-deg": args.max_source_disagreement_deg,
    }
    for name, value in positive.items():
        if not math.isfinite(value) or value <= 0.0:
            parser.error(f"--{name} must be finite and positive")
    if not math.isfinite(args.settle_seconds) or args.settle_seconds < 0.0:
        parser.error("--settle-seconds must be finite and non-negative")
    if not 1 <= args.velocity_scale <= 100:
        parser.error("--velocity-scale must be in [1, 100]")
    if not math.isfinite(args.joint_limit_margin_deg) or args.joint_limit_margin_deg < 0.0:
        parser.error("--joint-limit-margin-deg must be finite and non-negative")
    if not math.isfinite(args.yaw_deg) or not np.all(np.isfinite(args.translation_m)):
        parser.error("yaw and translation must be finite")


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(_jsonable(value), indent=2, sort_keys=True) + "\n")


def _timestamp_ns(states: Any) -> int:
    value = getattr(states, "timestamp", None)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return int(value[0]) * 1_000_000_000 + int(value[1])
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


class Trace:
    """In-memory high-rate trace with robot-timestamp duplicate suppression."""

    def __init__(self) -> None:
        self.host_monotonic_ns: list[int] = []
        self.robot_timestamp_ns: list[int] = []
        self.phase: list[int] = []
        self.pose_index: list[int] = []
        self.vectors: dict[str, list[np.ndarray]] = {name: [] for name in VECTOR_FIELDS}
        self.poll_attempts = 0
        self.duplicate_states = 0
        self._last_robot_timestamp_ns: int | None = None

    def append(self, states: Any, phase: str, pose_index: int) -> bool:
        self.poll_attempts += 1
        timestamp = _timestamp_ns(states)
        if (
            timestamp > 0
            and self._last_robot_timestamp_ns is not None
            and timestamp == self._last_robot_timestamp_ns
        ):
            self.duplicate_states += 1
            return False
        if timestamp > 0:
            self._last_robot_timestamp_ns = timestamp
        values: dict[str, np.ndarray] = {}
        for name in VECTOR_FIELDS:
            values[name] = np.asarray(getattr(states, name), dtype=np.float64).reshape(-1).copy()
        self.host_monotonic_ns.append(time.monotonic_ns())
        self.robot_timestamp_ns.append(timestamp)
        self.phase.append(PHASE_CODES[phase])
        self.pose_index.append(int(pose_index))
        for name, value in values.items():
            self.vectors[name].append(value)
        return True

    def __len__(self) -> int:
        return len(self.host_monotonic_ns)

    def arrays(self) -> dict[str, np.ndarray]:
        result = {
            "host_monotonic_ns": np.asarray(self.host_monotonic_ns, dtype=np.int64),
            "robot_timestamp_ns": np.asarray(self.robot_timestamp_ns, dtype=np.int64),
            "phase": np.asarray(self.phase, dtype=np.int8),
            "pose_index": np.asarray(self.pose_index, dtype=np.int16),
        }
        for name, values in self.vectors.items():
            if values:
                result[name] = np.vstack(values)
        return result


def _sample_for(
    robot: Any,
    trace: Trace,
    *,
    duration_s: float,
    rate_hz: float,
    phase: str,
    pose_index: int,
) -> None:
    if duration_s <= 0.0:
        return
    period = 1.0 / rate_hz
    deadline = time.monotonic() + duration_s
    next_tick = time.monotonic()
    next_fault_check = next_tick
    while True:
        now = time.monotonic()
        if now >= deadline:
            return
        trace.append(robot.states(), phase, pose_index)
        if now >= next_fault_check:
            if robot.fault():
                raise RuntimeError("robot faulted while sampling")
            next_fault_check = now + 0.05
        next_tick += period
        delay = next_tick - time.monotonic()
        if delay > 0.0:
            time.sleep(delay)
        elif delay < -5.0 * period:
            next_tick = time.monotonic()


def _movej_and_record(
    robot: Any,
    flexivrdk: Any,
    target_q_rad: np.ndarray,
    trace: Trace,
    *,
    pose_index: int,
    phase: str,
    rate_hz: float,
    timeout_s: float,
) -> None:
    robot.ExecutePrimitive(
        "MoveJ",
        {"target": flexivrdk.JPos(np.degrees(target_q_rad).tolist())},
        block_until_started=True,
    )
    period = 1.0 / rate_hz
    deadline = time.monotonic() + timeout_s
    next_tick = time.monotonic()
    next_state_check = next_tick + 0.02
    while True:
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError(f"MoveJ to posture {pose_index} exceeded {timeout_s:g} s")
        trace.append(robot.states(), phase, pose_index)
        if now >= next_state_check:
            if robot.fault():
                raise RuntimeError(f"robot faulted during MoveJ to posture {pose_index}")
            primitive_state = robot.primitive_states()
            if int(primitive_state.get("reachedTarget", 0)) == 1:
                return
            next_state_check = now + 0.02
        next_tick += period
        delay = next_tick - time.monotonic()
        if delay > 0.0:
            time.sleep(delay)
        elif delay < -5.0 * period:
            next_tick = time.monotonic()


def _load_pose_file(
    path: Path,
    start_q: np.ndarray,
    q_min: np.ndarray,
    q_max: np.ndarray,
    margin_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        poses_raw, unit, relative = payload, "rad", False
    elif isinstance(payload, dict):
        poses_raw = payload.get("poses")
        unit = str(payload.get("unit", "rad")).lower()
        relative = bool(payload.get("relative", False))
    else:
        raise ValueError("pose file must contain a list or an object with a 'poses' list")
    if unit not in {"rad", "deg"}:
        raise ValueError("pose-file unit must be 'rad' or 'deg'")
    poses = np.asarray(poses_raw, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != start_q.size or poses.shape[0] < 6:
        raise ValueError(
            f"pose file must contain at least six {start_q.size}-joint postures"
        )
    if not np.all(np.isfinite(poses)):
        raise ValueError("pose-file values must be finite")
    if unit == "deg":
        poses = np.radians(poses)
    if relative:
        poses = poses + start_q[None, :]
    lower, upper = q_min + margin_rad, q_max - margin_rad
    bad = np.argwhere((poses < lower[None, :]) | (poses > upper[None, :]))
    if bad.size:
        pose_idx, joint_idx = (int(v) for v in bad[0])
        raise ValueError(
            f"pose {pose_idx} joint {joint_idx + 1} violates live limit plus margin: "
            f"{math.degrees(poses[pose_idx, joint_idx]):.2f} deg"
        )
    return poses, np.ones(poses.shape[0], dtype=np.float64)


def _show_poses(poses: np.ndarray, scales: np.ndarray) -> None:
    print("\nProposed absolute MoveJ postures [deg]:")
    for index, (pose, scale) in enumerate(zip(np.degrees(poses), scales, strict=True)):
        suffix = "" if scale >= 0.999 else f"  (relative offset scaled to {100 * scale:.1f}%)"
        print(f"  {index:2d}: " + " ".join(f"{value:8.2f}" for value in pose) + suffix)


def _confirm_motion(args: argparse.Namespace) -> None:
    if args.yes:
        return
    if not sys.stdin.isatty():
        raise RuntimeError("motion requires an interactive terminal or explicit --yes")
    print("\nThis will ENABLE and MOVE the robot through every posture above.")
    print("Stop dual-flexiv-control, clear both arms' swept volumes, and keep E-stop in reach.")
    answer = input(f"Type the robot serial {args.serial!r} to continue: ").strip()
    if answer != args.serial:
        raise RuntimeError("motion not confirmed")


def _tool_dict(tool_name: str, params: Any) -> dict[str, Any]:
    return {
        "name": tool_name,
        "mass_kg": float(params.mass),
        "center_of_mass_m": list(params.CoM),
        "inertia_kg_m2": list(params.inertia),
        "tcp_location": list(params.tcp_location),
    }


def _prepare_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = Path("calibration_runs") / f"{args.serial}-{stamp}"
    else:
        output = args.output_dir
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    return output


def _pose_summaries(
    arrays: dict[str, np.ndarray],
    n_poses: int,
    *,
    max_static_speed: float,
    minimum_samples: int,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    summaries: dict[str, list[np.ndarray]] = {
        name: []
        for name in (
            "q",
            "tau",
            "tau_des",
            "tau_ext",
            "tau_interact",
            "ext_wrench_in_world_raw",
            "ext_wrench_in_tcp_raw",
            "ft_sensor_raw",
        )
    }
    stats: list[dict[str, Any]] = []
    for pose_idx in range(n_poses):
        mask = (arrays["phase"] == PHASE_CODES["static"]) & (
            arrays["pose_index"] == pose_idx
        )
        stationary = np.max(np.abs(arrays["dq"]), axis=1) <= max_static_speed
        accepted = mask & stationary
        count = int(np.count_nonzero(accepted))
        total = int(np.count_nonzero(mask))
        if count < minimum_samples:
            raise RuntimeError(
                f"posture {pose_idx} has only {count}/{total} stationary samples; "
                "increase settle time or reduce --rate/minimum speed only after inspection"
            )
        for name in summaries:
            summaries[name].append(np.median(arrays[name][accepted], axis=0))
        times = arrays["host_monotonic_ns"][accepted]
        achieved_rate = (
            (count - 1) * 1e9 / float(times[-1] - times[0])
            if count > 1 and times[-1] > times[0]
            else 0.0
        )
        tau_mad = np.median(
            np.abs(arrays["tau"][accepted] - np.median(arrays["tau"][accepted], axis=0)),
            axis=0,
        )
        stats.append(
            {
                "index": pose_idx,
                "static_samples_total": total,
                "static_samples_accepted": count,
                "achieved_unique_state_rate_hz": achieved_rate,
                "max_abs_dq_rad_s": float(np.max(np.abs(arrays["dq"][accepted]))),
                "tau_mad_nm": tau_mad,
            }
        )
    return {name: np.vstack(values) for name, values in summaries.items()}, stats


def _gravity_maps_and_jacobians(
    flexivrdk: Any, robot: Any, q_poses: np.ndarray
) -> tuple[np.ndarray, np.ndarray, str]:
    unit_models = [
        flexivrdk.Model(robot, np.eye(3, dtype=np.float64)[axis]) for axis in range(3)
    ]
    links = unit_models[0].link_names()
    tcp_link = "tool" if "tool" in links else "flange"
    n_poses, dof = q_poses.shape
    gravity_maps = np.empty((n_poses, dof, 3), dtype=np.float64)
    jacobians = np.empty((n_poses, 6, dof), dtype=np.float64)
    zero_velocity = np.zeros(dof, dtype=np.float64)
    for pose_idx, q in enumerate(q_poses):
        for axis, model in enumerate(unit_models):
            model.Update(q.tolist(), zero_velocity.tolist())
            gravity_maps[pose_idx, :, axis] = np.asarray(model.g()).reshape(-1)
        jacobians[pose_idx] = np.asarray(unit_models[0].J(tcp_link), dtype=np.float64)
    return gravity_maps, jacobians, tcp_link


def _tcp_wrench_gravity_maps(
    gravity_maps: np.ndarray, jacobians: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    wrench_maps = np.empty((gravity_maps.shape[0], 6, 3), dtype=np.float64)
    jacobian_conditions = np.empty(gravity_maps.shape[0], dtype=np.float64)
    for pose_idx, (gravity_map, jacobian) in enumerate(
        zip(gravity_maps, jacobians, strict=True)
    ):
        # tau_ext = J.T @ wrench.  Solve all three gravity columns together.
        wrench_maps[pose_idx] = np.linalg.lstsq(
            jacobian.T, gravity_map, rcond=1e-7
        )[0]
        singular_values = np.linalg.svd(jacobian, compute_uv=False)
        jacobian_conditions[pose_idx] = (
            singular_values[0] / singular_values[-1]
            if singular_values[-1] > 1e-9
            else math.inf
        )
    return wrench_maps, jacobian_conditions


def _fit_dict(fit: Any, units: str) -> dict[str, Any]:
    return {
        "gravity_base_m_s2": fit.gravity,
        "gravity_magnitude_m_s2": float(np.linalg.norm(fit.gravity)),
        "channel_bias": fit.channel_bias,
        "channel_units": units,
        "residual_rms": fit.rms,
        "residual_max_abs": fit.max_abs,
        "condition_number": fit.condition_number,
        "rank": fit.rank,
        "robust_iterations": fit.iterations,
    }


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-9:
        raise ValueError("gravity estimator returned a zero vector")
    return vector / norm


def _build_report(
    args: argparse.Namespace,
    robot_info: Any,
    tool_info: dict[str, Any],
    targets: np.ndarray,
    summaries: dict[str, np.ndarray],
    pose_stats: list[dict[str, Any]],
    trace: Trace,
    flexivrdk: Any,
    robot: Any,
) -> tuple[dict[str, Any], bool]:
    gravity_maps, jacobians, tcp_link = _gravity_maps_and_jacobians(
        flexivrdk, robot, summaries["q"]
    )
    wrench_maps, jacobian_conditions = _tcp_wrench_gravity_maps(
        gravity_maps, jacobians
    )

    nonlinear_load = summaries["tau"] - summaries["tau_des"]
    physical_fit = fit_gravity_vector(gravity_maps, nonlinear_load)
    internal_fit = fit_gravity_vector(
        gravity_maps, nonlinear_load - summaries["tau_ext"]
    )
    external_torque_fit = fit_gravity_vector(gravity_maps, summaries["tau_ext"])
    tcp_wrench_fit = fit_gravity_vector(
        wrench_maps,
        summaries["ext_wrench_in_world_raw"],
        channel_scales=np.array([10.0, 10.0, 10.0, 1.0, 1.0, 1.0]),
    )

    gravity_external_torque_route = internal_fit.gravity + external_torque_fit.gravity
    gravity_tcp_wrench_route = internal_fit.gravity + tcp_wrench_fit.gravity
    torque_wrench_disagreement = angle_between_vectors_deg(
        physical_fit.gravity, gravity_tcp_wrench_route
    )
    torque_external_disagreement = angle_between_vectors_deg(
        physical_fit.gravity, gravity_external_torque_route
    )

    # Equal-angle fusion keeps the direct generalized-torque estimate and the
    # independent TCP-wrench route visible.  Magnitude is fixed to standard g:
    # this experiment estimates orientation; fitted magnitude is a quality metric.
    direction_sum = _unit(physical_fit.gravity) + _unit(gravity_tcp_wrench_route)
    if np.linalg.norm(direction_sum) < 1e-6:
        recommended_gravity = STANDARD_GRAVITY_M_S2 * _unit(physical_fit.gravity)
    else:
        recommended_gravity = STANDARD_GRAVITY_M_S2 * _unit(direction_sum)
    pose = gravity_to_base_pose(
        recommended_gravity,
        yaw_rad=math.radians(args.yaw_deg),
        translation_world_m=np.asarray(args.translation_m, dtype=np.float64),
    )

    internal_alignment_error = angle_between_vectors_deg(
        internal_fit.gravity, recommended_gravity
    )
    modeled_tcp_residuals = []
    for pose_idx, jacobian in enumerate(jacobians):
        torque_residual = (
            nonlinear_load[pose_idx]
            - gravity_maps[pose_idx] @ recommended_gravity
            - physical_fit.channel_bias
        )
        modeled_tcp_residuals.append(
            np.linalg.lstsq(jacobian.T, torque_residual, rcond=1e-7)[0]
        )
    modeled_tcp_residuals = np.vstack(modeled_tcp_residuals)
    measured_wrench = summaries["ext_wrench_in_world_raw"]
    wrench_implied_interaction_torque = np.einsum(
        "pdc,pc->pd", np.transpose(jacobians, (0, 2, 1)), measured_wrench
    )
    interaction_torque_consistency_rms = float(
        np.sqrt(
            np.mean(
                (summaries["tau_interact"] - wrench_implied_interaction_torque) ** 2
            )
        )
    )

    failures: list[str] = []
    warnings: list[str] = []
    physical_magnitude = float(np.linalg.norm(physical_fit.gravity))
    if not 7.0 <= physical_magnitude <= 12.0:
        failures.append(
            f"physical gravity magnitude {physical_magnitude:.3f} m/s^2 is implausible"
        )
    if physical_fit.condition_number > args.max_condition:
        failures.append(
            f"joint-torque gravity condition {physical_fit.condition_number:.1f} exceeds "
            f"{args.max_condition:g}"
        )
    if tcp_wrench_fit.condition_number > args.max_condition:
        failures.append(
            f"TCP-wrench gravity condition {tcp_wrench_fit.condition_number:.1f} exceeds "
            f"{args.max_condition:g}"
        )
    if torque_wrench_disagreement > args.max_source_disagreement_deg:
        failures.append(
            f"torque/TCP-wrench estimates disagree by {torque_wrench_disagreement:.2f} deg"
        )
    if float(np.max(jacobian_conditions)) > 1_000.0:
        warnings.append("at least one calibration posture is close to a TCP singularity")
    force_norm_rms = float(np.sqrt(np.mean(np.sum(measured_wrench[:, :3] ** 2, axis=1))))
    moment_norm_rms = float(np.sqrt(np.mean(np.sum(measured_wrench[:, 3:] ** 2, axis=1))))
    if force_norm_rms > 20.0 or moment_norm_rms > 3.0:
        warnings.append(
            "large built-in external wrench was present; inspect the trace for contact or an "
            "incorrect payload profile"
        )
    if interaction_torque_consistency_rms > 2.0:
        warnings.append(
            "RDK tau_interact and J.T times raw world wrench differ by more than 2 Nm RMS; "
            "inspect TCP/tool configuration and wrench sign/frame assumptions"
        )

    postures = []
    for index, stats in enumerate(pose_stats):
        postures.append(
            {
                **stats,
                "target_q_rad": targets[index],
                "measured_q_rad": summaries["q"][index],
                "median_tau_nm": summaries["tau"][index],
                "median_tau_des_excluding_dynamics_nm": summaries["tau_des"][index],
                "median_tau_ext_nm": summaries["tau_ext"][index],
                "median_tau_interact_nm": summaries["tau_interact"][index],
                "median_ext_wrench_world_raw_n_nm": measured_wrench[index],
                "jacobian_condition": jacobian_conditions[index],
            }
        )

    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "robot": {
            "requested_serial": args.serial,
            "reported_serial": robot_info.serial_num,
            "model": robot_info.model_name,
            "software_version": robot_info.software_ver,
            "rdk_version": getattr(flexivrdk, "__version__", "unknown"),
            "dof": int(robot_info.DoF),
            "has_ft_sensor": bool(robot_info.has_FT_sensor),
        },
        "tool": tool_info,
        "observability": {
            "estimated": ["base roll", "base pitch"],
            "not_observable_from_gravity": ["base yaw", "base translation"],
            "yaw_source": "--yaw-deg (caller supplied)",
            "translation_source": "--translation-m (caller supplied)",
            "rotation_convention": "R_world_from_base; ZYX Euler; quaternion labels explicit",
        },
        "recommended": {
            "method": (
                "equal-angle fusion of (tau - tau_des) gravity and internal-model-plus-"
                "raw-TCP-wrench directions; magnitude normalized to standard gravity"
            ),
            "gravity_in_base_m_s2": recommended_gravity,
            "base_pose_world_from_base": {
                "translation_m": pose.translation_world_m,
                "roll_pitch_yaw_rad": [pose.roll_rad, pose.pitch_rad, pose.yaw_rad],
                "roll_pitch_yaw_deg": np.degrees(
                    [pose.roll_rad, pose.pitch_rad, pose.yaw_rad]
                ),
                "quaternion_wxyz": pose.quaternion_wxyz,
                "quaternion_xyzw": pose.quaternion_xyzw,
                "rotation_matrix": pose.rotation_world_from_base,
                "pose_xyz_qwqxqyqz": np.concatenate(
                    [pose.translation_world_m, pose.quaternion_wxyz]
                ),
                "pose_xyz_qxqyqzqw": np.concatenate(
                    [pose.translation_world_m, pose.quaternion_xyzw]
                ),
            },
        },
        "estimators": {
            "physical_from_tau_minus_tau_des": _fit_dict(physical_fit, "Nm"),
            "internal_compensation_equivalent": _fit_dict(internal_fit, "Nm"),
            "external_joint_torque_delta": _fit_dict(external_torque_fit, "Nm"),
            "raw_tcp_wrench_delta": _fit_dict(tcp_wrench_fit, "N,Nm"),
            "gravity_from_internal_plus_external_torque_m_s2": (
                gravity_external_torque_route
            ),
            "gravity_from_internal_plus_tcp_wrench_m_s2": gravity_tcp_wrench_route,
            "physical_vs_external_torque_route_deg": torque_external_disagreement,
            "physical_vs_tcp_wrench_route_deg": torque_wrench_disagreement,
            "internal_compensation_alignment_error_deg": internal_alignment_error,
        },
        "wrench_diagnostics": {
            "model_residual_tcp_wrench_per_pose_n_nm": modeled_tcp_residuals,
            "model_residual_force_component_rms_n": float(
                np.sqrt(np.mean(modeled_tcp_residuals[:, :3] ** 2))
            ),
            "model_residual_moment_component_rms_nm": float(
                np.sqrt(np.mean(modeled_tcp_residuals[:, 3:] ** 2))
            ),
            "rdk_raw_external_force_vector_norm_rms_n": force_norm_rms,
            "rdk_raw_external_moment_vector_norm_rms_nm": moment_norm_rms,
            "tau_interact_vs_jacobian_transpose_wrench_rms_nm": (
                interaction_torque_consistency_rms
            ),
            "tcp_model_link": tcp_link,
        },
        "acquisition": {
            "requested_poll_rate_hz": args.rate,
            "settle_seconds": args.settle_seconds,
            "sample_seconds": args.sample_seconds,
            "max_static_speed_rad_s": args.max_static_speed,
            "primitive_velocity_scale_percent": args.velocity_scale,
            "unique_states_recorded": len(trace),
            "poll_attempts": trace.poll_attempts,
            "duplicate_robot_timestamps_suppressed": trace.duplicate_states,
            "phase_codes": PHASE_CODES,
            "fit_uses_phase": "static only",
        },
        "postures": postures,
        "quality": {
            "passed": not failures,
            "failures": failures,
            "warnings": warnings,
        },
    }
    return report, not failures


def _save_trace(path: Path, trace: Trace) -> None:
    if len(trace):
        np.savez_compressed(path, **trace.arrays())


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import flexivrdk

    robot = None
    trace = Trace()
    output_dir: Path | None = None
    completed = False
    robot_claimed = False
    try:
        print(f"[base-cal] connecting to {args.serial} ...")
        robot = flexivrdk.Robot(args.serial, verbose=args.verbose_rdk)
        info = robot.info()
        if int(info.DoF_e) != 0 or int(info.DoF) != int(info.DoF_m):
            raise RuntimeError(
                "this calibration currently requires a single arm with no external axes"
            )
        states = robot.states()
        start_q = np.asarray(states.q, dtype=np.float64).reshape(-1)
        q_min = np.asarray(info.q_min, dtype=np.float64).reshape(-1)
        q_max = np.asarray(info.q_max, dtype=np.float64).reshape(-1)
        if start_q.size != int(info.DoF) or q_min.shape != start_q.shape or q_max.shape != start_q.shape:
            raise RuntimeError("RDK returned inconsistent joint-state/limit dimensions")

        tool = flexivrdk.Tool(robot)
        reported_active_tool = tool.name()
        selected_tool = args.tool or reported_active_tool
        if args.tool and args.tool != reported_active_tool:
            if not tool.exist(args.tool):
                raise RuntimeError(
                    f"requested tool {args.tool!r} does not exist; available: {tool.list()}"
                )
            print(
                f"[base-cal] active tool {reported_active_tool!r}; "
                f"will switch to {selected_tool!r} after motion confirmation"
            )
        elif args.tool:
            print(f"[base-cal] requested tool {reported_active_tool!r} is already active")
        if not args.dry_run and robot.mode() != flexivrdk.Mode.IDLE:
            raise RuntimeError(
                f"robot is already in {robot.mode()}; stop its existing controller and "
                "leave it in IDLE before running calibration"
            )
        if selected_tool.lower() == "flange" and not args.allow_flange:
            raise RuntimeError(
                "selected tool is 'Flange'. If anything is mounted, select its calibrated "
                "Elements tool profile with --tool; otherwise explicitly pass --allow-flange"
            )
        params = tool.params(selected_tool)
        tool_info = _tool_dict(selected_tool, params)
        tool_values = np.asarray(
            [params.mass, *params.CoM, *params.inertia, *params.tcp_location], dtype=np.float64
        )
        if not np.all(np.isfinite(tool_values)) or params.mass < 0.0:
            raise RuntimeError(f"selected tool {selected_tool!r} has invalid parameters")
        print(
            f"[base-cal] robot={info.model_name} software={info.software_ver} "
            f"FT_sensor={info.has_FT_sensor} tool={selected_tool!r} mass={params.mass:.4f} kg"
        )
        print(
            "[base-cal] current raw world wrench [N,Nm]:",
            np.array2string(np.asarray(states.ext_wrench_in_world_raw), precision=3),
        )

        margin_rad = math.radians(args.joint_limit_margin_deg)
        if args.pose_file:
            poses, scales = _load_pose_file(
                args.pose_file, start_q, q_min, q_max, margin_rad
            )
        else:
            poses, scales = generate_relative_calibration_poses(
                start_q, q_min, q_max, margin_rad=margin_rad
            )
        _show_poses(poses, scales)
        if args.dry_run:
            print("\n[base-cal] dry run complete: robot was not enabled and no setting was changed")
            return 0

        _confirm_motion(args)
        output_dir = _prepare_output_dir(args)
        print(f"[base-cal] output: {output_dir}")
        if selected_tool != reported_active_tool:
            print(
                f"[base-cal] switching active tool {reported_active_tool!r} -> "
                f"{selected_tool!r}"
            )
            tool.Switch(selected_tool)
            if tool.name() != selected_tool:
                raise RuntimeError(
                    f"tool switch verification failed: robot reports {tool.name()!r}"
                )
        robot_claimed = True

        if robot.fault():
            print("[base-cal] clearing existing robot fault")
            if not robot.ClearFault():
                raise RuntimeError("robot fault could not be cleared")
        if not robot.estop_released():
            raise RuntimeError("E-stop is pressed")
        print("[base-cal] enabling robot ...")
        robot.Enable()
        enable_deadline = time.monotonic() + args.operational_timeout
        while not robot.operational():
            if time.monotonic() >= enable_deadline:
                raise TimeoutError("robot did not become operational before timeout")
            time.sleep(0.02)

        robot.SwitchMode(flexivrdk.Mode.NRT_PRIMITIVE_EXECUTION)
        robot.SetVelocityScale(args.velocity_scale)
        for pose_idx, target in enumerate(poses):
            print(f"[base-cal] posture {pose_idx + 1}/{len(poses)}: moving ...", flush=True)
            _movej_and_record(
                robot,
                flexivrdk,
                target,
                trace,
                pose_index=pose_idx,
                phase="motion",
                rate_hz=args.rate,
                timeout_s=args.move_timeout,
            )
            _sample_for(
                robot,
                trace,
                duration_s=args.settle_seconds,
                rate_hz=args.rate,
                phase="settle",
                pose_index=pose_idx,
            )
            print(f"[base-cal] posture {pose_idx + 1}/{len(poses)}: sampling ...", flush=True)
            _sample_for(
                robot,
                trace,
                duration_s=args.sample_seconds,
                rate_hz=args.rate,
                phase="static",
                pose_index=pose_idx,
            )

        if args.return_start:
            print("[base-cal] returning to the measured starting pose ...", flush=True)
            _movej_and_record(
                robot,
                flexivrdk,
                start_q,
                trace,
                pose_index=-1,
                phase="return",
                rate_hz=args.rate,
                timeout_s=args.move_timeout,
            )

        arrays = trace.arrays()
        minimum_samples = max(20, int(args.rate * args.sample_seconds * 0.10))
        summaries, pose_stats = _pose_summaries(
            arrays,
            len(poses),
            max_static_speed=args.max_static_speed,
            minimum_samples=minimum_samples,
        )
        report, quality_passed = _build_report(
            args,
            info,
            tool_info,
            poses,
            summaries,
            pose_stats,
            trace,
            flexivrdk,
            robot,
        )
        _save_trace(output_dir / "samples.npz", trace)
        _write_json(output_dir / "report.json", report)
        completed = True

        rpy_deg = report["recommended"]["base_pose_world_from_base"][
            "roll_pitch_yaw_deg"
        ]
        gravity = report["recommended"]["gravity_in_base_m_s2"]
        print(
            "\n[base-cal] recommended gravity in base [m/s^2]: "
            + " ".join(f"{v:+.6f}" for v in gravity)
        )
        print(
            "[base-cal] base RPY world<-base [deg]: "
            + " ".join(f"{v:+.6f}" for v in rpy_deg)
        )
        print(
            "[base-cal] internal compensation alignment error: "
            f"{report['estimators']['internal_compensation_alignment_error_deg']:.4f} deg"
        )
        print(
            "[base-cal] joint-torque vs raw-TCP-wrench disagreement: "
            f"{report['estimators']['physical_vs_tcp_wrench_route_deg']:.4f} deg"
        )
        print(f"[base-cal] saved {output_dir / 'samples.npz'}")
        print(f"[base-cal] saved {output_dir / 'report.json'}")
        if not quality_passed:
            print("[base-cal] QUALITY FAILED:", file=sys.stderr)
            for failure in report["quality"]["failures"]:
                print(f"  - {failure}", file=sys.stderr)
            return 2
        print("[base-cal] quality checks passed")
        return 0
    except KeyboardInterrupt:
        print("\n[base-cal] interrupted; stopping robot", file=sys.stderr)
        if output_dir is not None:
            _save_trace(output_dir / "samples.partial.npz", trace)
            _write_json(
                output_dir / "failure.json",
                {"status": "interrupted", "unique_states_recorded": len(trace)},
            )
        return 130
    except Exception as exc:  # noqa: BLE001 - standalone diagnostic must save partial trace
        print(f"[base-cal] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        if output_dir is not None:
            _save_trace(output_dir / "samples.partial.npz", trace)
            _write_json(
                output_dir / "failure.json",
                {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "unique_states_recorded": len(trace),
                },
            )
        return 1
    finally:
        if robot is not None and robot_claimed:
            try:
                robot.Stop()
            except Exception as stop_exc:  # noqa: BLE001
                if completed:
                    print(f"[base-cal] warning: Robot.Stop() failed: {stop_exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
