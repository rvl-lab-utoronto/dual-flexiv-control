#!/usr/bin/env python3
"""Estimate a Flexiv tool's mass and centre of mass from the raw wrist F/T sensor.

The arm tilts and rolls the tool through a set of wrist postures (joints 5-7
only by default, so the arm body stays where it is).  At each posture the raw
sensor reading ``ft_sensor_raw`` and the flange orientation are sampled while
static, and one fit separates

* the payload's weight, which stays fixed in the world -> mass and the direction
  of gravity in the robot's world frame, and its lever arm -> centre of mass;
* the sensor's own zero offset, which turns with the sensor.

The raw reading does not depend on the active tool profile, so the profile stays
selected while measuring.  ``ext_wrench_in_world`` is recorded alongside to
recover the weight the controller is removing today, for comparison.

By default nothing on the robot is changed: the result is printed and written to
``report.json`` next to ``samples.npz`` (the lossless trace).  To supply the
values to the controller::

    # Measure only (stop dual-flexiv-control first; clear the tool's swept volume):
    .venv/bin/python scripts/flexiv_payload_calibrate.py --serial Rizon4s-062837

    # Measure, then overwrite the selected tool profile's mass and centre of mass:
    .venv/bin/python scripts/flexiv_payload_calibrate.py --serial Rizon4s-062837 --apply

    # ... and then tare the sensor with the RDK's ZeroFTSensor (hands off):
    .venv/bin/python scripts/flexiv_payload_calibrate.py --serial Rizon4s-062837 \
        --apply --zero-ft-sensor

    # Or store the result as a new profile and leave the original alone:
    .venv/bin/python scripts/flexiv_payload_calibrate.py --serial Rizon4s-062837 \
        --apply-as Flexiv-GN01-cal

    # Recompute the report of an earlier run, no robot needed:
    .venv/bin/python scripts/flexiv_payload_calibrate.py --refit calibration_runs/<run>

``--apply`` updates the profile and then selects another tool and comes back,
because the controller only loads a profile's values when the tool is selected.
It confirms the rest force moved by the weight of the mass change and exits with
status 3, without zeroing, if it did not.

Inertia cannot be identified from static postures and the TCP is geometry, so
both are carried over from the existing profile.  ``Tool.CalibratePayloadParams``
is the RDK's own routine for the same quantities and makes a useful cross-check.

SAFETY: this program enables and moves the robot.  The default postures move
only the wrist, but the tool tip still swings through roughly 0.35 m; joint
limits do not prove that volume is collision-free (mind the wrist camera and
cables).  Use ``--dry-run`` to see the postures first and ``--pose-file`` for
cell-specific ones.  Nothing may touch the tool while it measures.  Ctrl-C calls
Robot.Stop().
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
from dual_flexiv_control.payload_calibration import fit_payload
from dual_flexiv_control.payload_calibration import fit_weight_vector
from dual_flexiv_control.payload_calibration import generate_wrist_calibration_poses
from dual_flexiv_control.payload_calibration import payload_uncertainty
from dual_flexiv_control.payload_calibration import quaternion_wxyz_to_rotation

# The motion, sampling and pose-file helpers are shared with the base-pose
# calibration script that sits next to this one.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import flexiv_base_pose_calibrate as base  # noqa: E402

PHASE_CODES = base.PHASE_CODES
VECTOR_FIELDS = (
    "q",
    "dq",
    "ft_sensor_raw",
    "flange_pose",
    "tcp_pose",
    "ext_wrench_in_tcp",
    "ext_wrench_in_world",
    "tau_ext",
)
TAG = "[payload-cal]"
# After re-selecting a tool, wait this long before reading the rest force again.
ACTIVATION_SETTLE_S = 1.5
# A mass change whose weight is below this cannot be confirmed from the rest force.
MIN_CHECKABLE_SHIFT_N = 0.5


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Tilt a Flexiv tool through static wrist postures and estimate its mass, "
            "centre of mass and the F/T sensor's zero offset from the raw sensor reading."
        )
    )
    parser.add_argument("--serial", help="Flexiv serial (required unless --refit)")
    parser.add_argument(
        "--tool",
        default=None,
        help="tool profile to select, compare against and (with --apply) update; "
        "default: the active one",
    )
    parser.add_argument(
        "--refit",
        type=Path,
        metavar="RUN_DIR",
        help="recompute from RUN_DIR/samples.npz into RUN_DIR/refit.json; no robot",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="after a passing fit, Tool.Update() the selected profile's mass and CoM",
    )
    parser.add_argument(
        "--apply-as",
        metavar="NAME",
        help="after a passing fit, Tool.Add() the result as a new profile NAME",
    )
    parser.add_argument(
        "--zero-ft-sensor",
        action="store_true",
        help="with --apply: afterwards run the RDK ZeroFTSensor primitive (hands off)",
    )
    parser.add_argument(
        "--pose-file",
        type=Path,
        help="JSON posture file, same format as flexiv_base_pose_calibrate.py",
    )
    parser.add_argument("--joint-limit-margin-deg", type=float, default=2.0)
    parser.add_argument("--rate", type=float, default=200.0, help="polling rate [Hz]")
    parser.add_argument("--settle-seconds", type=float, default=1.5)
    parser.add_argument("--sample-seconds", type=float, default=2.0)
    parser.add_argument("--max-static-speed", type=float, default=0.02, help="[rad/s]")
    parser.add_argument("--velocity-scale", type=int, default=20, help="percent, 1-100")
    parser.add_argument("--move-timeout", type=float, default=90.0, help="per MoveJ [s]")
    parser.add_argument("--operational-timeout", type=float, default=30.0)
    parser.add_argument(
        "--return-start", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--min-tilt-span-deg",
        type=float,
        default=45.0,
        help="fail unless gravity swings at least this far in the sensor frame (default 45)",
    )
    parser.add_argument(
        "--max-condition",
        type=float,
        default=10.0,
        help="fail above this condition number of either fit (default 10)",
    )
    parser.add_argument(
        "--max-force-rms", type=float, default=0.75, help="fail above this residual [N]"
    )
    parser.add_argument(
        "--max-moment-rms", type=float, default=0.08, help="fail above this residual [Nm]"
    )
    parser.add_argument(
        "--max-mass-error-kg",
        type=float,
        default=0.03,
        help="fail above this leave-one-posture-out standard error of the mass (default 0.03)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="new output directory (default: calibration_runs/payload-<serial>-<UTC time>)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="connect, show the active tool and proposed postures; do not enable or move",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="acknowledge motion (and --apply) non-interactively",
    )
    parser.add_argument("--verbose-rdk", action="store_true")
    args = parser.parse_args(argv)

    if args.refit is None and not args.serial:
        parser.error("--serial is required (or use --refit RUN_DIR)")
    if args.apply and args.apply_as:
        parser.error("--apply and --apply-as are mutually exclusive")
    if args.zero_ft_sensor and not args.apply:
        parser.error(
            "--zero-ft-sensor needs --apply: taring with a wrong payload active only "
            "hides the error at one orientation"
        )
    if args.refit is not None and (args.apply or args.apply_as or args.dry_run):
        parser.error("--refit only recomputes a report; it cannot apply or dry-run")
    positive = {
        "rate": args.rate,
        "sample-seconds": args.sample_seconds,
        "max-static-speed": args.max_static_speed,
        "move-timeout": args.move_timeout,
        "operational-timeout": args.operational_timeout,
        "min-tilt-span-deg": args.min_tilt_span_deg,
        "max-condition": args.max_condition,
        "max-force-rms": args.max_force_rms,
        "max-moment-rms": args.max_moment_rms,
        "max-mass-error-kg": args.max_mass_error_kg,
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
    return args


class Trace:
    """In-memory trace of the fields this calibration needs (see base.Trace)."""

    def __init__(self) -> None:
        self.host_monotonic_ns: list[int] = []
        self.phase: list[int] = []
        self.pose_index: list[int] = []
        self.vectors: dict[str, list[np.ndarray]] = {name: [] for name in VECTOR_FIELDS}
        self.poll_attempts = 0
        self.duplicate_states = 0
        self._last_robot_timestamp_ns: int | None = None

    def append(self, states: Any, phase: str, pose_index: int) -> bool:
        self.poll_attempts += 1
        timestamp = base._timestamp_ns(states)
        if timestamp > 0 and timestamp == self._last_robot_timestamp_ns:
            self.duplicate_states += 1
            return False
        if timestamp > 0:
            self._last_robot_timestamp_ns = timestamp
        values = {
            name: np.asarray(getattr(states, name), dtype=np.float64).reshape(-1).copy()
            for name in VECTOR_FIELDS
        }
        self.host_monotonic_ns.append(time.monotonic_ns())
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
            "phase": np.asarray(self.phase, dtype=np.int8),
            "pose_index": np.asarray(self.pose_index, dtype=np.int16),
        }
        for name, values in self.vectors.items():
            if values:
                result[name] = np.vstack(values)
        return result


def _static_summaries(
    arrays: dict[str, np.ndarray], *, max_static_speed: float, minimum_samples: int
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Median of every fitted field over each posture's stationary static window."""
    fields = ("q", "ft_sensor_raw", "flange_pose", "ext_wrench_in_world")
    static = arrays["phase"] == PHASE_CODES["static"]
    n_poses = int(arrays["pose_index"][static].max()) + 1 if np.any(static) else 0
    if n_poses < 4:
        raise RuntimeError(f"only {n_poses} postures were sampled; at least four are needed")
    stationary = np.max(np.abs(arrays["dq"]), axis=1) <= max_static_speed
    summaries: dict[str, list[np.ndarray]] = {name: [] for name in fields}
    stats: list[dict[str, Any]] = []
    for pose_idx in range(n_poses):
        window = static & (arrays["pose_index"] == pose_idx)
        accepted = window & stationary
        count, total = int(np.count_nonzero(accepted)), int(np.count_nonzero(window))
        if count < minimum_samples:
            raise RuntimeError(
                f"posture {pose_idx} has only {count}/{total} stationary samples; "
                "increase --settle-seconds or --sample-seconds"
            )
        for name in fields:
            summaries[name].append(np.median(arrays[name][accepted], axis=0))
        raw = arrays["ft_sensor_raw"][accepted]
        stats.append(
            {
                "index": pose_idx,
                "static_samples_accepted": count,
                "static_samples_total": total,
                # Scatter within the window: a touch or a swinging cable shows here.
                "force_std_n": float(np.max(np.std(raw[:, :3], axis=0))),
                "moment_std_nm": float(np.max(np.std(raw[:, 3:], axis=0))),
            }
        )
    return {name: np.vstack(values) for name, values in summaries.items()}, stats


def _analyse(
    arrays: dict[str, np.ndarray],
    args: argparse.Namespace,
    previous_tool: dict[str, Any] | None,
) -> dict[str, Any]:
    """Fit the payload from a recorded trace and judge whether it can be trusted."""
    minimum_samples = max(20, int(args.rate * args.sample_seconds * 0.10))
    summaries, pose_stats = _static_summaries(
        arrays, max_static_speed=args.max_static_speed, minimum_samples=minimum_samples
    )
    rotations = np.stack(
        [quaternion_wxyz_to_rotation(pose[3:7]) for pose in summaries["flange_pose"]]
    )
    raw = summaries["ft_sensor_raw"]
    fit = fit_payload(rotations, raw)
    uncertainty = payload_uncertainty(rotations, raw)

    # Weight the controller removes today: raw minus its "external" force, both
    # taken into the flange frame.  Any constant left over is its stored zero.
    external_flange = np.einsum(
        "pji,pj->pi", rotations, summaries["ext_wrench_in_world"][:, :3]
    )
    removed = fit_weight_vector(rotations, raw[:, :3] - external_flange)
    removed_norm = float(np.linalg.norm(removed.gravity))
    controller: dict[str, Any] = {
        "removed_weight_world_n": removed.gravity,
        "removed_mass_kg": removed_norm / STANDARD_GRAVITY_M_S2,
        "stored_zero_offset_n": removed.channel_bias,
        "fit_rms_n": removed.rms,
        "rest_force_now_n": np.linalg.norm(
            summaries["ext_wrench_in_world"][:, :3], axis=1
        ),
    }
    if removed_norm > 1e-6:
        controller["removed_direction_world"] = removed.gravity / removed_norm
        controller["direction_vs_fit_deg"] = angle_between_vectors_deg(
            removed.gravity, fit.weight_world_n
        )

    force_residual = np.linalg.norm(fit.force_residuals_n, axis=1)
    moment_residual = np.linalg.norm(fit.moment_residuals_nm, axis=1)
    postures = []
    for stat, q, f_res, m_res in zip(
        pose_stats, summaries["q"], force_residual, moment_residual, strict=True
    ):
        postures.append(
            {**stat, "q_deg": np.degrees(q), "force_residual_n": f_res, "moment_residual_nm": m_res}
        )

    failures: list[str] = []
    warnings: list[str] = []
    if fit.tilt_span_deg < args.min_tilt_span_deg:
        failures.append(
            f"gravity swings only {fit.tilt_span_deg:.0f} deg in the sensor frame "
            f"(< {args.min_tilt_span_deg:g}); the postures do not tilt the tool enough"
        )
    worst_condition = max(fit.force_condition, fit.moment_condition)
    if worst_condition > args.max_condition:
        failures.append(
            f"fit condition number {worst_condition:.1f} exceeds {args.max_condition:g}"
        )
    if fit.force_rms_n > args.max_force_rms:
        failures.append(
            f"force residual {fit.force_rms_n:.2f} N rms exceeds {args.max_force_rms:g} N: "
            "something other than weight and a constant offset acts on the tool "
            "(contact, cable drag?)"
        )
    if fit.moment_rms_nm > args.max_moment_rms:
        failures.append(
            f"moment residual {fit.moment_rms_nm:.3f} Nm rms exceeds {args.max_moment_rms:g} Nm"
        )
    if uncertainty.mass_kg > args.max_mass_error_kg:
        failures.append(
            f"mass is only known to +-{uncertainty.mass_kg:.3f} kg "
            f"(limit {args.max_mass_error_kg:g}); postures disagree with each other"
        )
    for posture in postures:
        if posture["force_residual_n"] > max(0.5, 3.0 * fit.force_rms_n):
            warnings.append(
                f"posture {posture['index']} is off by {posture['force_residual_n']:.2f} N; "
                "was the tool touched there?"
            )
    if controller.get("direction_vs_fit_deg", 0.0) > 1.5:
        warnings.append(
            "measured gravity direction differs from the one the controller compensates "
            f"by {controller['direction_vs_fit_deg']:.2f} deg (+-"
            f"{uncertainty.gravity_direction_deg:.2f}); check the base mounting angle"
        )

    proposed = None
    if previous_tool is not None:
        proposed = {
            "name": previous_tool["name"],
            "mass_kg": fit.mass_kg,
            "center_of_mass_m": fit.center_of_mass_flange_m,
            # Not identifiable from static postures / not a payload property.
            "inertia_kg_m2": previous_tool["inertia_kg_m2"],
            "tcp_location": previous_tool["tcp_location"],
        }
    return {
        "schema": "dfc.payload_calibration.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "previous_tool": previous_tool,
        "proposed_tool": proposed,
        "fit": {
            "mass_kg": fit.mass_kg,
            "center_of_mass_flange_m": fit.center_of_mass_flange_m,
            "weight_world_n": fit.weight_world_n,
            "gravity_direction_world": fit.gravity_direction_world,
            "force_offset_n": fit.force_offset_n,
            "moment_offset_nm": fit.moment_offset_nm,
            "force_rms_n": fit.force_rms_n,
            "moment_rms_nm": fit.moment_rms_nm,
            "force_condition": fit.force_condition,
            "moment_condition": fit.moment_condition,
            "tilt_span_deg": fit.tilt_span_deg,
            "gravity_m_s2": STANDARD_GRAVITY_M_S2,
        },
        "uncertainty": {
            "method": "leave-one-posture-out jackknife standard error",
            "mass_kg": uncertainty.mass_kg,
            "center_of_mass_flange_m": uncertainty.center_of_mass_flange_m,
            "gravity_direction_deg": uncertainty.gravity_direction_deg,
        },
        "controller": controller,
        "postures": postures,
        "acquisition": {
            "requested_poll_rate_hz": args.rate,
            "settle_seconds": args.settle_seconds,
            "sample_seconds": args.sample_seconds,
            "max_static_speed_rad_s": args.max_static_speed,
            "phase_codes": PHASE_CODES,
            "fit_uses_phase": "static only",
        },
        "quality": {"passed": not failures, "failures": failures, "warnings": warnings},
        "applied": None,
        "zeroed": None,
    }


def _print_summary(report: dict[str, Any]) -> None:
    fit, unc, ctl = report["fit"], report["uncertainty"], report["controller"]
    com, com_err = np.asarray(fit["center_of_mass_flange_m"]), np.asarray(
        unc["center_of_mass_flange_m"]
    )
    print(f"\n{TAG} measured mass      : {fit['mass_kg']:.4f} +- {unc['mass_kg']:.4f} kg")
    print(
        f"{TAG} centre of mass [mm]: "
        + " ".join(f"{1e3 * v:+.1f}" for v in com)
        + "  +- "
        + " ".join(f"{1e3 * v:.1f}" for v in com_err)
        + "  (flange frame)"
    )
    previous = report["previous_tool"]
    if previous is not None:
        print(
            f"{TAG} profile {previous['name']!r} has : {previous['mass_kg']:.4f} kg, CoM [mm] "
            + " ".join(f"{1e3 * v:+.1f}" for v in previous["center_of_mass_m"])
            + f"  -> mass change {fit['mass_kg'] - previous['mass_kg']:+.4f} kg"
        )
    print(
        f"{TAG} controller removes : {ctl['removed_mass_kg']:.4f} kg"
        + (
            f", {ctl['direction_vs_fit_deg']:.2f} deg from measured gravity "
            f"(+-{unc['gravity_direction_deg']:.2f})"
            if "direction_vs_fit_deg" in ctl
            else ""
        )
    )
    print(
        f"{TAG} sensor zero offset : force [N] "
        + " ".join(f"{v:+.2f}" for v in fit["force_offset_n"])
        + ", moment [Nm] "
        + " ".join(f"{v:+.3f}" for v in fit["moment_offset_nm"])
    )
    print(
        f"{TAG} fit quality        : {fit['force_rms_n']:.3f} N, {fit['moment_rms_nm']:.4f} Nm rms; "
        f"gravity swing {fit['tilt_span_deg']:.0f} deg; condition "
        f"{max(fit['force_condition'], fit['moment_condition']):.1f}"
    )
    for warning in report["quality"]["warnings"]:
        print(f"{TAG} warning: {warning}")
    if not report["quality"]["passed"]:
        print(f"{TAG} QUALITY FAILED:", file=sys.stderr)
        for failure in report["quality"]["failures"]:
            print(f"  - {failure}", file=sys.stderr)


def _refit(args: argparse.Namespace) -> int:
    run_dir = args.refit.expanduser().resolve()
    with np.load(run_dir / "samples.npz") as data:
        arrays = {name: data[name] for name in data.files}
    previous_tool = None
    if (run_dir / "report.json").exists():
        previous_tool = json.loads((run_dir / "report.json").read_text()).get("previous_tool")
    report = _analyse(arrays, args, previous_tool)
    base._write_json(run_dir / "refit.json", report)
    _print_summary(report)
    print(f"{TAG} saved {run_dir / 'refit.json'}")
    return 0 if report["quality"]["passed"] else 2


def _prepare_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = Path("calibration_runs") / f"payload-{args.serial}-{stamp}"
    else:
        output = args.output_dir
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    return output


def _confirm_apply(args: argparse.Namespace, target: str, report: dict[str, Any]) -> None:
    if args.yes:
        return
    if not sys.stdin.isatty():
        raise RuntimeError("applying requires an interactive terminal or explicit --yes")
    proposed = report["proposed_tool"]
    verb = "ADD new tool profile" if args.apply_as else "OVERWRITE tool profile"
    print(
        f"\nThis will {verb} {target!r} with mass {proposed['mass_kg']:.4f} kg and CoM [m] "
        + " ".join(f"{v:+.5f}" for v in proposed["center_of_mass_m"])
        + " (inertia and TCP unchanged)."
    )
    if input(f"Type the tool name {target!r} to continue: ").strip() != target:
        raise RuntimeError("apply not confirmed; the robot's tool profiles are unchanged")


def _apply(
    flexivrdk: Any, robot: Any, tool: Any, args: argparse.Namespace, report: dict[str, Any]
) -> dict[str, Any]:
    proposed = report["proposed_tool"]
    target = args.apply_as or proposed["name"]
    if args.apply_as and tool.exist(target):
        raise RuntimeError(f"tool {target!r} already exists; pick another --apply-as name")
    if not args.apply_as and target.lower() == "flange":
        raise RuntimeError("refusing to overwrite 'Flange'; use --apply-as NAME")
    _confirm_apply(args, target, report)
    params = flexivrdk.ToolParams()
    params.mass = float(proposed["mass_kg"])
    params.CoM = [float(v) for v in proposed["center_of_mass_m"]]
    params.inertia = [float(v) for v in proposed["inertia_kg_m2"]]
    params.tcp_location = [float(v) for v in proposed["tcp_location"]]
    robot.Stop()  # tool profiles can only change in IDLE
    if robot.mode() != flexivrdk.Mode.IDLE:
        raise RuntimeError(f"robot did not reach IDLE (mode {robot.mode()}); nothing applied")
    rest_before = _rest_force_vector(robot)
    if args.apply_as:
        tool.Add(target, params)
    else:
        tool.Update(target, params)
    stored = tool.params(target)
    if abs(float(stored.mass) - params.mass) > 1e-6 or not np.allclose(
        stored.CoM, params.CoM, atol=1e-6
    ):
        raise RuntimeError(f"tool {target!r} read back differently after the write")
    print(f"{TAG} {'added' if args.apply_as else 'updated'} tool profile {target!r}")
    applied = {
        "tool": target,
        "action": "added" if args.apply_as else "updated",
        "stored": base._tool_dict(target, stored),
        "activation": None,
    }
    if args.apply_as:
        print(f"{TAG} {target!r} is stored but not selected; {tool.name()!r} stays active")
    else:
        mass_change = params.mass - float(report["previous_tool"]["mass_kg"])
        applied["activation"] = _activate(robot, tool, target, rest_before, mass_change)
    return applied


def _activate(
    robot: Any, tool: Any, target: str, rest_before: np.ndarray, mass_change_kg: float
) -> dict[str, Any]:
    """Make the controller use the profile that was just written.

    ``Tool.Update()`` on the selected tool only stores the values: the controller
    keeps compensating with the ones it loaded when the tool was selected (seen on
    a Rizon4s, software v3.10.3: it still removed the old mass a full run later).
    Selecting another tool and coming back loads them.  The check is the rest
    force, which must move by the weight of the mass change.
    """
    others = [name for name in tool.list() if name != target]
    if not others:
        raise RuntimeError(
            f"{target!r} is updated but cannot be reloaded: no other tool to select in between"
        )
    via = "Flange" if "Flange" in others else others[0]
    tool.Switch(via)
    tool.Switch(target)
    if tool.name() != target:
        raise RuntimeError(f"re-selecting {target!r} failed: robot reports {tool.name()!r}")
    time.sleep(ACTIVATION_SETTLE_S)
    rest_after = _rest_force_vector(robot)
    shift = float(np.linalg.norm(rest_after - rest_before))
    expected = abs(mass_change_kg) * STANDARD_GRAVITY_M_S2
    if expected < MIN_CHECKABLE_SHIFT_N:
        active = None  # change too small to see in the rest force
    else:
        active = bool(abs(shift - expected) <= max(MIN_CHECKABLE_SHIFT_N, 0.3 * expected))
    verdict = {None: "too small a change to confirm", True: "confirmed", False: "NOT CONFIRMED"}
    print(
        f"{TAG} re-selected {target!r} via {via!r}: rest force moved {shift:.2f} N, "
        f"expected {expected:.2f} N ({verdict[active]})"
    )
    return {
        "reselected_via": via,
        "rest_force_shift_n": shift,
        "expected_shift_n": expected,
        "active": active,
    }


def _rest_force_vector(robot: Any, seconds: float = 0.5) -> np.ndarray:
    deadline = time.monotonic() + seconds
    samples = []
    while time.monotonic() < deadline or len(samples) < 5:
        samples.append(np.asarray(robot.states().ext_wrench_in_world, dtype=np.float64)[:3])
        time.sleep(0.005)
    return np.median(samples, axis=0)


def _rest_force(robot: Any, seconds: float = 0.5) -> float:
    return float(np.linalg.norm(_rest_force_vector(robot, seconds)))


def _zero_ft_sensor(flexivrdk: Any, robot: Any, timeout_s: float = 30.0) -> dict[str, Any]:
    print(f"{TAG} zeroing the F/T sensor (RDK ZeroFTSensor) — nothing may touch the robot")
    robot.SwitchMode(flexivrdk.Mode.NRT_PRIMITIVE_EXECUTION)
    before = _rest_force(robot)
    robot.ExecutePrimitive("ZeroFTSensor", {})
    deadline = time.monotonic() + timeout_s
    while not int(robot.primitive_states().get("terminated", 0)):
        if robot.fault():
            raise RuntimeError("robot faulted while zeroing the F/T sensor")
        if time.monotonic() >= deadline:
            raise TimeoutError("ZeroFTSensor did not finish in time")
        time.sleep(0.05)
    after = _rest_force(robot)
    print(f"{TAG} rest force {before:.2f} N -> {after:.2f} N")
    return {"rest_force_before_n": before, "rest_force_after_n": after}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.refit is not None:
        return _refit(args)
    import flexivrdk

    robot = None
    trace = Trace()
    output_dir: Path | None = None
    robot_claimed = False
    try:
        print(f"{TAG} connecting to {args.serial} ...")
        robot = flexivrdk.Robot(args.serial, verbose=args.verbose_rdk)
        info = robot.info()
        if int(info.DoF_e) != 0 or int(info.DoF) != int(info.DoF_m):
            raise RuntimeError("this calibration requires a single arm with no external axes")
        if not info.has_FT_sensor:
            raise RuntimeError(
                "this robot reports no wrist F/T sensor; use Tool.CalibratePayloadParams"
            )
        states = robot.states()
        start_q = np.asarray(states.q, dtype=np.float64).reshape(-1)
        q_min = np.asarray(info.q_min, dtype=np.float64).reshape(-1)
        q_max = np.asarray(info.q_max, dtype=np.float64).reshape(-1)

        tool = flexivrdk.Tool(robot)
        active_tool = tool.name()
        selected_tool = args.tool or active_tool
        if not tool.exist(selected_tool):
            raise RuntimeError(
                f"tool {selected_tool!r} does not exist; available: {tool.list()}"
            )
        if not args.dry_run and robot.mode() != flexivrdk.Mode.IDLE:
            raise RuntimeError(
                f"robot is already in {robot.mode()}; stop its existing controller and "
                "leave it in IDLE before running calibration"
            )
        previous_tool = base._tool_dict(selected_tool, tool.params(selected_tool))
        print(
            f"{TAG} robot={info.model_name} software={info.software_ver} "
            f"tool={selected_tool!r} mass={previous_tool['mass_kg']:.4f} kg "
            f"(active: {active_tool!r})"
        )
        print(
            f"{TAG} rest force now: "
            f"{np.linalg.norm(np.asarray(states.ext_wrench_in_world)[:3]):.2f} N"
        )

        margin_rad = math.radians(args.joint_limit_margin_deg)
        if args.pose_file:
            poses, scales = base._load_pose_file(
                args.pose_file, start_q, q_min, q_max, margin_rad
            )
        else:
            poses, scales = generate_wrist_calibration_poses(
                start_q, q_min, q_max, margin_rad=margin_rad
            )
        base._show_poses(poses, scales)
        if args.dry_run:
            print(f"\n{TAG} dry run complete: robot was not enabled and nothing was changed")
            return 0

        base._confirm_motion(args)
        output_dir = _prepare_output_dir(args)
        print(f"{TAG} output: {output_dir}")
        if robot.fault():
            print(f"{TAG} clearing existing robot fault")
            if not robot.ClearFault():
                raise RuntimeError("robot fault could not be cleared")
        if not robot.estop_released():
            raise RuntimeError("E-stop is pressed")
        if selected_tool != active_tool:
            print(f"{TAG} switching active tool {active_tool!r} -> {selected_tool!r}")
            tool.Switch(selected_tool)
            if tool.name() != selected_tool:
                raise RuntimeError(f"tool switch failed: robot reports {tool.name()!r}")
        robot_claimed = True
        print(f"{TAG} enabling robot ...")
        robot.Enable()
        enable_deadline = time.monotonic() + args.operational_timeout
        while not robot.operational():
            if time.monotonic() >= enable_deadline:
                raise TimeoutError("robot did not become operational before timeout")
            time.sleep(0.02)

        robot.SwitchMode(flexivrdk.Mode.NRT_PRIMITIVE_EXECUTION)
        robot.SetVelocityScale(args.velocity_scale)
        for pose_idx, target in enumerate(poses):
            print(f"{TAG} posture {pose_idx + 1}/{len(poses)} ...", flush=True)
            base._movej_and_record(
                robot, flexivrdk, target, trace,
                pose_index=pose_idx, phase="motion",
                rate_hz=args.rate, timeout_s=args.move_timeout,
            )
            base._sample_for(
                robot, trace, duration_s=args.settle_seconds,
                rate_hz=args.rate, phase="settle", pose_index=pose_idx,
            )
            base._sample_for(
                robot, trace, duration_s=args.sample_seconds,
                rate_hz=args.rate, phase="static", pose_index=pose_idx,
            )
        if args.return_start:
            print(f"{TAG} returning to the starting pose ...", flush=True)
            base._movej_and_record(
                robot, flexivrdk, start_q, trace,
                pose_index=-1, phase="return",
                rate_hz=args.rate, timeout_s=args.move_timeout,
            )

        np.savez_compressed(output_dir / "samples.npz", **trace.arrays())
        report = _analyse(trace.arrays(), args, previous_tool)
        report["robot"] = {
            "serial": args.serial,
            "model": info.model_name,
            "software": info.software_ver,
            "start_q_deg": np.degrees(start_q),
        }
        base._write_json(output_dir / "report.json", report)
        _print_summary(report)
        print(f"{TAG} saved {output_dir / 'report.json'} and samples.npz")
        if not report["quality"]["passed"]:
            if args.apply or args.apply_as:
                print(f"{TAG} not applied: the fit failed its quality checks", file=sys.stderr)
            return 2

        if args.apply or args.apply_as:
            report["applied"] = _apply(flexivrdk, robot, tool, args, report)
            base._write_json(output_dir / "report.json", report)
            activation = report["applied"]["activation"]
            if activation is not None and activation["active"] is False:
                print(
                    f"{TAG} the profile is stored but the controller does not appear to use "
                    "it; sensor not zeroed. Check the rest force after the next enable.",
                    file=sys.stderr,
                )
                return 3
            if args.zero_ft_sensor:
                report["zeroed"] = _zero_ft_sensor(flexivrdk, robot)
                base._write_json(output_dir / "report.json", report)
        else:
            print(f"{TAG} nothing was changed on the robot (use --apply or --apply-as NAME)")
        return 0
    except KeyboardInterrupt:
        print(f"\n{TAG} interrupted; stopping robot", file=sys.stderr)
        status = {"status": "interrupted"}
        code = 130
    except Exception as exc:  # noqa: BLE001 - standalone tool must save the partial trace
        print(f"{TAG} ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        status = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}
        code = 1
    finally:
        if robot is not None and robot_claimed:
            try:
                robot.Stop()
            except Exception as stop_exc:  # noqa: BLE001
                print(f"{TAG} warning: Robot.Stop() failed: {stop_exc}", file=sys.stderr)
    if output_dir is not None:
        if len(trace) and not (output_dir / "samples.npz").exists():
            np.savez_compressed(output_dir / "samples.partial.npz", **trace.arrays())
        base._write_json(
            output_dir / "failure.json", {**status, "unique_states_recorded": len(trace)}
        )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
