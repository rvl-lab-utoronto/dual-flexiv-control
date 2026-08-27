#!/usr/bin/env python3
"""Measure the response to one Flexiv gripper command.

This is a standalone, hardware-facing diagnostic. It pre-positions the gripper,
records a short feedback baseline, sends exactly one absolute ``Move()`` command,
then continues polling ``Gripper.states()`` at 100 Hz by default.

Outputs are written to one timestamped directory:

* ``samples.csv`` -- every attempted command and feedback sample;
* ``summary.json`` -- achieved rate, API latency, errors, and feedback range;
* ``tracking.html`` -- one measured-width plot with a vertical marker at the
  instant the ``Move()`` call was requested.

Important: some Flexiv-GN01 deployments accept commands but always report a
zero/static ``states().width``.  The script detects that condition and warns;
physical tracking latency cannot be inferred without real position feedback.

Example::

    python scripts/gripper_tracking_test.py --serial Rizon4s-062841 --yes
    python scripts/gripper_tracking_test.py --serial Rizon4s-062837 --duration 3
    python scripts/gripper_tracking_test.py --rate 100 --open --init
    python scripts/gripper_tracking_test.py --close-fraction 0.1 --yes

SAFETY: this traverses the gripper once to pre-position it and once for the test
command, and enables the robot to make the gripper operational. Keep clear, have
the E-stop in reach, and begin with a short run. Ctrl-C calls ``Gripper.Stop()``
before saving the partial trace.
"""

from __future__ import annotations

import argparse
import ctypes
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np


DEFAULT_SERIAL = "Rizon4s-062841"
DEFAULT_GRIPPER = "Flexiv-GN01"
DEFAULT_RATE_HZ = 100.0
DEFAULT_DURATION_S = 2.0
DEFAULT_BASELINE_S = 0.5
DEFAULT_VELOCITY_M_S = 1.0
DEFAULT_FORCE_N = 20.0
DEFAULT_SPIN_MARGIN_S = 0.0002

SAMPLE_FIELDS = (
    "index",
    "scheduled_s",
    "command_time_s",
    "feedback_time_s",
    "command_width_m",
    "actual_width_m",
    "actual_force_n",
    "is_moving",
    "move_call_ms",
    "move_mutex_lock_calls",
    "move_mutex_wait_ms",
    "move_mutex_max_wait_ms",
    "move_mutex_completed_holds",
    "move_mutex_max_hold_ms",
    "move_mutex_dropped_events",
    "states_call_ms",
    "tick_interval_ms",
    "tick_lateness_ms",
    "command_sent",
    "move_ok",
    "states_ok",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send one absolute Flexiv gripper command and plot received feedback."
    )
    parser.add_argument("--serial", default=DEFAULT_SERIAL, help="Flexiv arm serial")
    parser.add_argument("--name", default=DEFAULT_GRIPPER, help="gripper device name")
    parser.add_argument(
        "--rate", type=float, default=DEFAULT_RATE_HZ,
        help=f"states() polling frequency [Hz] (default: {DEFAULT_RATE_HZ:g})",
    )
    parser.add_argument(
        "--duration", type=float, default=DEFAULT_DURATION_S,
        help=f"feedback duration after the command [s] (default: {DEFAULT_DURATION_S:g})",
    )
    parser.add_argument(
        "--baseline", type=float, default=DEFAULT_BASELINE_S,
        help=f"feedback duration before the command [s] (default: {DEFAULT_BASELINE_S:g})",
    )
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--open", action="store_true",
        help="pre-position closed and command open (default: pre-position open, command closed)",
    )
    target.add_argument(
        "--close-fraction", type=float,
        help=(
            "fraction of the full stroke to close from fully open (0=open, 1=closed); "
            "pre-positions fully open and sends this absolute target once"
        ),
    )
    parser.add_argument(
        "--velocity", type=float, default=DEFAULT_VELOCITY_M_S,
        help=(
            "velocity passed to every Move command [m/s] "
            f"(default: {DEFAULT_VELOCITY_M_S:g}; clamped to device limits)"
        ),
    )
    parser.add_argument(
        "--force", type=float, default=DEFAULT_FORCE_N,
        help="force limit passed to every Move command [N]",
    )
    parser.add_argument(
        "--preposition-wait", type=float, default=1.5,
        help="seconds to wait after commanding the opposite endpoint before recording",
    )
    parser.add_argument("--init", action="store_true", help="home the gripper before testing")
    parser.add_argument(
        "--init-wait", type=float, default=6.0,
        help="seconds to wait after optional Init()",
    )
    parser.add_argument(
        "--max-errors", type=int, default=10,
        help="abort after this many consecutive Move/states failures",
    )
    parser.add_argument(
        "--spin-margin", type=float, default=DEFAULT_SPIN_MARGIN_S,
        help="busy-spin the final part of each period [s] (default: 0.0002)",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="output directory (default: outputs/gripper_tracking_<timestamp>)",
    )
    parser.add_argument("--verbose", action="store_true", help="enable verbose RDK logging")
    parser.add_argument(
        "--trace-mutex", action="store_true",
        help=(
            "measure pthread mutex acquisition wait and hold time during the single tested "
            "Move() RPC (Linux only; automatically re-launches with a small LD_PRELOAD probe)"
        ),
    )
    parser.add_argument("--timeout", type=float, default=30.0, help="robot startup timeout [s]")
    parser.add_argument("--yes", action="store_true", help="skip the interactive safety prompt")
    args = parser.parse_args(argv)
    _validate_args(args, parser)
    return args


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    positive = {
        "rate": args.rate,
        "duration": args.duration,
        "velocity": args.velocity,
        "force": args.force,
        "timeout": args.timeout,
    }
    for name, value in positive.items():
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    for name in ("baseline", "preposition_wait", "init_wait", "spin_margin"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and non-negative")
    if args.max_errors < 1:
        parser.error("--max-errors must be at least 1")
    if args.close_fraction is not None and (
        not math.isfinite(args.close_fraction) or not 0.0 <= args.close_fraction <= 1.0
    ):
        parser.error("--close-fraction must be finite and between 0 and 1")
    if args.spin_margin >= 1.0 / args.rate:
        parser.error("--spin-margin must be smaller than one loop period")


def _target_label(args: argparse.Namespace) -> str:
    if args.open:
        return "open"
    fraction = 1.0 if args.close_fraction is None else args.close_fraction
    return "closed" if fraction == 1.0 else f"{100.0 * fraction:g}% closed"


def wait_until(predicate, timeout_s: float, what: str) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"timed out after {timeout_s:.1f}s waiting for {what}")
        time.sleep(0.01)


def _sleep_until_ns(deadline_ns: int, spin_margin_s: float) -> None:
    spin_ns = int(spin_margin_s * 1e9)
    remaining_ns = deadline_ns - time.perf_counter_ns()
    if remaining_ns > spin_ns:
        time.sleep((remaining_ns - spin_ns) / 1e9)
    while time.perf_counter_ns() < deadline_ns:
        pass


class _MutexProbe:
    """Thin ctypes wrapper around the optional LD_PRELOAD mutex probe."""

    _GETTERS = (
        "lock_calls",
        "wait_ns",
        "max_wait_ns",
        "completed_holds",
        "max_hold_ns",
        "dropped_events",
    )

    def __init__(self, process: ctypes.CDLL):
        self._begin = process.gripper_mutex_probe_begin
        self._begin.argtypes = ()
        self._begin.restype = None
        self._end = process.gripper_mutex_probe_end
        self._end.argtypes = ()
        self._end.restype = None
        self._getters = {}
        for name in self._GETTERS:
            getter = getattr(process, f"gripper_mutex_probe_{name}")
            getter.argtypes = ()
            getter.restype = ctypes.c_uint64
            self._getters[name] = getter

    def begin(self) -> None:
        self._begin()

    def end(self) -> dict[str, int]:
        self._end()
        return {name: int(getter()) for name, getter in self._getters.items()}


def _loaded_mutex_probe() -> _MutexProbe | None:
    process = ctypes.CDLL(None)
    try:
        return _MutexProbe(process)
    except AttributeError:
        return None


def _ensure_mutex_probe() -> None:
    """Build and preload the mutex probe, re-executing this script once if needed."""
    if _loaded_mutex_probe() is not None:
        return
    if os.name != "posix" or not sys.platform.startswith("linux"):
        raise RuntimeError("--trace-mutex is supported only on Linux")
    if os.environ.get("GRIPPER_MUTEX_PROBE_REEXEC") == "1":
        raise RuntimeError("mutex probe was preloaded but its instrumentation symbols are missing")

    source_path = Path(__file__).with_name("gripper_mutex_probe.c")
    if not source_path.is_file():
        raise RuntimeError(f"mutex probe source is missing: {source_path}")
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()[:12]
    library_path = Path("/tmp") / f"dual_flexiv_gripper_mutex_probe_{digest}.so"
    if not library_path.is_file():
        compiler = os.environ.get("CC", "cc")
        try:
            subprocess.run(
                [
                    compiler,
                    "-shared",
                    "-fPIC",
                    "-O2",
                    "-std=c11",
                    str(source_path),
                    "-o",
                    str(library_path),
                    "-ldl",
                    "-pthread",
                ],
                check=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f"failed to build mutex probe with {compiler!r}: {exc}") from exc

    environment = os.environ.copy()
    existing_preload = environment.get("LD_PRELOAD", "").strip()
    environment["LD_PRELOAD"] = (
        f"{library_path}:{existing_preload}" if existing_preload else str(library_path)
    )
    environment["GRIPPER_MUTEX_PROBE_REEXEC"] = "1"
    os.execve(
        sys.executable,
        [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        environment,
    )


def run_tracking(
    gripper,
    *,
    target_width_m: float,
    velocity_m_s: float,
    force_n: float,
    rate_hz: float,
    baseline_s: float,
    duration_s: float,
    spin_margin_s: float,
    max_errors: int,
    mutex_probe: _MutexProbe | None = None,
) -> tuple[list[dict], list[str]]:
    """Poll around one ``Move`` call; all times are relative to its deadline."""
    period_ns = max(1, int(round(1e9 / rate_hz)))
    baseline_ns = int(baseline_s * 1e9)
    duration_ns = int(duration_s * 1e9)
    start_ns = time.perf_counter_ns()
    command_deadline_ns = start_ns + baseline_ns
    end_ns = command_deadline_ns + duration_ns
    scheduled_ns = start_ns
    previous_tick_ns = None
    samples: list[dict] = []
    errors: list[str] = []
    consecutive_errors = 0
    index = 0
    move_sent = False

    while True:
        _sleep_until_ns(scheduled_ns, spin_margin_s)
        tick_ns = time.perf_counter_ns()
        if tick_ns >= end_ns:
            break

        command_sent = not move_sent and tick_ns >= command_deadline_ns
        move_start_ns = move_end_ns = time.perf_counter_ns()
        mutex_stats: dict[str, int] | None = None
        move_ok: int | str = ""
        if command_sent:
            move_ok = 1
            if mutex_probe is not None:
                mutex_probe.begin()
            move_start_ns = time.perf_counter_ns()
            try:
                gripper.Move(float(target_width_m), float(velocity_m_s), float(force_n))
            except Exception as exc:  # noqa: BLE001 - failures are part of the diagnostic
                move_ok = 0
                message = f"Move: {type(exc).__name__}: {exc}"
                if message not in errors:
                    errors.append(message)
            finally:
                move_end_ns = time.perf_counter_ns()
                if mutex_probe is not None:
                    mutex_stats = mutex_probe.end()
            move_sent = True

        states_ok = True
        actual_width = actual_force = math.nan
        is_moving = math.nan
        try:
            state = gripper.states()
            actual_width = float(state.width)
            actual_force = float(state.force)
            is_moving = int(bool(state.is_moving))
        except Exception as exc:  # noqa: BLE001 - failures are part of the diagnostic
            states_ok = False
            message = f"states: {type(exc).__name__}: {exc}"
            if message not in errors:
                errors.append(message)
        states_end_ns = time.perf_counter_ns()

        if (not command_sent or move_ok) and states_ok:
            consecutive_errors = 0
        else:
            consecutive_errors += 1

        samples.append({
            "index": index,
            "scheduled_s": (scheduled_ns - command_deadline_ns) / 1e9,
            "command_time_s": (
                (move_start_ns - command_deadline_ns) / 1e9
                if command_sent else math.nan
            ),
            "feedback_time_s": (states_end_ns - command_deadline_ns) / 1e9,
            "command_width_m": target_width_m,
            "actual_width_m": actual_width,
            "actual_force_n": actual_force,
            "is_moving": is_moving,
            "move_call_ms": (
                (move_end_ns - move_start_ns) / 1e6 if command_sent else math.nan
            ),
            "move_mutex_lock_calls": (
                mutex_stats["lock_calls"] if mutex_stats is not None else math.nan
            ),
            "move_mutex_wait_ms": (
                mutex_stats["wait_ns"] / 1e6 if mutex_stats is not None else math.nan
            ),
            "move_mutex_max_wait_ms": (
                mutex_stats["max_wait_ns"] / 1e6 if mutex_stats is not None else math.nan
            ),
            "move_mutex_completed_holds": (
                mutex_stats["completed_holds"] if mutex_stats is not None else math.nan
            ),
            "move_mutex_max_hold_ms": (
                mutex_stats["max_hold_ns"] / 1e6 if mutex_stats is not None else math.nan
            ),
            "move_mutex_dropped_events": (
                mutex_stats["dropped_events"] if mutex_stats is not None else math.nan
            ),
            "states_call_ms": (states_end_ns - move_end_ns) / 1e6,
            "tick_interval_ms": (
                math.nan if previous_tick_ns is None else (tick_ns - previous_tick_ns) / 1e6
            ),
            "tick_lateness_ms": max(0.0, (tick_ns - scheduled_ns) / 1e6),
            "command_sent": int(command_sent),
            "move_ok": move_ok,
            "states_ok": int(states_ok),
        })
        previous_tick_ns = tick_ns
        index += 1

        if consecutive_errors >= max_errors:
            errors.append(f"aborted after {consecutive_errors} consecutive API failures")
            break

        # Do not issue a catch-up burst after an overrun.  Continue on the ideal
        # schedule when possible, otherwise establish a fresh period from now.
        scheduled_ns += period_ns
        if states_end_ns > scheduled_ns:
            scheduled_ns = states_end_ns + period_ns

    return samples, errors


def summarize_samples(
    samples: list[dict],
    *,
    requested_rate_hz: float,
    open_width_m: float,
    closed_width_m: float,
    errors: list[str],
) -> dict:
    """Compute serializable rate/latency/feedback diagnostics."""
    if not samples:
        return {
            "requested_rate_hz": requested_rate_hz,
            "samples": 0,
            "errors": errors,
            "feedback_usable": False,
        }

    feedback_times = np.asarray([row["feedback_time_s"] for row in samples], dtype=float)
    move_ms = np.asarray([row["move_call_ms"] for row in samples], dtype=float)
    mutex_lock_calls = np.asarray(
        [row.get("move_mutex_lock_calls", math.nan) for row in samples], dtype=float
    )
    mutex_wait_ms = np.asarray(
        [row.get("move_mutex_wait_ms", math.nan) for row in samples], dtype=float
    )
    mutex_max_wait_ms = np.asarray(
        [row.get("move_mutex_max_wait_ms", math.nan) for row in samples], dtype=float
    )
    mutex_max_hold_ms = np.asarray(
        [row.get("move_mutex_max_hold_ms", math.nan) for row in samples], dtype=float
    )
    mutex_dropped = np.asarray(
        [row.get("move_mutex_dropped_events", math.nan) for row in samples], dtype=float
    )
    states_ms = np.asarray([row["states_call_ms"] for row in samples], dtype=float)
    lateness_ms = np.asarray([row["tick_lateness_ms"] for row in samples], dtype=float)
    actual = np.asarray([row["actual_width_m"] for row in samples], dtype=float)
    finite_actual = actual[np.isfinite(actual)]
    elapsed_s = float(feedback_times[-1] - feedback_times[0]) if len(samples) > 1 else 0.0
    achieved_rate = (len(samples) - 1) / elapsed_s if elapsed_s > 0 else 0.0
    feedback_span = float(np.ptp(finite_actual)) if finite_actual.size else 0.0
    commanded_stroke = abs(open_width_m - closed_width_m)
    feedback_threshold = max(1e-5, commanded_stroke * 0.01)

    def stats(values: np.ndarray) -> dict:
        finite = values[np.isfinite(values)]
        if not finite.size:
            return {"median": None, "p95": None, "max": None}
        return {
            "median": float(np.median(finite)),
            "p95": float(np.percentile(finite, 95)),
            "max": float(np.max(finite)),
        }

    move_rows = [row for row in samples if row.get("command_sent")]
    return {
        "requested_rate_hz": requested_rate_hz,
        "achieved_rate_hz": achieved_rate,
        "samples": len(samples),
        "elapsed_s": elapsed_s,
        "open_width_m": open_width_m,
        "closed_width_m": closed_width_m,
        "commanded_stroke_m": commanded_stroke,
        "feedback_span_m": feedback_span,
        "feedback_usable": bool(finite_actual.size and feedback_span >= feedback_threshold),
        "move_attempts": len(move_rows),
        "move_successes": int(sum(int(row["move_ok"]) for row in move_rows)),
        "states_successes": int(sum(row["states_ok"] for row in samples)),
        "move_call_ms": stats(move_ms),
        "move_mutex_probe": {
            "active": bool(np.isfinite(mutex_wait_ms).any()),
            "lock_calls": stats(mutex_lock_calls),
            "acquisition_wait_ms": stats(mutex_wait_ms),
            "max_single_acquisition_wait_ms": stats(mutex_max_wait_ms),
            "longest_hold_ms": stats(mutex_max_hold_ms),
            "dropped_events": stats(mutex_dropped),
        },
        "states_call_ms": stats(states_ms),
        "tick_lateness_ms": stats(lateness_ms),
        "errors": errors,
    }


def write_outputs(output_dir: Path, samples: list[dict], summary: dict) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "samples.csv"
    summary_path = output_dir / "summary.json"
    plot_path = output_dir / "tracking.html"

    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SAMPLE_FIELDS)
        writer.writeheader()
        writer.writerows(samples)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_plot(plot_path, samples, summary)
    return csv_path, summary_path, plot_path


def _write_plot(plot_path: Path, samples: list[dict], summary: dict) -> None:
    try:
        import plotly.graph_objects as go
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Plotly is required for tracking.html; install the dashboard extra: "
            "pip install -e '.[dashboard]'"
        ) from exc

    feedback_t_ms = [1000.0 * row["feedback_time_s"] for row in samples]
    command_rows = [row for row in samples if row.get("command_sent")]
    command_t_ms = (
        1000.0 * float(command_rows[0]["command_time_s"])
        if command_rows else 0.0
    )
    move_call_ms = float(command_rows[0]["move_call_ms"]) if command_rows else math.nan
    target_width = float(command_rows[0]["command_width_m"]) if command_rows else math.nan
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=feedback_t_ms,
            y=[row["actual_width_m"] for row in samples],
            name="received position",
            mode="lines+markers",
            line={"width": 2},
            marker={"size": 3},
            hovertemplate="%{x:.3f} ms<br>%{y:.6f} m<extra></extra>",
        )
    )
    annotation = "Move requested"
    if math.isfinite(move_call_ms):
        annotation += f" (RDK returned in {move_call_ms:.3f} ms)"
    figure.add_vline(
        x=command_t_ms,
        line_width=2,
        line_dash="dash",
        line_color="#ff8c50",
        annotation_text=annotation,
        annotation_position="top right",
    )
    feedback_note = (
        "feedback varied with the command"
        if summary.get("feedback_usable")
        else "WARNING: feedback was flat/unusable; physical latency cannot be inferred"
    )
    figure.update_layout(
        title=(
            f"Received gripper position — target {target_width:.4f} m; "
            f"{summary.get('achieved_rate_hz', 0.0):.1f} Hz<br>"
            f"<sup>{feedback_note}</sup>"
        ),
        template="plotly_dark",
        hovermode="closest",
        xaxis_title="time relative to Move request [ms]",
        yaxis_title="received width [m]",
    )
    figure.write_html(plot_path, include_plotlyjs=True, full_html=True)


def _default_output_dir() -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return Path("outputs") / f"gripper_tracking_{stamp}"


def _confirm(args: argparse.Namespace) -> bool:
    if args.yes:
        return True
    print(
        "\nSAFETY CHECK\n"
        f"  robot: {args.serial}\n"
        f"  gripper: {args.name}\n"
        f"  motion: pre-position {'closed' if args.open else 'open'}, then command "
        f"{_target_label(args)} once\n"
        f"  capture: {args.baseline:g}s before + {args.duration:g}s after at "
        f"{args.rate:g} Hz\n"
        "The arm will be enabled and the gripper will move during pre-positioning and testing.\n"
    )
    return input("Type RUN to continue: ").strip() == "RUN"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.trace_mutex:
        try:
            _ensure_mutex_probe()
        except RuntimeError as exc:
            print(f"[tracking-test] ERROR: {exc}", file=sys.stderr)
            return 2
    if not _confirm(args):
        print("[tracking-test] cancelled")
        return 2

    try:
        import flexivrdk
    except ModuleNotFoundError:
        print("flexivrdk is not installed in this environment", file=sys.stderr)
        return 2

    output_dir = (args.output_dir or _default_output_dir()).resolve()
    samples: list[dict] = []
    errors: list[str] = []
    gripper = None
    params = None
    velocity = force = math.nan
    target_width = preposition_width = math.nan
    target_name = "unknown"
    target_fraction_closed = math.nan
    interrupted = False
    mutex_probe = _loaded_mutex_probe() if args.trace_mutex else None

    try:
        print(f"[tracking-test] connecting to {args.serial} ...")
        robot = flexivrdk.Robot(args.serial, verbose=args.verbose)
        if robot.fault():
            print("[tracking-test] clearing robot fault ...")
            if not robot.ClearFault():
                raise RuntimeError("failed to clear robot fault")
        wait_until(robot.connected, args.timeout, "connection")
        if not robot.operational():
            print("[tracking-test] enabling robot; the arm will hold position ...")
            robot.Enable()
            wait_until(robot.operational, args.timeout, "operational state")

        device = flexivrdk.Device(robot)
        if not device.exist(args.name):
            raise RuntimeError(
                f"gripper device {args.name!r} is not configured; available: {sorted(device.list())}"
            )

        gripper = flexivrdk.Gripper(robot)
        gripper.Enable(args.name)
        if args.init:
            print(f"[tracking-test] homing gripper; waiting {args.init_wait:.1f}s ...")
            gripper.Init()
            time.sleep(args.init_wait)

        params = gripper.params()
        open_width = float(params.max_width)
        closed_width = float(params.min_width)
        velocity = min(max(args.velocity, float(params.min_vel)), float(params.max_vel))
        force = min(max(args.force, float(params.min_force)), float(params.max_force))
        stroke = abs(open_width - closed_width)
        if args.open:
            target_fraction_closed = 0.0
            target_width = open_width
            preposition_width = closed_width
            preposition_name = "closed"
        else:
            target_fraction_closed = (
                1.0 if args.close_fraction is None else float(args.close_fraction)
            )
            target_width = open_width + target_fraction_closed * (closed_width - open_width)
            preposition_width = open_width
            preposition_name = "open"
        target_name = _target_label(args)
        print(
            f"[tracking-test] width {open_width:.4f}→{closed_width:.4f} m "
            f"(stroke {stroke:.4f} m); Move velocity={velocity:.3f} m/s, force={force:.1f} N"
        )

        print(
            f"[tracking-test] pre-positioning fully {preposition_name} for "
            f"{args.preposition_wait:.1f}s ..."
        )
        gripper.Move(preposition_width, velocity, force)
        time.sleep(args.preposition_wait)
        print(
            f"[tracking-test] recording {args.baseline:.1f}s baseline, commanding "
            f"{target_name} once, then recording {args.duration:.1f}s at "
            f"{args.rate:.1f} Hz ..."
        )
        samples, errors = run_tracking(
            gripper,
            target_width_m=target_width,
            velocity_m_s=velocity,
            force_n=force,
            rate_hz=args.rate,
            baseline_s=args.baseline,
            duration_s=args.duration,
            spin_margin_s=args.spin_margin,
            max_errors=args.max_errors,
            mutex_probe=mutex_probe,
        )
    except KeyboardInterrupt:
        interrupted = True
        errors.append("interrupted by operator")
        print("\n[tracking-test] interrupted; stopping gripper ...", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - preserve partial trace on diagnostic failure
        errors.append(f"fatal: {type(exc).__name__}: {exc}")
        print(f"[tracking-test] ERROR: {exc}", file=sys.stderr)
    finally:
        if gripper is not None:
            try:
                gripper.Stop()
            except Exception as exc:  # noqa: BLE001 - best-effort emergency teardown
                errors.append(f"Stop: {type(exc).__name__}: {exc}")

    if params is None:
        return 130 if interrupted else 1

    summary = summarize_samples(
        samples,
        requested_rate_hz=args.rate,
        open_width_m=float(params.max_width),
        closed_width_m=float(params.min_width),
        errors=errors,
    )
    summary.update({
        "requested_velocity_m_s": args.velocity,
        "effective_velocity_m_s": velocity,
        "effective_force_n": force,
        "baseline_s": args.baseline,
        "serial": args.serial,
        "target": target_name,
        "target_fraction_closed": target_fraction_closed,
        "target_width_m": target_width,
        "preposition_width_m": preposition_width,
        "commanded_delta_m": abs(target_width - preposition_width),
    })
    try:
        csv_path, summary_path, plot_path = write_outputs(output_dir, samples, summary)
    except Exception as exc:  # CSV/summary may already exist if plotting alone failed
        print(f"[tracking-test] ERROR writing outputs: {exc}", file=sys.stderr)
        return 1


    print(
        f"[tracking-test] achieved {summary.get('achieved_rate_hz', 0.0):.1f} Hz feedback "
        f"from {summary['samples']} samples; sent {summary.get('move_attempts', 0)} "
        "measured Move() command"
    )
    if samples:
        print(
            f"[tracking-test] Move() call duration: "
            f"{summary['move_call_ms']['median']:.3f} ms; "
            f"states median/p95: "
            f"{summary['states_call_ms']['median']:.3f}/{summary['states_call_ms']['p95']:.3f} ms"
        )
        mutex_summary = summary["move_mutex_probe"]
        if mutex_summary["active"]:
            move_call_ms = summary["move_call_ms"]["median"]
            wait_ms = mutex_summary["acquisition_wait_ms"]["median"]
            max_wait_ms = mutex_summary["max_single_acquisition_wait_ms"]["median"]
            max_hold_ms = mutex_summary["longest_hold_ms"]["median"]
            lock_calls = int(mutex_summary["lock_calls"]["median"])
            print(
                f"[tracking-test] Move() mutex acquisition wait: {wait_ms:.6f} ms total "
                f"across {lock_calls} locks (max one lock: {max_wait_ms:.6f} ms); "
                f"longest hold: {max_hold_ms:.3f} ms"
            )
            material_wait_ms = max(0.1, 0.1 * move_call_ms)
            verdict = (
                "MUTEX CONTENTION MAY BE MATERIAL"
                if wait_ms >= material_wait_ms
                else "mutex acquisition contention is not material"
            )
            print(
                f"[tracking-test] mutex verdict: {verdict} "
                f"({wait_ms:.6f}/{move_call_ms:.3f} ms wait/Move total)"
            )
    else:
        print("[tracking-test] no command/feedback samples were captured")
    if not summary["feedback_usable"]:
        print(
            "[tracking-test] WARNING: measured width was flat/unusable. The GN01 may not "
            "publish position feedback, so the plot cannot reveal physical tracking latency."
        )
    for error in errors:
        print(f"[tracking-test] API issue: {error}")
    print(f"[tracking-test] CSV:     {csv_path}")
    print(f"[tracking-test] summary: {summary_path}")
    print(f"[tracking-test] plot:    {plot_path}")
    return 130 if interrupted else (1 if errors else 0)


if __name__ == "__main__":
    raise SystemExit(main())
