#!/usr/bin/env python3
"""Send one gripper endpoint command and record position feedback at 100 Hz.

The script initializes (homes) the gripper, then sends exactly one
``Gripper.Move`` command: fully closed by default, or fully open with ``--open``.
It does not pre-position the gripper. It writes the received states to
``samples.csv`` and an offline ``tracking.html`` plot. The plot's vertical line
marks when ``Move`` was requested.

Examples:

    .venv/bin/python scripts/gripper_single_command_test.py --yes
    .venv/bin/python scripts/gripper_single_command_test.py --open --yes
    .venv/bin/python scripts/gripper_single_command_test.py \
        --serial Rizon4s-062837 --open --yes

The gripper should begin away from the requested endpoint if visible motion is
desired. Initialization also moves the fingers. Keep clear of the gripper and
have the E-stop within reach.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path


DEFAULT_SERIAL = "Rizon4s-062841"
GRIPPER_NAME = "Flexiv-GN01"
POLL_RATE_HZ = 100.0
BASELINE_S = 0.5
RECORDING_S = 2.0
REQUESTED_VELOCITY_M_S = 1.0
REQUESTED_FORCE_N = 20.0
STARTUP_TIMEOUT_S = 30.0
INIT_WAIT_S = 10.0

CSV_FIELDS = ("time_ms", "width_m", "force_n", "is_moving")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", default=DEFAULT_SERIAL, help="Flexiv arm serial")
    parser.add_argument(
        "--open",
        action="store_true",
        help="send fully open instead of the default fully closed command",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="output directory (default: outputs/gripper_single_command_<timestamp>)",
    )
    parser.add_argument("--yes", action="store_true", help="skip the safety prompt")
    return parser.parse_args(argv)


def wait_until(predicate, description: str) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for {description}")
        time.sleep(0.01)


def sleep_until(deadline_ns: int) -> None:
    remaining_ns = deadline_ns - time.perf_counter_ns()
    if remaining_ns > 0:
        time.sleep(remaining_ns / 1e9)


def read_state(gripper) -> dict[str, float | int]:
    state = gripper.states()
    return {
        "sample_time_ns": time.perf_counter_ns(),
        "width_m": float(state.width),
        "force_n": float(state.force),
        "is_moving": int(bool(state.is_moving)),
    }


def run_test(gripper, target_width_m: float, velocity_m_s: float, force_n: float):
    """Collect a baseline, send one Move, then continue collecting at 100 Hz."""
    period_ns = int(1e9 / POLL_RATE_HZ)
    baseline_count = round(BASELINE_S * POLL_RATE_HZ)
    recording_count = round(RECORDING_S * POLL_RATE_HZ)
    samples: list[dict[str, float | int]] = []

    baseline_start_ns = time.perf_counter_ns()
    for index in range(baseline_count):
        sleep_until(baseline_start_ns + index * period_ns)
        samples.append(read_state(gripper))

    sleep_until(baseline_start_ns + int(BASELINE_S * 1e9))
    command_time_ns = time.perf_counter_ns()
    gripper.Move(float(target_width_m), float(velocity_m_s), float(force_n))

    for index in range(recording_count):
        sleep_until(command_time_ns + index * period_ns)
        samples.append(read_state(gripper))

    rows = [
        {
            "time_ms": (sample.pop("sample_time_ns") - command_time_ns) / 1e6,
            **sample,
        }
        for sample in samples
    ]
    return rows


def write_outputs(
    output_dir: Path,
    rows: list[dict[str, float | int]],
    target_width_m: float,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "samples.csv"
    plot_path = output_dir / "tracking.html"

    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    try:
        import plotly.graph_objects as go
    except ModuleNotFoundError as exc:
        raise RuntimeError("Plotly is required to write tracking.html") from exc

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=[row["time_ms"] for row in rows],
            y=[row["width_m"] for row in rows],
            name="received position",
            mode="lines+markers",
            line={"width": 2},
            marker={"size": 3},
        )
    )
    figure.add_vline(
        x=0.0,
        line_width=2,
        line_dash="dash",
        line_color="#ff8c50",
        annotation_text="Move requested",
        annotation_position="top right",
    )
    figure.update_layout(
        title=f"Received gripper position — target {target_width_m:.4f} m",
        template="plotly_dark",
        xaxis_title="time relative to Move request [ms]",
        yaxis_title="received width [m]",
    )
    figure.write_html(plot_path, include_plotlyjs=True, full_html=True)
    return csv_path, plot_path


def default_output_dir() -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return Path("outputs") / f"gripper_single_command_{timestamp}"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    action = "open" if args.open else "close"
    if not args.yes:
        print(
            f"Robot: {args.serial}\n"
            f"Motion: initialize/home {GRIPPER_NAME}, then send one command "
            f"to fully {action}\n"
            f"Capture: {BASELINE_S:g}s before and {RECORDING_S:g}s after at "
            f"{POLL_RATE_HZ:g} Hz"
        )
        if input("Type RUN to continue: ").strip() != "RUN":
            print("Cancelled")
            return 2

    try:
        import flexivrdk
    except ModuleNotFoundError:
        print("flexivrdk is not installed", file=sys.stderr)
        return 2

    gripper = None
    try:
        print(f"Connecting to {args.serial} ...")
        robot = flexivrdk.Robot(args.serial)
        wait_until(robot.connected, "robot connection")
        if robot.fault() and not robot.ClearFault():
            raise RuntimeError("failed to clear robot fault")
        if not robot.operational():
            robot.Enable()
            wait_until(robot.operational, "robot operational state")

        gripper = flexivrdk.Gripper(robot)
        gripper.Enable(GRIPPER_NAME)
        print(f"Initializing gripper; waiting {INIT_WAIT_S:g}s for homing ...")
        gripper.Init()
        time.sleep(INIT_WAIT_S)
        params = gripper.params()
        target_width = float(params.max_width if args.open else params.min_width)
        velocity = min(
            max(REQUESTED_VELOCITY_M_S, float(params.min_vel)),
            float(params.max_vel),
        )
        force = min(
            max(REQUESTED_FORCE_N, float(params.min_force)),
            float(params.max_force),
        )

        print(
            f"Polling at {POLL_RATE_HZ:g} Hz; sending one Move("
            f"width={target_width:.4f} m, velocity={velocity:.3f} m/s, force={force:.1f} N)"
        )
        rows = run_test(gripper, target_width, velocity, force)
    except KeyboardInterrupt:
        print("\nInterrupted; stopping gripper", file=sys.stderr)
        if gripper is not None:
            gripper.Stop()
        return 130
    except Exception as exc:  # noqa: BLE001 - standalone hardware diagnostic
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    output_dir = (args.output_dir or default_output_dir()).resolve()
    csv_path, plot_path = write_outputs(output_dir, rows, target_width)
    print(f"Captured {len(rows)} states")
    print(f"CSV:  {csv_path}")
    print(f"Plot: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
