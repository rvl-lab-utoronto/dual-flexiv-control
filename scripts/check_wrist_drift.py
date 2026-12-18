"""Passively compare the frozen left GN01 drift estimates over one cool start.

Only reads published rings. Does not connect to a controller or publish output
to a policy. Run with RUNTIME OUTPUT, where OUTPUT is a new private directory.
"""

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from dfc_policy_client import Streams

from dual_flexiv_control.wrist_drift import TEMP_SLOPE_N_PER_C, drift_since_reference_n

# December 15, from first RDK connection to first recorded episode.
ORIGIN_DELAY_S = 533
CAPTURE_S = ORIGIN_DELAY_S + 3 * 3600
POLL_S = 10
MAX_GAP_S = 90
LEFT_GN01_KG = 1.231185436
FIELDS = (
    "robot_timestamp",
    "temperature",
    "flange_pose",
    "dq",
    "ft_sensor_raw",
    "wrench_tcp",
    "wrench_tcp_raw",
)


def window(streams, now_ns=None):
    """Take medians of 40 synchronized observations, rejecting frozen robot data."""
    batches = [streams.last("left/" + k, 64) for k in FIELDS]
    jaws = streams.last("left/gripper", 5)
    now = time.monotonic_ns() if now_ns is None else now_ns
    ts = batches[0].t_ns
    for batch in batches[1:]:
        ts = np.intersect1d(ts, batch.t_ns)
    ts = ts[-40:]
    if (
        len(ts) != 40
        or not 0 <= now - ts[-1] <= 100_000_000
        or not 0.16 <= (ts[-1] - ts[0]) / 1e9 <= 0.25
    ):
        raise ValueError("missing or stale synchronized arm samples")
    data = [b.data[np.searchsorted(b.t_ns, ts)] for b in batches]
    if not all(np.isfinite(a).all() for a in data):
        raise ValueError("nonfinite sensor data")
    clock, temp, pose, dq, raw, tcp, unfiltered = data
    robot = clock @ [1.0, 1e-9]
    if (
        np.any(np.diff(robot) <= 0)
        or np.max(np.diff(robot)) > 0.025
        or abs(np.ptp(robot) - np.ptp(ts) / 1e9) > 0.025
    ):
        raise ValueError("stalled or discontinuous controller timestamp")
    if np.min(temp) < 10 or np.max(temp) > 90:
        raise ValueError("implausible joint temperature")
    q = pose[:, 3:]
    norms = np.linalg.norm(q, axis=1)
    if np.max(abs(norms - 1)) > 0.001:
        raise ValueError("invalid flange orientation")
    q = q / norms[:, None]
    # Flange Z component of the tool weight, quaternion order wxyz.
    rzz = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)
    residual = raw[:, 2] + LEFT_GN01_KG * 9.81 * rzz
    width = None
    # GN01 can report is_moving continuously at a fixed width. Use the
    # observed width change, as in the gripper settling check in source.py.
    if (
        jaws.n == 5
        and 0 <= jaws.age_s(now) < 0.15
        and now - jaws.t_ns[0] < 400_000_000
        and np.isfinite(jaws.data[:, 0]).all()
        and np.ptp(jaws.data[:, 0]) < 0.0005
    ):
        width = float(np.median(jaws.data[:, 0]))
    speed = float(np.max(abs(dq)))
    joints = np.median(temp, axis=0)
    return {
        "t_s": float(ts[-1] / 1e9),
        "robot_s": float(robot[-1]),
        "joints_C": joints.tolist(),
        "mean_C": float(joints.mean()),
        "position_m": np.median(pose[:, :3], axis=0).tolist(),
        "quat": q[-1].tolist(),
        "width_m": width,
        "speed": speed,
        "static": speed < 0.02 and width is not None,
        "raw_z_N": float(np.median(raw[:, 2])),
        "extra_z_N": float(np.median(residual)),
        "tcp_z_N": float(np.median(tcp[:, 2])),
        "offset_N": float(np.median(residual - unfiltered[:, 2])),
    }


def observe(runtime):
    session = json.loads((runtime / "session.json").read_text())
    if (
        session.get("sim") is not False
        or session.get("rig") != "bimanual"
        or "flexiv:left" in session["arms_down"]
        or not 0 <= time.time() - session["heartbeat_ts"] < 10
    ):
        raise ValueError("no current physical bimanual session")
    # Pin the manifests to the session we just checked.
    run = session["run_id"]
    with Streams(runtime / run / "streams") as streams:
        return dict(run=run, **window(streams))


def matches(ref, row):
    return (
        row["static"]
        and abs(row["width_m"] - ref["width_m"]) <= 0.001
        and np.linalg.norm(np.subtract(row["position_m"], ref["position_m"])) <= 0.010
        and abs(np.dot(row["quat"], ref["quat"])) >= np.cos(np.deg2rad(0.5))
    )


def score(rows):
    """Choose a well-covered early pose by geometry alone. Never fit to test forces."""
    if not rows:
        return {"coverage": "no cool start"}
    origin = rows[0]["t_s"] + ORIGIN_DELAY_S
    parked = [r for r in rows if r["static"] and r["t_s"] >= origin]
    early = [r for r in parked if r["t_s"] <= origin + 900]
    if not early:
        return {"coverage": "no early stationary reference"}
    ref = max(
        early, key=lambda a: sum(matches(a, b) for b in parked if b["t_s"] > a["t_s"])
    )
    later = [b for b in parked if b["t_s"] > ref["t_s"] and matches(ref, b)]
    if not later:
        return {"coverage": "no later matched pose"}
    ages = np.array([r["t_s"] - origin for r in later])
    ref_age = ref["t_s"] - origin
    z = np.array([r["extra_z_N"] - ref["extra_z_N"] for r in later])
    dt = np.array([r["mean_C"] - ref["mean_C"] for r in later])
    expected = drift_since_reference_n(ages, ref_age)
    elapsed = ages - ref_age
    bins = np.unique(elapsed // 900)
    enough = elapsed[-1] >= 5400 and len(bins) >= 6 and dt[-1] >= 8 and len(later) >= 60

    def rms(x):
        return float(np.sqrt(np.mean(x**2)))

    return {
        "coverage": "sufficient" if enough else "inconclusive",
        "matched": len(later),
        "bins_15min": len(bins),
        "reference_age_s": float(ref_age),
        "span_min": float(elapsed[-1] / 60),
        "rise_C": float(dt[-1]),
        "unchanged_rms_N": rms(z),
        "elapsed_rms_N": rms(z - expected),
        "temperature_rms_N": rms(z - TEMP_SLOPE_N_PER_C * dt),
    }


def continuous(previous, row):
    gap = row["t_s"] - previous["t_s"]
    return (
        previous["run"] == row["run"]
        and 0 < gap <= MAX_GAP_S
        and abs(row["robot_s"] - previous["robot_s"] - gap) < 0.5
    )


def cool(row):
    return row["mean_C"] <= 28 and max(row["joints_C"]) <= 31


def write_json(file, data):
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    temp.replace(file)


def watch(runtime, output):
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = []
    deadline = time.monotonic() + 7 * 86400 - 60
    reason = "seven-day limit"
    while time.monotonic() < deadline:
        now = datetime.now(UTC).isoformat()
        status = {"updated_utc": now}
        try:
            row = dict(utc=now, **observe(runtime))
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            row = None
            status["skipped"] = str(e)
        if row is not None:
            status["mean_C"] = row["mean_C"]
        if len(rows) < 3:
            if row is None or not cool(row):
                rows.clear()
            else:
                if rows and not continuous(rows[-1], row):
                    rows.clear()
                rows.append(row)
                if len(rows) == 3:
                    with (output / "samples.jsonl").open("x") as f:
                        for sample in rows:
                            print(json.dumps(sample, allow_nan=False), file=f)
        elif row is None:
            if time.monotonic() - rows[-1]["t_s"] > MAX_GAP_S:
                reason = "lost fresh samples"
                break
        elif not continuous(rows[-1], row):
            reason = "session or clock discontinuity"
            break
        else:
            rows.append(row)
            with (output / "samples.jsonl").open("a") as f:
                print(json.dumps(row, allow_nan=False), file=f)
            if row["t_s"] - rows[0]["t_s"] >= CAPTURE_S:
                reason = "capture complete"
                break
        state = "collecting" if len(rows) >= 3 else "waiting for cool start"
        write_json(
            output / "status.json", dict(state=state, windows=len(rows), **status)
        )
        time.sleep(POLL_S)

    result = score(rows if len(rows) >= 3 else [])
    write_json(output / "summary.json", dict(reason=reason, **result))
    write_json(
        output / "status.json",
        dict(
            state="finished",
            reason=reason,
            updated_utc=datetime.now(UTC).isoformat(),
            **result,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    watch(args.runtime, args.output)
