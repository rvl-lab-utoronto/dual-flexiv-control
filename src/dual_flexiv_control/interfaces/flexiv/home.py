"""Plan and follow a single operator-requested home using the rig planner."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass, replace
from multiprocessing.connection import Connection

import numpy as np

from ...configs import ControlCfg, ControlCoeffsCfg
from ...process import RateLimiter
from ...streams.stream import StreamReader
from .source import SafetyHalt

MAX_SAMPLE_AGE_S = 0.25
_MAX_VELOCITY = 0.3
_STATIONARY_RAD = 0.005
_TRACKING_RAD = 0.05
# The arm trails a moving joint target by about 0.2 s of travel under the eval joint
# impedance (measured on the rig 2026-12-22: 0.11 to 0.24 s per joint), which at the
# planned 0.3 rad/s is more than _TRACKING_RAD. The plan therefore waits for the arm:
# the next sample is sent only once it is within _PACE_RAD of the measured joints.
_PACE_RAD = 0.035
_STALL_S = 2.0
_SETTLE_RAD = 0.01


@dataclass(frozen=True)
class HomeCommand:
    """The worker owns the measured start, the plan and the entire motion."""

    q: tuple[float, ...]
    task: str
    workspace_file: str
    other_sides: tuple[str, ...]
    control: ControlCfg
    coeffs: ControlCoeffsCfg
    channel: Connection
    issued: float


def plan_home(side, command, positions, limits, dt):
    """Apply operator speed caps to the shared controller trajectory planner."""
    from ...tools.planning import controller_joint_path

    return controller_joint_path(
        side, command.q, positions=positions, controller_limits=limits,
        workspace_file=command.workspace_file, dt=dt, obstacles=(),
        max_velocity=min(command.coeffs.max_joint_vel, _MAX_VELOCITY),
        max_acceleration=min(command.coeffs.max_joint_acc, 0.5),
    )


def _peer_q(reader):
    sample = reader.latest()
    if (not sample.n or not 0 <= time.monotonic_ns() - sample.newest_t_ns <= MAX_SAMPLE_AGE_S * 1e9
            or not np.isfinite(sample.newest).all()):
        raise SafetyHalt(f"{reader.name} is stale or unavailable")
    return sample.newest


def move_home(side, source, command, registry, rate_hz, telemetry, stopped):
    """Plan before switching motion mode. Stream every TOPP-RA tick, including corners."""
    from ...tools.planning import check_measured_configuration
    from ...workspace_scene import revision

    with ExitStack() as stack:
        peers = {}
        for other in command.other_sides:
            entry = registry.get(f"{other}/q")
            if entry is None:
                raise SafetyHalt(f"{other} joint positions unavailable")
            peers[other] = StreamReader.attach(entry)
            stack.callback(peers[other].close)
        positions = {other: _peer_q(reader) for other, reader in peers.items()}
        initial = telemetry()
        positions[side] = np.asarray(initial.q, dtype=float).copy()
        stamp = tuple(initial.timestamp)
        limits = source.joint_limits()
        scene = revision(os.stat(command.workspace_file))
        # Keep publishing while the offline planner loads the meshes or searches.
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(plan_home, side, command, positions, limits, 1.0 / rate_hz)
            while not future.done():
                telemetry()
                wait([future], timeout=0.02)
            if stopped():
                return False
            rows, model = future.result()

        def observe():
            nonlocal stamp
            # A freshly published telemetry row can still contain an old RDK
            # packet. Never advance the trajectory on repeated measurements.
            until = time.monotonic() + 0.1
            while True:
                rs = telemetry()
                if source.fault():
                    raise SafetyHalt("robot fault during home")
                if tuple(rs.timestamp) > stamp:
                    stamp = tuple(rs.timestamp)
                    break
                if time.monotonic() >= until:
                    raise SafetyHalt("stale robot states during home")
                time.sleep(0.001)
            if revision(os.stat(command.workspace_file)) != scene:
                raise SafetyHalt("workspace calibration changed during home")
            for other, reader in peers.items():
                if np.max(np.abs(_peer_q(reader) - positions[other])) > _STATIONARY_RAD:
                    raise SafetyHalt(f"{other} arm moved during home")
            q = check_measured_configuration(model, rs.q)
            dq = np.asarray(rs.dq, dtype=float)
            if dq.shape != q.shape or not np.isfinite(dq).all():
                raise SafetyHalt("invalid joint speeds during home")
            return rs, np.max(np.abs(dq)) <= 0.02

        def check_start(rs, stationary, when):
            if not stationary:
                raise SafetyHalt("arm must be stationary before home")
            if (np.max(np.abs(rs.q - rows[0])) > _STATIONARY_RAD
                    or not np.array_equal(source.joint_limits(), limits)):
                raise SafetyHalt(f"joint positions or limits changed {when}")

        check_start(*observe(), "during planning")
        if stopped():
            return False
        if len(rows) == 1:
            return True
        if command.control.kind != "qpos" or command.control.mode != "NRT_JOINT_IMPEDANCE":
            raise SafetyHalt("home requires the joint impedance controller")
        command.channel.send((False, f"Moving {side} to the {command.task} home"))
        # start_control would bootstrap a separate, unchecked MoveJ.
        coeffs = replace(command.coeffs, max_joint_vel=min(command.coeffs.max_joint_vel, _MAX_VELOCITY))
        source.reconfigure_control(command.control, coeffs, switch_mode=True)
        rate = RateLimiter(rate_hz)
        rate.reset()
        # Waiting for the arm stretches the plan; an arm that stops following ends it sooner.
        deadline = time.monotonic() + 3.0 * len(rows) / rate_hz + 5.0
        index = 0
        advanced = time.monotonic()
        while not stopped():
            rs, stationary = observe()
            if time.monotonic() > deadline:
                raise SafetyHalt("timed out reaching the planned home")
            if index == 0:
                check_start(rs, stationary, "while entering control")
            target = rows[min(index, len(rows) - 1)]
            error = np.max(np.abs(target - rs.q))
            if index == len(rows) and stationary and error <= _SETTLE_RAD:
                return True
            if stopped():
                return False
            source.send_control(command.control, coeffs, {"q_d": target}, rs,
                                1.0 / rate_hz, planned=True, tolerance=_TRACKING_RAD)
            if index >= len(rows) - 1 or np.max(np.abs(rows[index + 1] - rs.q)) <= _PACE_RAD:
                index = min(index + 1, len(rows))
                advanced = time.monotonic()
            elif time.monotonic() - advanced > _STALL_S:
                raise SafetyHalt(f"the arm stopped following the planned home ({error:.3f} rad behind)")
            rate.sleep()
        return False
