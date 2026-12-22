"""Publish optional J7 estimates from the physical bimanual rig's read-only rings.

This process owns only each side's j7_drift, j7_load and wrench_tcp_j7.
It never opens a command channel, invokes the SDK, or changes the RDK schema.
"""

import argparse
import json
import logging
import math
import signal
import time
from contextlib import ExitStack
from pathlib import Path
from threading import Event

import numpy as np
from dfc_policy_client import Streams

from dual_flexiv_control.streams import StreamRegistry, StreamSpec, StreamWriter
from dual_flexiv_control.wrist_drift import J7_PROFILES, J7Drift, J7Load

LOG = logging.getLogger("j7")
BOOT_ID = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
SIGNALS = (
    "robot_timestamp",
    "temperature",
    "ft_sensor_raw",
    "flange_pose",
    "wrench_tcp_raw",
    "wrench_tcp",
    "dq",
)
MAX_GAP_S = 5.0
RESUME_S = 25.0
OFFSET_TOL_N = 0.001
CONFIRM_SAMPLES = 20


def physical_session(runtime):
    try:
        session = json.loads((runtime / "session.json").read_text())
        if (
            session.get("sim") is False
            and session["rig"] == "bimanual"
            and isinstance(session["arms_down"], list)
            and 0 <= time.time() - session["heartbeat_ts"] < 5
        ):
            return session
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def samples(streams, after_ns, side="left"):
    """Pair exact publisher stamps, even during a change of RDK producer."""
    profile = J7_PROFILES[side]
    rings = [streams.last(f"{side}/{key}", 64) for key in SIGNALS]
    stamps = rings[0].t_ns
    stamps = stamps[stamps > after_ns]
    for ring in rings[1:]:
        stamps = np.intersect1d(stamps, ring.t_ns, assume_unique=True)
    now = time.monotonic_ns()
    stamps = stamps[(stamps <= now) & (stamps > now - 250_000_000)]
    if not len(stamps):
        return
    clock, joints, raw, pose, unfiltered, wrench, dq = [
        ring.data[np.searchsorted(ring.t_ns, stamps)] for ring in rings
    ]
    # The controller removes tool gravity and its tare from the unfiltered
    # local reading. Their difference identifies a baseline change even
    # under load. Never use the magnitude of the measured force as a zero.
    q = pose[:, 3:]
    rzz = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)
    offset = raw[:, 2] + profile.mass_kg * 9.81 * rzz - unfiltered[:, 2]
    speed = np.max(np.abs(dq), axis=1)
    valid = (np.abs(np.sum(q * q, axis=1) - 1) < 0.001) & np.isfinite(wrench).all(
        axis=1
    )
    for i in np.flatnonzero(valid):
        yield (
            int(stamps[i]),
            clock[i, 0] + clock[i, 1] * 1e-9,
            joints[i, 6],
            offset[i],
            wrench[i],
            speed[i],
        )


class Monitor:
    """Keep history through launches and tares. Discard unverified references."""

    def __init__(self, side="left"):
        self.side = side
        self.reset()
        self.model_id = f"bimanual/{side}/{self.model.profile.serial}/Flexiv-GN01/j7-v2"

    def reset(self):
        self.model = J7Drift(self.side)
        self.robot_s = None
        self.restoring = False
        self.offset = None
        self.pending = False
        self.done_s = None
        self.confirm = []
        self.mismatch = 0
        self.verify = 0
        self.load = J7Load()
        self.load_status = (J7Load.UNKNOWN, 0.0, 0.0, 0.0)

    def observe_zero(self, status, now_s):
        # A new session starts with no event. Absence of an event is neither
        # a failed tare nor evidence that a new reference exists.
        if status is None and not self.pending:
            return
        if status != "done":
            self.model.reference_c = self.offset = None
            self.verify = 0
            self.pending = status == "running"
            self.done_s = None
            self.confirm.clear()
        elif self.pending and self.done_s is None:
            self.done_s = now_s

    def update(self, stamp_ns, robot_s, j7_c, offset, wrench, speed=math.nan):
        if (
            not 10 <= j7_c <= 90
            or not math.isfinite(robot_s)
            or not math.isfinite(offset)
            or not np.isfinite(wrench).all()
        ):
            return None
        t = stamp_ns * 1e-9
        if self.robot_s is not None:
            delta = robot_s - self.robot_s
            if delta == 0:
                # RDK may republish a cached state with new host timestamps.
                return None
            gap = t - self.model.time_s
            limit = RESUME_S if self.restoring else MAX_GAP_S
            if gap <= 0 or gap > limit or delta < 0 or abs(delta - gap) > 0.5:
                LOG.warning(
                    "%s clock discontinuity, dropping its J7 history and reference",
                    self.side,
                )
                self.reset()
        self.restoring = False
        self.model.update(t, j7_c)
        self.robot_s = robot_s
        # A fresh running -> done transition is mandatory. Require a stable
        # offset after success, without resetting the temperature integrator.
        if self.pending and self.done_s is not None and t > self.done_s + 2:
            self.pending = False
        if self.pending and self.done_s is not None and t >= self.done_s:
            if self.confirm and abs(offset - self.confirm[0]) > OFFSET_TOL_N:
                self.confirm.clear()
            self.confirm.append(offset)
            if len(self.confirm) >= CONFIRM_SAMPLES:
                self.offset = float(np.median(self.confirm))
                self.model.mark_zero()
                self.pending = False
                self.mismatch = 0
                LOG.info(
                    "Observed successful %s zero at filtered J7 %.3f C",
                    self.side,
                    self.model.filtered_c,
                )
        valid = self.offset is not None and abs(offset - self.offset) <= OFFSET_TOL_N
        if self.offset is not None:
            self.mismatch = 0 if valid else self.mismatch + 1
            if self.mismatch >= 3 or (self.verify and not valid):
                LOG.warning(
                    "Unexpected change in %s controller offset, dropping reference",
                    self.side,
                )
                self.model.reference_c = self.offset = None
                self.verify = 0
            elif self.verify:
                self.verify -= 1
                valid = self.verify == 0
                if valid:
                    LOG.info(
                        "Verified saved %s J7 reference at %.3f C",
                        self.side,
                        self.model.reference_c,
                    )
        corrected = self.model.corrected(wrench) if valid else None
        if corrected is None or not math.isfinite(speed):
            if self.load.last_s is not None:
                self.load = J7Load()
            self.load_status = (J7Load.UNKNOWN, 0.0, 0.0, 0.0)
        else:
            previous = self.load_status[0]
            self.load_status = self.load.update(t, corrected[2], speed)
            if (
                self.load_status[0] == J7Load.PERSISTENT
                and previous != J7Load.PERSISTENT
            ):
                LOG.warning(
                    "Sustained %s wrist load (corrected Z %.3f N). Check for "
                    "contact or a changed baseline before assuming zero load.",
                    self.side,
                    self.load_status[1],
                )
        status = np.array(
            [
                float(valid),
                self.model.filtered_c,
                self.model.reference_c if valid else 0.0,
                self.model.shift_n if valid else 0.0,
            ]
        )
        return status, corrected

    def checkpoint(self, path, run_id):
        """Persist thermal history independently of a verified controller tare."""
        # Record even an empty history after disconnect. Removing the file
        # would allow a fast restart to load the pre-migration left reference.
        trusted = self.offset is not None and not self.mismatch and not self.verify
        data = {
            "boot_id": BOOT_ID,
            "model_id": self.model_id,
            "run_id": run_id,
            "time_s": self.model.time_s,
            "robot_s": self.robot_s,
            "filtered_c": self.model.filtered_c,
            "last_c": self.model.last_c,
            "reference_c": self.model.reference_c if trusted else None,
            "offset": self.offset if trusted else None,
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, allow_nan=False))
        tmp.replace(path)

    def restore(self, path, run_id):
        """Verify short interruptions with boot, host and robot clocks and tare."""
        if not path.exists():
            return
        info = json.loads(path.read_text())
        if (
            info["time_s"] is None
            or not 0 <= time.monotonic() - info["time_s"] < RESUME_S
        ):
            return
        same_run = info["run_id"] == run_id
        if "boot_id" not in info:
            # The original per-run format existed only for the left GN01.
            if self.side != "left" or not same_run or "model_id" in info:
                return
        elif info["boot_id"] != BOOT_ID or info["model_id"] != self.model_id:
            return
        if not all(10 <= info[k] <= 90 for k in ("last_c", "filtered_c")):
            return
        if not math.isfinite(info["robot_s"]):
            return
        reference, offset = info["reference_c"], info["offset"]
        if reference is not None and (
            not 10 <= reference <= 90 or not math.isfinite(offset)
        ):
            return
        if (reference is None) != (offset is None):
            return
        self.model.update(info["time_s"], info["last_c"])
        self.model.filtered_c = info["filtered_c"]
        self.robot_s = info["robot_s"]
        self.restoring = True
        # A controller without a tare also reports zero offset. Such an
        # ambiguous fingerprint cannot authenticate a different session.
        if reference is not None and (same_run or abs(offset) > OFFSET_TOL_N):
            self.model.reference_c = reference
            self.offset = offset
            self.verify = CONFIRM_SAMPLES
        LOG.info(
            "Loaded recent %s J7 history, verifying controller clock and offset",
            self.side,
        )


class ArmPublisher:
    """One side owns its history, validity, source cursor and output rings."""

    def __init__(self, side, runtime, registry, stack):
        self.side = side
        self.run = registry.run_id
        self.monitor = Monitor(side)
        self.checkpoint = runtime / f"j7-history-{side}.json"
        source = self.checkpoint
        if side == "left" and not source.exists():
            # Migrate only the old left publisher's checkpoints.
            source = runtime / "j7-history.json"
            if not source.exists():
                source = registry.root / "j7-history.json"
        try:
            self.monitor.restore(source, self.run)
        except (KeyError, TypeError, ValueError, OSError):
            LOG.warning("Ignoring invalid %s J7 checkpoint", side)

        def output(signal, size):
            name = f"{side}/{signal}"
            writer = StreamWriter.create(
                StreamSpec(name, size, 4096, rate_hz=200.0), self.run, registry
            )
            stack.callback(writer.unlink)
            stack.callback(writer.close)
            stack.callback(registry.remove, name)
            return writer

        self.drift = output("j7_drift", 4)
        self.load = output("j7_load", 4)
        self.estimate = output("wrench_tcp_j7", 6)
        self.last = int((self.monitor.model.time_s or 0) * 1e9)
        self.saved_at = time.monotonic()
        self.next_log_ns = 0
        self.down = False
        stack.callback(self.save)
        LOG.info("Observing %s GN01 in %s", side, self.run)

    def save(self):
        try:
            self.monitor.checkpoint(self.checkpoint, self.run)
        except OSError:
            LOG.warning("Could not save %s J7 checkpoint", self.side)
        self.saved_at = time.monotonic()

    def invalidate(self):
        # Revoke immediately even if the arm has stopped publishing. Never
        # replay queued readings from before a disconnect or tare.
        self.last = time.monotonic_ns()
        self.drift.write((0, self.monitor.model.filtered_c or 0, 0, 0), self.last)
        self.load.write((J7Load.UNKNOWN, 0, 0, 0), self.last)

    def poll(self, streams, state):
        monitor = self.monitor
        if f"flexiv:{self.side}" in state["arms_down"]:
            if not self.down:
                self.down = True
                monitor.reset()
                self.invalidate()
                self.save()
            return
        if self.down:
            self.down = False
            self.last = time.monotonic_ns()
        previous_reference = monitor.model.reference_c
        monitor.observe_zero(
            (state.get("force_zero") or {}).get("status"), time.monotonic()
        )
        if previous_reference is not None and monitor.model.reference_c is None:
            self.invalidate()
        try:
            for sample in samples(streams, self.last, self.side):
                self.last = sample[0]
                result = monitor.update(*sample)
                if result is None:
                    continue
                status, corrected = result
                self.drift.write(status, self.last)
                self.load.write(monitor.load_status, self.last)
                if corrected is not None:
                    self.estimate.write(corrected, self.last)
                # Full-rate archives only cover launches. Retain sparse
                # filter anchors in the journal for between-launch gaps.
                if self.last >= self.next_log_ns:
                    LOG.info(
                        "%s t_ns=%d J7=%.2f smoothed=%.5f reference=%s "
                        "offset_N=%.5f corrected_z_N=%s load_state=%d",
                        self.side,
                        self.last,
                        sample[2],
                        status[1],
                        monitor.model.reference_c,
                        sample[3],
                        None if corrected is None else round(float(corrected[2]), 5),
                        monitor.load_status[0],
                    )
                    self.next_log_ns = self.last + 60_000_000_000
        except (OSError, KeyError, ValueError, IndexError):
            # A missing producer on one arm must not stall the other.
            pass
        if (
            previous_reference != monitor.model.reference_c
            or time.monotonic() - self.saved_at >= 10
        ):
            self.save()


def publish(runtime, session, stop):
    run = session["run_id"]
    registry = StreamRegistry(runtime, run)
    with ExitStack() as stack:
        streams = stack.enter_context(Streams(registry.dir))
        arms = [ArmPublisher(side, runtime, registry, stack) for side in J7_PROFILES]
        while not stop.is_set():
            state = physical_session(runtime)
            if state is None or state["run_id"] != run:
                break
            for arm in arms:
                arm.poll(streams, state)
            stop.wait(0.02)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    runtime = parser.parse_args().runtime
    logging.basicConfig(level=logging.INFO)
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    while not stop.is_set():
        state = physical_session(runtime)
        if state is not None:
            publish(runtime, state, stop)
        stop.wait(1.0)


if __name__ == "__main__":
    main()
