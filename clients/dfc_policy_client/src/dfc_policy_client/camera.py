"""Consistent camera snapshots for the skill and program servers."""

import time

import numpy as np


class StaleObservation(RuntimeError):
    """Joint or camera data is missing or too old to act on."""


class CameraPairUnavailable(StaleObservation):
    """A multi-view capture could not be read with identical timestamps."""


def _capture(streams, names):
    if len(names) == 1:
        sample = streams.latest(names[0])
        if not sample.n:
            raise StaleObservation(f"no frame yet from {names}")
        return int(sample.t_ns[-1]), [sample.data[-1].copy()]

    # Device views publish sequentially. Match metadata first, then copy just
    # one payload per eye. Retry a racing publication or recycled ring slot
    # without waiting for the next camera tick or accepting mismatched views.
    exact = getattr(streams, "frame_at", None)
    for _ in range(3):
        if exact is not None:
            stamps = [streams.timestamps(name, streams.info(name).capacity) for name in names]
        else:
            # Recorded and in-memory adapters may only implement last().
            batches = [streams.last(name, 16) for name in names]
            stamps = [s.t_ns for s in batches]
        if any(not len(t) for t in stamps):
            continue
        common = set(stamps[0]).intersection(*stamps[1:])
        if not common:
            continue
        stamp = int(max(common))
        if exact is not None:
            frames = [exact(name, stamp) for name in names]
            if any(frame is None for frame in frames):
                continue
        else:
            frames = [s.data[np.flatnonzero(s.t_ns == stamp)[-1]].copy() for s in batches]
        return stamp, frames
    if any(not len(t) for t in stamps):
        raise StaleObservation(f"no frame yet from {names}")
    raise CameraPairUnavailable(f"no capture shared by {names} in recent frames "
                                f"(newest timestamps ns: {[int(t[-1]) for t in stamps]})")


def camera_frames(streams, cameras, max_age_s):
    """Select the newest exact capture per device and check age after all copies."""
    groups = {}
    for name in cameras:
        groups.setdefault(name.rpartition("/")[0], []).append(name)
    out, stamps = {}, {}
    for names in groups.values():
        stamp, frames = _capture(streams, names)
        for name, frame in zip(names, frames):
            out[name] = frame.reshape(streams.info(name).sample_shape)
            stamps[name] = stamp
    now_ns = time.monotonic_ns()
    for name, stamp in stamps.items():
        if now_ns - stamp > max_age_s * 1e9:
            raise StaleObservation(f"camera {name} is stale")
    return {name: out[name] for name in cameras}
