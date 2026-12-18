"""Archive the launch's sensor history for a check with no live descriptors."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, replace

import numpy as np

from dfc_policy_client import Samples, StreamInfo, StreamNotFound

from .shared import _MAX_METADATA, _MAX_RINGS, _MappedStreams, sensor_streams

_MANIFEST = "sensors.manifest"
_MAX_BYTES = 64 << 20
_HISTORY = 256


def save_sensors(obs, streams, sides, cameras, depth, *, simulation=False, snapshot_ns=None) -> None:
    """Add only numeric arrays and a sanitized JSON manifest to an NPZ observation."""
    selected = sensor_streams(streams, sides, cameras, depth)
    # Simulate arm telemetry, but preserve the static controller bounds for planning.
    names = [n for n in selected.names() if not simulation or n.startswith("cam/") or n.endswith("/joint_limits")]
    if len(names) > _MAX_RINGS:
        raise ValueError("too many streams for frozen observation")
    entries = []
    remaining = _MAX_BYTES
    for name in names:
        try:
            info = selected.info(name)
            count = min(info.capacity, 1 if name.startswith("cam/") or name.endswith("/joint_limits") else _HISTORY)
            # Bound payload, timestamps and sequence numbers before copying the ring.
            if count * (info.dim * np.dtype(info.dtype).itemsize + 16) > remaining:
                raise ValueError("frozen sensor history exceeds 64 MiB")
            samples = selected.last(name, count)
        except StreamNotFound:
            if name.endswith("/joint_limits"):
                raise
            continue  # Producer vanished between discovery and the snapshot.
        remaining -= samples.data.nbytes + samples.t_ns.nbytes + samples.seq.nbytes
        if remaining < 0 or samples.data.dtype.hasobject:
            raise ValueError("invalid frozen sensor payload")
        key = f"sensors.{len(entries)}"
        obs[key] = samples.data
        obs[f"{key}.t_ns"] = samples.t_ns
        obs[f"{key}.seq"] = samples.seq
        entries.append({**asdict(info), "overrun": samples.overrun})
    if snapshot_ns is None:
        snapshot_ns = time.monotonic_ns()
    manifest = json.dumps({"snapshot_ns": snapshot_ns, "entries": entries}, allow_nan=False)
    if len(manifest) > _MAX_METADATA:
        raise ValueError("frozen sensor manifest too large")
    obs[_MANIFEST] = manifest


@dataclass(frozen=True)
class _Snapshot(Samples):
    """Array-backed reader whose clock stays at the instant of capture."""

    snapshot_ns: int = 0

    def age_s(self, now_ns=None):
        return super().age_s(self.snapshot_ns if now_ns is None else now_ns)

    def timestamps(self, k):
        return self.t_ns[max(0, self.n - k):].copy()

    def last(self, k):
        start = max(0, self.n - k)
        return replace(self, data=self.data[start:].copy(), t_ns=self.t_ns[start:].copy(),
                       seq=self.seq[start:].copy(), overrun=self.overrun and k > self.n)

    def close(self):
        pass


def save_recorded_cameras(obs, captures, sides, stamp, frame_index):
    """Expose the archived camera frame to robot.sensors on the original clock."""
    streams = _MappedStreams()
    for name, (image, captured) in captures.items():
        if not 0 < captured <= stamp:
            raise ValueError("Camera timestamp outside frozen observation")
        info = StreamInfo(name, "", image.size, 1, str(image.dtype), None, 0, image.shape)
        sample = _Snapshot(image.reshape(1, -1), np.array([captured], np.int64),
                           np.array([frame_index], np.int64), snapshot_ns=stamp)
        streams.rings[name] = info, sample
    save_sensors(obs, streams, sides, tuple(captures), {}, simulation=True, snapshot_ns=stamp)


def load_sensors(obs):
    """Reconstruct the normal stream API, or return None for older observations."""
    if _MANIFEST not in obs:
        return None
    manifest = json.loads(str(obs[_MANIFEST]))
    streams = _MappedStreams()
    streams.snapshot_ns = int(manifest["snapshot_ns"])
    for i, entry in enumerate(manifest["entries"]):
        info = StreamInfo.from_json(entry)
        key = f"sensors.{i}"
        sample = _Snapshot(obs[key], obs[f"{key}.t_ns"], obs[f"{key}.seq"],
                           entry["overrun"], streams.snapshot_ns)
        for data in (sample.data, sample.t_ns, sample.seq):
            data.setflags(write=False)
        streams.rings[info.name] = (info, sample)
    return streams
