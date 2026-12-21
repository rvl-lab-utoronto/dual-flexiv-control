"""A single simulation produces and consumes these streams in the same worker."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from dfc_policy_client import Samples, StreamInfo

from .shared import _MAX_RINGS, _MappedStreams

_CAPACITY = 4096  # Matches the arm's full-rate telemetry rings.
_J7_ALIASES = {f"{side}/wrench_tcp": f"{side}/wrench_tcp_j7" for side in ("left", "right")}


@dataclass
class _Clock:
    now_ns: int
    count: int = 0


@dataclass(frozen=True, kw_only=True)
class _SimSamples(Samples):
    """Even a batch held across yields ages according to simulation time."""

    _clock: _Clock

    def age_s(self, now_ns=None):
        return super().age_s(self._clock.now_ns if now_ns is None else now_ns)


class _Reader:
    """Ring reader for a generated signal or a single, unchanging camera capture."""

    def __init__(self, clock, data, stamps, frozen_seq=None):
        self._clock = clock
        self._data = data.view()
        self._data.setflags(write=False)
        self._stamps = stamps.view()
        self._stamps.setflags(write=False)
        self._frozen_seq = None
        if frozen_seq is not None:
            self._frozen_seq = frozen_seq.view()
            self._frozen_seq.setflags(write=False)

    def _selection(self, k):
        if self._frozen_seq is not None:
            slots = np.arange(min(max(0, k), len(self._frozen_seq)), dtype=np.int64)
            return slots, self._frozen_seq[slots]
        end = self._clock.count
        n = min(max(0, k), end, _CAPACITY)
        seq = np.arange(end - n, end, dtype=np.int64)
        return seq % _CAPACITY, seq

    def timestamps(self, k):
        slots, _ = self._selection(k)
        return self._stamps[slots]

    def last(self, k):
        slots, seq = self._selection(k)
        # Advanced indexing copies the requested samples out of the rolling buffer.
        return _SimSamples(self._data[slots], self._stamps[slots], seq, _clock=self._clock)

    def close(self):
        pass


class _OnDemand:
    """Ring reader for a stream made only when it is read, such as a rendered camera.

    ``fetch(k, payload)`` returns the newest ``k`` samples as ``(data, t_ns, seq)``,
    oldest first; without ``payload`` the data may be empty.
    """

    def __init__(self, clock, fetch):
        self._clock, self._fetch = clock, fetch

    def timestamps(self, k):
        return self._fetch(k, False)[1]

    def last(self, k):
        data, stamps, seq = self._fetch(k, True)
        return _SimSamples(data, stamps, seq, _clock=self._clock)

    def close(self):
        pass


class SimSensors:
    """Publish one aligned tick via append(). Give only .streams to the skill.

    Start at the frozen scene's capture clock when available. Camera ages then
    advance relative to that scene. Preserve static controller limits but
    never import measured arm or force samples.
    """

    def __init__(self, rate_hz, frozen=None, origin_ns=0):
        self._rate = float(rate_hz)
        if not math.isfinite(self._rate) or not 0 < self._rate <= 1e9:
            raise ValueError("invalid simulation sensor rate")
        self._origin = int(frozen.snapshot_ns) if frozen is not None else int(origin_ns)
        self._clock = _Clock(self._origin)
        self._stamps = np.zeros(_CAPACITY, dtype=np.int64)
        self._buffers = {}
        self.streams = _MappedStreams()
        # Hardware and frozen streams must have explicit, aligned drift status.
        self.streams._simulated_j7 = True
        self.streams.snapshot_ns = self._origin
        if frozen is not None:
            for name in frozen.names():
                if name.startswith("cam/") or name.endswith("/joint_limits"):
                    info = replace(frozen.info(name), shm_name="", pid=0, capacity=1)
                    sample = frozen.latest(name)
                    reader = _Reader(self._clock, sample.data, sample.t_ns, sample.seq)
                    self.streams.rings[name] = info, reader

    def on_demand(self, info: StreamInfo, fetch) -> None:
        """Add a stream whose samples ``fetch(k, payload)`` produces when a skill reads it."""
        if info.name in self.streams.rings or info.name in self._buffers:
            raise ValueError(f"sensor {info.name!r} already exists")
        if len(self.streams.rings) >= _MAX_RINGS:
            raise ValueError("invalid number of simulated signals")
        self.streams.rings[info.name] = info, _OnDemand(self._clock, fetch)

    def append(self, values: dict[str, np.ndarray]) -> None:
        """The first complete tick defines a fixed set of finite arm vectors."""
        if not values or len(values) + sum(name in values for name in _J7_ALIASES) > _MAX_RINGS:
            raise ValueError("invalid number of simulated signals")
        for name, alias in _J7_ALIASES.items():
            if alias in values:
                raise ValueError(f"{alias} is derived from the simulated {name}")
        if self._buffers and values.keys() != self._buffers.keys():
            raise ValueError("simulated signals changed during rollout")
        samples = {}
        for name, value in values.items():
            v = np.asarray(value)
            if name in self.streams.rings and name not in self._buffers:
                raise ValueError(f"cannot replace frozen sensor {name!r}")
            if (not isinstance(name, str) or not name.startswith(("left/", "right/"))
                    or v.ndim != 1 or not 1 <= v.size <= 14 or v.dtype.kind not in "fiu"
                    or (self._buffers and v.size != self._buffers[name].shape[1])):
                raise ValueError(f"invalid simulated signal or shape for {name!r}")
            samples[name] = np.asarray(v, dtype=np.float64)
        if not np.isfinite(np.concatenate(tuple(samples.values()))).all():
            raise ValueError("simulated signals must be finite")

        if not self._buffers:
            for name, v in samples.items():
                info = StreamInfo(name, "", v.size, _CAPACITY, "float64", self._rate, 0, v.shape)
                buf = self._buffers[name] = np.zeros((_CAPACITY, v.size))
                self.streams.rings[name] = info, _Reader(self._clock, buf, self._stamps)
            # The simulated wrench has no thermal bias. Expose the same read-only
            # history under both names without importing any hardware state.
            for name, alias in _J7_ALIASES.items():
                if name in samples:
                    info, reader = self.streams.rings[name]
                    self.streams.rings[alias] = replace(info, name=alias), reader

        step = self._clock.count
        slot = step % _CAPACITY
        stamp = self._origin + round(step * 1e9 / self._rate)
        self._stamps[slot] = stamp
        for name, v in samples.items():
            self._buffers[name][slot] = v
        self.streams.snapshot_ns = self._clock.now_ns = stamp
        self._clock.count += 1
