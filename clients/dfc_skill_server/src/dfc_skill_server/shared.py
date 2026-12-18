"""Pass a fixed set of telemetry rings to one local policy worker at startup.

The host selects names from the resolved launch, opens them read-only and
passes one descriptor per distinct ring. The worker never mounts the registry
or the host's /dev/shm. There is no socket traffic for subsequent reads.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import socket
import time
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import asdict, replace

from dfc_policy_client import RingFormatError, RingReader, StreamInfo, StreamNotFound, Streams
from dual_flexiv_control.policy_streams import PolicyStreamError

# Two arms with J7 estimates and three devices with every camera view need 73.
_MAX_RINGS = 96
_MAX_METADATA = 64 * 1024


def _map(fd: int, info: StreamInfo) -> RingReader:
    if (fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE) != os.O_RDONLY:
        raise ValueError(f"{info.name} requires a read-only descriptor")
    reader = RingReader.from_fd(fd, info.name)
    if (reader.capacity != info.capacity or reader.dim != info.dim
            or reader.dtype != info.dtype or math.prod(info.sample_shape) != reader.dim
            or not info.sample_shape or min(info.sample_shape) <= 0):
        reader.close()
        raise RingFormatError(f"{info.name} segment does not match its manifest")
    return reader


def _views(cameras, depth):
    return {name for group in (cameras, depth) if group
            for name in (group.values() if isinstance(group, Mapping) else group)}


def sensor_names(sides, cameras=(), depth=None) -> set[str]:
    """Allowed sensor rings for this launch, whether or not currently published."""
    from dual_flexiv_control.cameras import CAMERA_VIEWS, STEREO_CALIBRATION
    from dual_flexiv_control.proprio import FULL_RATE_PROPRIO_SIGNALS, GRIPPER_STATE_SIGNAL

    sides = set(sides)
    if not sides or not sides <= {"left", "right"}:
        raise ValueError("invalid arm selection")
    devices = {"static", *(f"wrist_{side}" for side in sides)}
    views = (*CAMERA_VIEWS, STEREO_CALIBRATION)
    for name in _views(cameras, depth):
        if (not isinstance(name, str) or not re.fullmatch(r"cam/\w+/\w+", name)
                or name.rsplit("/", 1)[1] not in views):
            raise ValueError("invalid camera selection")
        devices.add(name.split("/")[1])
    # J7 estimates are optional host signals, separate from the recorded RDK fields.
    signals = (*FULL_RATE_PROPRIO_SIGNALS, GRIPPER_STATE_SIGNAL, "joint_limits", "status",
               "wrench_tcp_j7", "j7_drift", "j7_load")
    sensors = {f"{side}/{signal}" for side in sides for signal in signals}
    sensors.update(f"cam/{device}/{view}" for device in devices for view in views)
    return sensors


class _SensorStreams(Streams):
    """Borrow a native episode's readers without exposing unrelated streams."""

    def __init__(self, streams, allowed):
        self._source = streams
        self._allowed = allowed

    def names(self):
        names = self._source.names
        return sorted(self._allowed.intersection(names() if callable(names) else names))

    def _check(self, name):
        if name not in self._allowed:
            raise StreamNotFound(f"stream {name!r} is unavailable")

    def _entry(self, name):
        self._check(name)
        return self._source._entry(name)

    def info(self, name):
        self._check(name)
        return replace(self._source.info(name), shm_name="", pid=0)

    def close(self):
        # The episode owns the underlying mappings, including across skill swaps.
        pass


def sensor_streams(streams: Streams, sides, cameras=(), depth=None) -> Streams:
    """Non-owning, filtered stream view for native code or frozen snapshot selection."""
    return _SensorStreams(streams, sensor_names(sides, cameras, depth))


def send_streams(sock: socket.socket, streams: Streams, sides, cameras, depth,
                 *, require_views: bool = True) -> None:
    """Pass the shared sensor set. Only live execution requires every declared view."""
    sides = set(sides)
    views = _views(cameras, depth)
    sensors = sensor_streams(streams, sides, views)
    required = {f"{side}/q" for side in sides}
    if require_views:
        required.update(views)
    _send_selected(sock, streams, required, set(sensors.names()) - required)


def send_workspace_streams(sock: socket.socket, streams: Streams, sides, cameras, depth=None) -> None:
    """Allow inspection to diagnose a missing camera even if execution cannot start."""
    send_streams(sock, streams, sides, cameras, depth, require_views=False)


def _send_selected(sock, streams, required, optional):
    if len(required) + len(optional) > _MAX_RINGS:
        raise ValueError("too many streams")
    metadata, fds = [], []
    with ExitStack() as stack:
        for name in sorted(required | optional):
            try:
                info = streams.info(name)
                segment = info.shm_name.removeprefix("/")
                if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", segment):
                    raise ValueError(f"invalid shared-memory name for {name}")
                fd = os.open(os.path.join(streams._shm_dir, segment),
                             os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except (StreamNotFound, FileNotFoundError):
                if name in required:
                    raise StreamNotFound(f"missing required stream {name!r}") from None
                continue
            stack.callback(os.close, fd)
            _map(fd, info).close()  # verify this exact descriptor before exporting it
            metadata.append({**asdict(info), "shm_name": "", "pid": 0})
            fds.append(fd)
        raw = json.dumps(metadata, allow_nan=False).encode()
        if len(raw) > _MAX_METADATA:
            raise ValueError("stream manifest too large")
        if socket.send_fds(sock, [b"R"], fds) != 1:
            raise ConnectionError("could not send stream descriptors")
        sock.sendall(len(raw).to_bytes(4, "big") + raw)


def _read(sock, size):
    data = bytearray()
    while len(data) < size:
        part = sock.recv(size - len(data))
        if not part:
            raise ConnectionError("incomplete stream manifest")
        data.extend(part)
    return data


class _MappedStreams(Streams):
    """Use the normal stream reads against only the received descriptors."""

    def __init__(self):
        self.rings = {}

    def names(self):
        return sorted(self.rings)

    def _entry(self, name):
        try:
            return self.rings[name]
        except KeyError:
            raise StreamNotFound(f"stream {name!r} is unavailable") from None

    def info(self, name):
        return self._entry(name)[0]

    def close(self):
        for _, reader in self.rings.values():
            reader.close()
        self.rings.clear()


class _DepthView:
    """PolicyStreamReader interface sharing the observation reader's mappings."""

    def __init__(self, streams, depth):
        self.streams = streams
        self.names = dict(depth)
        self.keys = tuple(depth)

    def _name(self, key):
        try:
            return self.names[key]
        except KeyError:
            raise PolicyStreamError(f"stream {key!r} was not requested") from None

    def age_s(self, key):
        stamps = self.streams.timestamps(self._name(key), 1)
        return (time.monotonic_ns() - int(stamps[-1])) / 1e9 if stamps.size else None

    def read(self, key, max_age_s=1.0):
        image = self.streams.image(self._name(key), max_age_s=max_age_s)
        if image is None:
            raise PolicyStreamError(f"stream {key!r} is stale or has not published a sample")
        return image

    def close(self):
        # The worker owns the shared mappings for the full episode.
        pass


def receive_streams(sock: socket.socket, depth: dict):
    """Worker only. Return (observation streams, depth reader or None).

    The caller closes the observation streams at episode end. If a producer
    restarts, the old mapping freezes and existing freshness checks reject it.
    """
    marker, fds, flags, _ = socket.recv_fds(sock, 1, _MAX_RINGS)
    mapped = _MappedStreams()
    try:
        if marker != b"R" or not fds or flags & socket.MSG_CTRUNC:
            raise ValueError("missing or truncated stream descriptors")
        size = int.from_bytes(_read(sock, 4), "big")
        if not 0 < size <= _MAX_METADATA:
            raise ValueError("invalid stream manifest size")
        metadata = json.loads(_read(sock, size))
        if not isinstance(metadata, list) or len(metadata) != len(fds):
            raise ValueError("stream manifest does not match descriptors")
        for item, fd in zip(metadata, fds):
            info = StreamInfo.from_json(item)
            if info.name in mapped.rings:
                raise ValueError(f"duplicate stream {info.name!r}")
            mapped.rings[info.name] = (info, _map(fd, info))
        if set(depth.values()) - mapped.rings.keys():
            raise StreamNotFound("missing requested depth stream")
        return mapped, _DepthView(mapped, depth) if depth else None
    except BaseException:
        mapped.close()
        raise
    finally:
        for fd in fds:
            os.close(fd)
