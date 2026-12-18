"""Discover and read the control service's live streams by name.

The control service publishes one tiny JSON manifest per stream under
``<runtime_dir>/<run_id>/streams/`` (the *streams dir*). :class:`Streams`
resolves a logical name such as ``right/q`` or ``cam/static/left`` through that
directory and reads the stream's shared-memory ring.

Readers are opened on first use and kept. A producer that restarts recreates
its segment under the same name; :class:`Streams` notices (it re-checks each
open reader at most every ``recheck_s``) and transparently attaches to the new
one, so a long-running policy program survives an arm or camera respawn.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass

import numpy as np

from .ring import SHM_DIR
from .ring import RingFormatError
from .ring import RingNotReady
from .ring import RingReader
from .ring import Samples

_SAFE = re.compile(r"[^A-Za-z0-9_]+")

#: The session daemon's state file under the runtime dir.
SESSION_STATE_BASENAME = "session.json"


class StreamNotFound(KeyError):
    """No live stream is published under that name right now."""

    def __str__(self) -> str:  # KeyError would repr() the message
        return str(self.args[0]) if self.args else "stream not found"


@dataclass(frozen=True)
class StreamInfo:
    """One stream's published description (its manifest)."""

    name: str
    shm_name: str
    dim: int
    capacity: int
    dtype: str
    rate_hz: float | None
    pid: int
    sample_shape: tuple

    @classmethod
    def from_json(cls, d: dict) -> "StreamInfo":
        dim = int(d["dim"])
        return cls(
            name=str(d["name"]),
            shm_name=str(d["shm_name"]),
            dim=dim,
            capacity=int(d["capacity"]),
            dtype=str(d["dtype"]),
            rate_hz=None if d.get("rate_hz") is None else float(d["rate_hz"]),
            pid=int(d.get("pid", 0)),
            sample_shape=tuple(int(x) for x in d.get("sample_shape", [dim])),
        )


def _manifest_filename(name: str) -> str:
    return _SAFE.sub("_", name) + ".json"


def session_streams_dir(runtime_dir: str | os.PathLike) -> str:
    """The streams dir of the session daemon currently owning ``runtime_dir``.

    Reads the daemon's ``session.json``; raises :class:`FileNotFoundError` when
    no session is running there.
    """
    runtime_dir = os.path.abspath(os.path.expanduser(str(runtime_dir)))
    path = os.path.join(runtime_dir, SESSION_STATE_BASENAME)
    try:
        with open(path) as f:
            run_id = json.load(f).get("run_id")
    except (OSError, json.JSONDecodeError) as exc:
        raise FileNotFoundError(f"no running session found at {path}") from exc
    if not run_id:
        raise FileNotFoundError(f"{path} names no run")
    return os.path.join(runtime_dir, str(run_id), "streams")


class Streams:
    """Read live streams by logical name. Thread-safe."""

    def __init__(
        self,
        streams_dir: str | os.PathLike,
        *,
        shm_dir: str = SHM_DIR,
        recheck_s: float = 0.5,
    ) -> None:
        self.streams_dir = os.path.abspath(os.path.expanduser(str(streams_dir)))
        self._shm_dir = shm_dir
        self._recheck_s = float(recheck_s)
        self._lock = threading.Lock()
        #: name -> (info, reader, monotonic time of the last replacement check)
        self._open: dict[str, list] = {}

    @classmethod
    def open(cls, runtime_dir: str | os.PathLike, **kwargs) -> "Streams":
        """The streams of the session currently running under ``runtime_dir``.

        Works whenever a session daemon is up — no policy run is needed to
        *read* (e.g. to watch the arm while it idles).
        """
        return cls(session_streams_dir(runtime_dir), **kwargs)

    # -- discovery ----------------------------------------------------------------

    def names(self) -> list[str]:
        """Every stream published right now, sorted."""
        out: list[str] = []
        try:
            entries = os.listdir(self.streams_dir)
        except OSError:
            return out
        for entry in entries:
            if not entry.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.streams_dir, entry)) as f:
                    out.append(str(json.load(f)["name"]))
            except (OSError, json.JSONDecodeError, KeyError):
                continue  # racing a producer's atomic replace; next call sees it
        return sorted(out)

    def info(self, name: str) -> StreamInfo:
        """The manifest for ``name``; raises :class:`StreamNotFound`."""
        path = os.path.join(self.streams_dir, _manifest_filename(name))
        try:
            with open(path) as f:
                info = StreamInfo.from_json(json.load(f))
        except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
            raise StreamNotFound(f"stream {name!r} is not published") from exc
        if info.name != name:  # two names can sanitise to one filename
            raise StreamNotFound(f"stream {name!r} is not published")
        return info

    def has(self, name: str) -> bool:
        try:
            self.info(name)
        except StreamNotFound:
            return False
        return True

    def wait_for(self, names, timeout_s: float = 10.0, poll_s: float = 0.05) -> None:
        """Block until every stream in ``names`` is published and readable."""
        deadline = time.monotonic() + float(timeout_s)
        missing = list(names)
        while True:
            still: list[str] = []
            for name in missing:
                try:
                    self._reader(name)
                except StreamNotFound:
                    still.append(name)
            missing = still
            if not missing:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"streams not published within {timeout_s}s: {missing}")
            time.sleep(poll_s)

    # -- reading ------------------------------------------------------------------

    def last(self, name: str, k: int) -> Samples:
        """Up to the newest ``k`` samples of ``name``, oldest -> newest."""
        return self._reader(name).last(k)

    def latest(self, name: str) -> Samples:
        """The newest sample of ``name`` (``.n`` is 0 before the first one)."""
        return self._reader(name).last(1)

    def timestamps(self, name: str, k: int) -> np.ndarray:
        """Timestamps [ns] of up to the newest ``k`` samples of ``name``, oldest -> newest.

        No payload is copied, so this is the way to look for a particular capture
        in a camera stream before reading it.
        """
        return self._reader(name).timestamps(k)

    def frame_at(self, name: str, stamp_ns: int) -> np.ndarray | None:
        """Flat private frame at an exact monotonic timestamp, or None if unavailable."""
        reader = self._reader(name)
        if isinstance(reader, RingReader):
            return reader.frame_at(stamp_ns)
        # The simulator and frozen-sensor adapters use in-memory samples.
        batch = reader.last(self.info(name).capacity)
        indices = np.flatnonzero(batch.t_ns == stamp_ns)
        return batch.data[indices[-1]].copy() if indices.size else None

    def rate_hz(self, name: str, window: int = 50) -> float | None:
        """The rate ``name`` is actually being produced at, from its newest samples."""
        t_ns = self._entry(name)[1].timestamps(window)
        if t_ns.size < 2 or t_ns[-1] <= t_ns[0]:
            return None
        return (t_ns.size - 1) / ((int(t_ns[-1]) - int(t_ns[0])) / 1e9)

    def value(self, name: str, max_age_s: float | None = None) -> np.ndarray | None:
        """The newest sample as a flat ``(dim,)`` array, or None.

        None when the stream has no sample yet or — with ``max_age_s`` — when its
        newest sample is older than that (a stalled or dead producer).
        """
        return self._newest(self._entry(name)[1], max_age_s)

    def image(self, name: str, max_age_s: float | None = None) -> np.ndarray | None:
        """Newest camera sample in its published shape, or None if empty or stale.

        Use an exact registry name from streams.names(). A configured camera
        view such as static/depth is registered as cam/static/depth. For example,
        streams.image("cam/static/depth") returns (H, W) metric depth with NaNs
        for invalid pixels. streams.image("cam/static/left") returns (H, W, 3)
        RGB. Unknown names raise StreamNotFound. By default there is no age limit.
        """
        info, reader = self._entry(name)
        flat = self._newest(reader, max_age_s)
        return None if flat is None else flat.reshape(info.sample_shape)

    @staticmethod
    def _newest(reader: RingReader, max_age_s: float | None) -> np.ndarray | None:
        samples = reader.last(1)
        if not samples.n:
            return None
        if max_age_s is not None and samples.age_s() > max_age_s:
            return None
        return samples.newest

    # -- lifecycle ----------------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            opened, self._open = self._open, {}
        for _info, reader, _checked in opened.values():
            reader.close()

    def __enter__(self) -> "Streams":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- internals ----------------------------------------------------------------

    def _reader(self, name: str) -> RingReader:
        return self._entry(name)[1]

    def _entry(self, name: str) -> tuple:
        """``(info, reader)`` for ``name``, attaching or re-attaching as needed."""
        now = time.monotonic()
        with self._lock:
            slot = self._open.get(name)
            if slot is not None:
                if now - slot[2] < self._recheck_s:
                    return slot[0], slot[1]
                slot[2] = now
                if not slot[1].replaced():
                    return slot[0], slot[1]
                # Producer restarted (or went away): drop the frozen mapping.
                slot[1].close()
                del self._open[name]
            info = self.info(name)
            try:
                reader = RingReader(info.shm_name, shm_dir=self._shm_dir)
            except FileNotFoundError as exc:
                raise StreamNotFound(f"stream {name!r} has no live segment") from exc
            except RingNotReady as exc:
                raise StreamNotFound(f"stream {name!r} is still starting") from exc
            if reader.dim != info.dim or reader.dtype != np.dtype(info.dtype):
                found = f"dim {reader.dim} {reader.dtype}"
                reader.close()
                raise RingFormatError(
                    f"stream {name!r}: segment ({found}) does not match its manifest "
                    f"(dim {info.dim} {info.dtype})"
                )
            self._open[name] = [info, reader, now]
            return info, reader
