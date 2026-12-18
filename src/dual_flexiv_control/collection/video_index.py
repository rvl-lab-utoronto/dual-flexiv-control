"""Temporary capture-time index for the recorder's own streaming MP4s."""

from __future__ import annotations

from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
from queue import Full, Queue
import re
import stat
import struct
import threading

log = logging.getLogger(__name__)
_LAUNCH = re.compile(r"[0-9a-f]{32}")


@contextmanager
def _publish(directory, name, initial):
    """Publish a complete header and first row without following or replacing links."""
    parent = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(parent)
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise PermissionError("live video index requires a private agent directory")
        tmp = f".{name}.tmp"
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=parent)
        with os.fdopen(fd, "wb", buffering=0) as output:
            try:
                if output.write(initial) != len(initial):
                    raise OSError("short video index header write")
                os.link(tmp, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
            finally:
                os.unlink(tmp, dir_fd=parent)
            try:
                yield output
            finally:
                try:
                    current = os.stat(name, dir_fd=parent, follow_symlinks=False)
                    if os.path.samestat(current, os.fstat(fd)):
                        os.unlink(name, dir_fd=parent)
                except FileNotFoundError:
                    pass
    finally:
        os.close(parent)


class LiveVideoIndex:
    """Index each accepted recorder row without sampling cameras again.

    A zero means the encoder dropped this camera's frame. A negative value
    consumes a video frame but has no usable capture timestamp. Losing an
    index row would shift all following frame numbers, so disable on failure.
    """

    def __init__(self, directory: Path, encoder, mapping: dict[str, str], fps: int):
        self._directory = directory
        self._encoder = encoder
        self._mapping = mapping.copy()
        self._fps = fps
        self._dropped = dict.fromkeys(mapping.values(), 0)
        self._row = struct.Struct(f"<{len(mapping)}q")
        self._queue = Queue(maxsize=128)
        self._launch = None
        self._disabled = False
        self._error = None
        self._worker = threading.Thread(target=self._write, name="video-index", daemon=True)
        try:
            self._worker.start()
        except RuntimeError:
            self._disabled = True

    def record(self, launch_id, live_snapshot, tick_ns):
        """Called once after a successful add_frame, before the next submission."""
        if self._disabled:
            return
        try:
            if self._launch is None:
                if not _LAUNCH.fullmatch(launch_id) or not self._mapping or self._fps <= 0:
                    raise ValueError("invalid video index configuration")
                self._paths = {s: self._encoder._video_paths[k] for s, k in self._mapping.items()}
                self._launch = launch_id
                self._origin = int(tick_ns)
            elif self._launch != launch_id:
                raise ValueError("video launch changed")

            row = []
            for stream, key in self._mapping.items():
                drops = self._encoder._dropped_frames.get(key, 0)
                if drops != self._dropped[key]:
                    if drops != self._dropped[key] + 1:
                        raise ValueError("missed encoder drop count")
                    self._dropped[key] = drops
                    row.append(0)
                    continue
                samples = live_snapshot.get(stream) if live_snapshot is not None else None
                stamp = samples.newest_t_ns if samples is not None else None
                row.append(int(stamp) if stamp is not None and stamp > 0 else -1)
            self._queue.put_nowait(self._row.pack(*row))
        except Exception as exc:
            self._error = type(exc).__name__
            self._disable()

    def _write(self):
        try:
            first = self._queue.get()
            if first is None or self._disabled:
                return
            header = {"launch_id": self._launch, "origin_ns": self._origin, "fps": self._fps,
                      "cameras": {s: os.path.abspath(path) for s, path in self._paths.items()}}
            initial = json.dumps(header).encode() + b"\n" + first
            with _publish(self._directory, f"video-{self._launch}.idx", initial) as output:
                while not self._disabled and (row := self._queue.get()) is not None:
                    if output.write(row) != self._row.size:
                        raise OSError("short video index row write")
        except Exception as exc:
            self._error = type(exc).__name__
        finally:
            self._disabled = True
            if self._error:
                log.warning("Live video index disabled (%s). Recording continues.", self._error)

    def _disable(self):
        self._disabled = True
        try:
            self._queue.put_nowait(None)
        except Full:
            pass  # A busy writer will observe _disabled on its next iteration.

    def close(self):
        self._disable()
        if self._worker.is_alive():
            self._worker.join(timeout=1)
