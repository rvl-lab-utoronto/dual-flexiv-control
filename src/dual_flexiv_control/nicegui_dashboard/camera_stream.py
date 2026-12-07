"""Live camera frames as an MJPEG stream read straight from shared memory.

The Streamlit Cameras tab re-rendered a full-resolution ``st.image`` every
0.15 s: each tick re-attached the shared-memory stream, pushed a PNG through
Streamlit's media store, and re-sent the element. Here the browser holds one
``multipart/x-mixed-replace`` response per visible camera; a :class:`FrameSource`
keeps its stream reader attached, downsizes the newest frame, and JPEG-encodes
it. No page update is involved in showing a frame.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time

import numpy as np

from dual_flexiv_control.dashboard import cameras as _cameras
from dual_flexiv_control.dashboard.cameras import CameraView

log = logging.getLogger(__name__)

DEFAULT_MAX_WIDTH = 1280
DEFAULT_FPS = 10.0
JPEG_QUALITY = 80
#: How often an attached source re-checks that its run is still the newest one.
_RESCAN_S = 2.0
BOUNDARY = b"dfcframe"


class FrameSource:
    """The newest frame of one camera view, with the stream reader kept open."""

    def __init__(self, view: CameraView, max_width: int = DEFAULT_MAX_WIDTH) -> None:
        self.view = view
        self.max_width = max(16, int(max_width))
        self._reader = None
        self._entry = None
        self._run_dir: str | None = None
        self._scanned_at = 0.0

    def close(self) -> None:
        reader, self._reader, self._entry, self._run_dir = self._reader, None, None, None
        if reader is not None:
            try:
                reader.close()
            except Exception:  # noqa: BLE001 - a dead segment may already be gone
                pass

    def _newest_run(self) -> tuple[str, object] | None:
        from dual_flexiv_control.streams import StreamRegistry

        root = _cameras._runtime_root(None)
        if not root.is_dir():
            return None
        run_dirs = sorted(
            (p for p in root.iterdir() if (p / "streams").is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for run_dir in run_dirs:
            try:
                entry = StreamRegistry(str(root), run_dir.name).get(self.view.key)
            except Exception:  # noqa: BLE001 - half-written manifest
                continue
            if entry is not None:
                return str(run_dir), entry
        return None

    def _attach(self) -> bool:
        from dual_flexiv_control.streams import StreamReader

        now = time.monotonic()
        if self._reader is not None and now - self._scanned_at < _RESCAN_S:
            return True
        self._scanned_at = now
        try:
            found = self._newest_run()
        except OSError:
            found = None
        if found is None:
            self.close()
            return False
        run_dir, entry = found
        if self._reader is not None and run_dir == self._run_dir and os.path.isdir(run_dir):
            return True
        self.close()
        try:
            self._reader = StreamReader.attach(entry)
        except Exception:  # noqa: BLE001 - segment gone between scan and attach
            return False
        self._entry, self._run_dir = entry, run_dir
        return True

    def frame(self) -> np.ndarray | None:
        """Newest display-ready frame (RGB or grayscale uint8), or None."""
        if not self._attach():
            return None
        try:
            samples = self._reader.latest()
            if samples.n <= 0:
                return None
            raw = _cameras.reshape_stream_frame(samples.newest, self._entry)
            return _cameras._to_display(np.array(raw, copy=True), self.view)
        except Exception:  # noqa: BLE001 - lapped buffer / run ended: re-attach next time
            self.close()
            return None

    def jpeg(self) -> bytes | None:
        frame = self.frame()
        if frame is None:
            return None
        return encode_jpeg(frame, self.max_width)


def encode_jpeg(frame: np.ndarray, max_width: int, quality: int = JPEG_QUALITY) -> bytes:
    """Downsize ``frame`` to at most ``max_width`` pixels wide and JPEG-encode it."""
    import cv2

    height, width = frame.shape[:2]
    if width > max_width:
        scale = max_width / float(width)
        frame = cv2.resize(
            frame, (max_width, max(1, round(height * scale))), interpolation=cv2.INTER_AREA
        )
    if frame.ndim == 3 and frame.shape[2] == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    elif frame.ndim == 3 and frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return encoded.tobytes()


def multipart_chunk(jpeg: bytes) -> bytes:
    return (
        b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
        + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
    )


async def mjpeg(view: CameraView, max_width: int, fps: float, is_disconnected):
    """Async generator of multipart JPEG parts until the client goes away."""
    source = FrameSource(view, max_width)
    period = 1.0 / min(max(float(fps), 0.5), 30.0)
    try:
        while not await is_disconnected():
            started = time.monotonic()
            jpeg = await asyncio.to_thread(source.jpeg)
            if jpeg is not None:
                yield multipart_chunk(jpeg)
            await asyncio.sleep(max(0.0, period - (time.monotonic() - started)))
    finally:
        source.close()
