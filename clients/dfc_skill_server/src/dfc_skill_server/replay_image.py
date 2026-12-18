"""Render decoded BGR frames as one still or a time-labelled contact sheet."""

import base64
import math

import cv2
import numpy as np

_SIDE = 1560
_BAR = 32
_GAP = 4
_MAX_BYTES = 1 << 20


def _fit(image, width, height):
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    if scale >= 1:
        return image
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _layout(n, width, height):
    # Choose the grid that preserves the most detail. Break ties by empty cells.
    def score(cols):
        rows = math.ceil(n / cols)
        w = (_SIDE + _GAP) // cols - _GAP
        h = (_SIDE + _GAP) // rows - _GAP - _BAR
        fit = min(w / width, h / height)
        return min(1, fit), -rows * cols, fit

    cols = max(range(1, n + 1), key=score)
    rows = math.ceil(n / cols)
    scale = score(cols)[0]
    return cols, rows, max(180, int(width * scale)), max(1, int(height * scale))


def render_frames(frames: list[tuple[float, np.ndarray]]) -> str:
    """Return one base64 JPEG, preserving the requested order and image proportions."""
    n = len(frames)
    if not 1 <= n <= 8:
        raise ValueError("expected 1 to 8 replay frames")
    if any(not math.isfinite(t) for t, _ in frames):
        raise ValueError("expected finite replay timestamps")
    for _, image in frames:
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or not image.size
                or image.ndim != 3 or image.shape[2] != 3):
            raise ValueError("expected nonempty H x W x 3 uint8 BGR frames")
    first = frames[0][1]
    if n == 1:
        output = _fit(first, 1280, 960)
    else:
        cols, rows, w, h = _layout(n, first.shape[1], first.shape[0])
        dx, dy = w + _GAP, h + _BAR + _GAP
        output = np.full((rows * dy - _GAP, cols * dx - _GAP, 3), 22, np.uint8)
        for i, (seconds, frame) in enumerate(frames):
            x, y = (i % cols) * dx, (i // cols) * dy
            image = _fit(frame, w, h)
            ih, iw = image.shape[:2]
            left, top = x + (w - iw) // 2, y + _BAR + (h - ih) // 2
            output[top:top + ih, left:left + iw] = image
            cv2.putText(output, f"{i + 1}    {seconds:.3f} s", (x + 8, y + 22),
                        cv2.FONT_HERSHEY_DUPLEX, 0.56, (245, 245, 245), 1, cv2.LINE_AA)
    for quality in (88, 70, 45, 25):
        ok, encoded = cv2.imencode(".jpg", output, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok and encoded.nbytes <= _MAX_BYTES:
            return base64.b64encode(encoded).decode("ascii")
    raise ValueError("could not encode replay image")
