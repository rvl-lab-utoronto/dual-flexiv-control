"""Track the unmodified high-right recordings under changing illumination."""

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from . import vision


def mask(im):
    b, g, r = cv2.split(im)
    # The checkerboard supplies local white references under colored lamps.
    # Compare chroma to the neighboring white checks rather than a fixed hue.
    blur = cv2.blur(im, (3, 3))
    hi = cv2.dilate(blur, np.ones((31, 31), np.uint8))
    wb, wg, wr = cv2.split(hi.astype(np.float32))
    g = g.astype(np.float32)
    r = r.astype(np.float32)
    b = b.astype(np.float32)
    gg = g / (wg + 12)
    rr = r / (wr + 12)
    bb = b / (wb + 12)
    delta = cv2.subtract(cv2.dilate(im, None), cv2.erode(im, None))
    d1, d2, d3 = cv2.split(delta)
    smooth = cv2.max(cv2.max(d1, d2), d3) < 55
    test = (
        smooth
        & (rr < 0.64)
        & (
            (gg - rr > 0.10) & (gg > 0.29) & (bb > 0.16) & (gg > 0.57 * bb)
            | (
                (wr > 1.38 * wg)
                & (rr > 0.225)
                & (rr < 0.54)
                & (gg > 0.11)
                & (gg < 0.84)
                & (bb > 0.11)
            )
        )
    )
    binary = cv2.morphologyEx(test.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Discard single checks before bridging small gaps from the cable and pusher.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    keep = (stats[:, cv2.CC_STAT_AREA] >= 65).astype(np.uint8)
    keep[0] = 0
    binary = cv2.dilate(keep[labels], None, iterations=1)
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def frames(path):
    """Decode a grid at four-pixel spacing, covering the usable table."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "2",
        "-i",
        str(path),
        "-vf",
        "crop=960:560:160:160,scale=240:140:flags=area",
        "-pix_fmt",
        "bgr24",
        "-threads",
        "1",
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        while data := proc.stdout.read(240 * 140 * 3):
            yield np.frombuffer(data, np.uint8).reshape(140, 240, 3)
        if proc.wait() != 0:
            raise ValueError(f"Failed to decode {path}")


def samples(im):
    binary = mask(im)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if n == 1:
        return np.empty((0, 2))
    # Score only the largest connected candidate in the physical size range.
    x0, y0, w, h, sizes = stats[1:].T
    # The dark floor above the mat can turn cyan. It touches the crop
    # boundary and is wider than a T at that depth.
    inside = (y0 > 0) & (x0 > 0) & (x0 + w < im.shape[1])
    plausible = inside & (w < 85) & (h < 76) & (sizes >= 200) & (sizes < 2400)
    area = np.where(plausible, sizes, 0)
    if not area.any():
        return np.empty((0, 2))
    y, x = np.nonzero(labels == np.argmax(area) + 1)
    return 4 * np.column_stack((x, y)) + 161.5


def extract(path, dest, transform):
    """Store the sequence in video order. Match robot ticks separately."""
    cv2.setNumThreads(1)
    path = Path(path)
    with path.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        with np.load(dest) as z:
            if str(z["sha256"]) == checksum:
                return len(z["track"])
    clouds = [samples(im) for im in frames(path)]
    if not clouds:
        raise ValueError(f"No video frames in {path}")
    labels = vision.track(
        np.concatenate(clouds), np.array(list(map(len, clouds))), transform, pitch=4
    )
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        np.savez_compressed(f, track=labels, sha256=checksum)
    os.replace(f.name, dest)
    return len(labels)
