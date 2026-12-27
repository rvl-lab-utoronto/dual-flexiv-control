"""The files a running simulated table shares with a DFC session, in the world's folder.

The world server and the session are separate programs under separate
interpreters. Everything between them is a small ``.npy`` array mapped by both:

- ``world.json``: what the table is built from, written by the rig side before the server starts;
- ``joints.f64``: the joint angles the session's arms report, written by its static camera node;
- ``state.f64``: the jaw command from the session's arm and the jaw state back (see ``STATE``);
- ``left.u8``, ``right.u8``, ``depth.f32``, ``frame.f64``: the newest stereo pair and depth;
- ``blocks.jsonl``: ground-truth block poses, one line a second;
- ``server.json``: who serves this folder, and where its page is.

:class:`Replay` is a separate pair of files in a folder of its own, between a page and the server.

Only standard library and numpy, so either side can import it.
"""

from __future__ import annotations

import json
import os
import time
import zlib
from pathlib import Path

import numpy as np

SIDES = ("left", "right")
#: ``state.f64``: commanded grip 0..1, commanded force N, width m, grip force N, moving, steps.
STATE = 6
#: A frame is being written while the first number of ``frame.f64`` is odd.
FRAME = 2


def _array(path: Path, dtype, shape, create: bool):
    if create and path.exists():
        # Cleared where it is: made anew, the file is for a moment shorter than what the other side has
        # mapped of it, and reading it then kills that process (bus error).
        try:
            array = np.load(path, mmap_mode="r+")
            if array.dtype == np.dtype(dtype) and array.shape == tuple(shape):
                array[...] = 0
                array.flush()
                return array
        except (OSError, ValueError):
            pass
    if create or not path.exists():
        draft = path.with_name(f"{path.name}.{os.getpid()}.new")
        array = np.lib.format.open_memmap(draft, mode="w+", dtype=dtype, shape=tuple(shape))
        array.flush()
        os.chmod(draft, 0o600)
        os.replace(draft, path)
    return np.load(path, mmap_mode="r+")


def open_state(folder, width: float, *, create: bool = False):
    path = Path(folder) / "state.f64"
    fresh = create or not path.exists()
    state = _array(path, np.float64, (STATE,), create)
    if fresh:
        state[:] = [np.nan, np.nan, float(width), 0., 0., 0.]
        state.flush()
    return state


class Joints:
    """Where the session's arms are, newest only: a wall-clock stamp, then seven angles a side."""

    def __init__(self, folder, *, create: bool = False) -> None:
        self._array = _array(Path(folder) / "joints.f64", np.float64, (1 + 7 * len(SIDES),), create)

    def write(self, q: dict) -> None:
        for i, side in enumerate(SIDES):
            if side in q:
                self._array[1 + 7 * i:8 + 7 * i] = q[side]
        self._array[0] = time.time()

    def read(self, max_age_s: float = 1.) -> dict | None:
        """The reported angles, or None when no session has written any lately."""
        values = np.array(self._array)
        if not np.isfinite(values).all() or time.time() - values[0] > max_age_s:
            return None
        return {side: values[1 + 7 * i:8 + 7 * i] for i, side in enumerate(SIDES)}


class Frames:
    """The newest stereo pair and the left view's depth."""

    def __init__(self, folder, size, *, create: bool = False) -> None:
        folder = Path(folder)
        width, height = (int(v) for v in size)
        self._count = _array(folder / "frame.f64", np.float64, (FRAME,), create)
        self._views = {view: _array(folder / f"{view}.u8", np.uint8, (height, width, 3), create) for view in SIDES}
        self._depth = _array(folder / "depth.f32", np.float32, (height, width), create)
        self._seen = float(self._count[0])

    def write(self, left, right, depth) -> None:
        self._count[0] += 1
        self._views["left"][:] = left
        self._views["right"][:] = right
        self._depth[:] = depth
        self._count[1] = time.time()
        self._count[0] += 1

    def read(self) -> dict | None:
        """A stereo pair nobody has read from this object yet, or None."""
        for _ in range(3):
            count = float(self._count[0])
            if count == self._seen or count % 2:
                return None
            pair = {view: np.array(array) for view, array in self._views.items()}
            if float(self._count[0]) == count:
                self._seen = count
                return pair
        return None

    @property
    def age_s(self) -> float:
        return time.time() - float(self._count[1])


def request_reset(folder) -> str:
    """Ask the server to put every object back where the scene started. Returns the request's token."""
    token = f"{os.getpid()}-{time.time_ns()}"
    draft = Path(folder) / "reset.tmp"
    draft.write_text(token)
    os.replace(draft, Path(folder) / "reset.request")
    return token


def take_reset(folder) -> str | None:
    """Server side: the pending request's token, removed, or None."""
    path = Path(folder) / "reset.request"
    try:
        token = path.read_text()
        path.unlink()
    except OSError:
        return None
    return token


def finish_reset(folder, token: str) -> None:
    draft = Path(folder) / "reset.tmp"
    draft.write_text(json.dumps({"token": token, "frame": time.time()}))
    os.replace(draft, Path(folder) / "reset.done")


def reset_done(folder, token: str) -> float | None:
    """When the server answered this request, or None while it has not."""
    try:
        done = json.loads((Path(folder) / "reset.done").read_text())
    except (OSError, ValueError):
        return None
    return float(done["frame"]) if done.get("token") == token else None


class Replay:
    """A page's standing request to a served table: show this moment of a recorded run instead of
    your own state. In a folder of its own, written by the page's server and read by the table's:

    - ``replay.json``: the recording's file (``t``, ``bodies``, ``labels`` as a measurement table saves them);
    - ``replay.f64``: when the page last asked (wall clock), the moment it wants (seconds into the
      recording), and a number that stands for the recording: its file and when that was written.

    Any number of pages may ask. Each ask says which recording it means, so one page never gets
    the recording another asked for, and a recording measured again is read again.

    The request lapses when the page stops asking: a page that is closed gives the table back."""

    def __init__(self, folder, *, create: bool = False) -> None:
        self.folder = Path(folder)
        if create:
            self.folder.mkdir(parents=True, exist_ok=True)
        self._array = _array(self.folder / "replay.f64", np.float64, (3,), create)

    def ask(self, path, t: float) -> None:
        """Page side: show the recording at ``path`` as it was ``t`` seconds in."""
        path = str(path)
        number = float(zlib.crc32(f"{path}\n{os.stat(path).st_mtime_ns}".encode()))
        if self._array[2] != number:       # what the file says now, whoever wrote it last
            draft = self.folder / f"replay.{os.getpid()}.tmp"
            draft.write_text(json.dumps({"path": path}))
            os.replace(draft, self.folder / "replay.json")
            self._array[2] = number
        self._array[1] = float(t)
        self._array[0] = time.time()

    def read(self, max_age_s: float = 3.):
        """Table side: the recording's change number and the moment wanted, or None when no page
        has asked lately."""
        beat, t, serial = (float(value) for value in self._array)
        if not np.isfinite([beat, t, serial]).all() or time.time() - beat > max_age_s:
            return None
        return int(serial), t

    def path(self):
        """Table side: the recording's file, or None while it cannot be read."""
        try:
            return str(json.loads((self.folder / "replay.json").read_text())["path"])
        except (OSError, ValueError, KeyError, TypeError):
            return None


def announce(folder, **facts) -> None:
    path = Path(folder) / "server.json"
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps({"pid": os.getpid(), "started": time.time(), **facts}))
    os.replace(draft, path)


def server(folder) -> dict | None:
    """The running server of this folder, or None."""
    try:
        facts = json.loads((Path(folder) / "server.json").read_text())
        os.kill(int(facts["pid"]), 0)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return facts
