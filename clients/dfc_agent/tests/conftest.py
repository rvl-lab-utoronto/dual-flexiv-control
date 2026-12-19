"""Fakes for the two things the agent talks to: the session's streams and an eval run."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

HOME = np.array([0.0, -0.7, 0.0, 1.57, 0.0, 0.7, 0.0])


@pytest.fixture
def dashboard_prompt(tmp_path, monkeypatch):
    monkeypatch.setenv("DFC_RUNTIME_DIR", str(tmp_path))
    folder = tmp_path / "agent"
    folder.mkdir(mode=0o700)
    path = folder / "system_prompt.txt"
    path.write_text("Shared instructions.\nUse operator_steering.\n")
    path.chmod(0o600)
    return path


class FakeStreams:
    """Live joints and camera frames; every read is 'now'."""

    PERIOD_NS = 33_000_000  # every camera view is captured on the same 30 Hz clock

    def __init__(self, q: dict, frames: dict):
        self.q = {side: np.asarray(v, dtype=np.float64).copy() for side, v in q.items()}
        self.frames = dict(frames)
        self.pinned: dict = {}  # camera -> explicit capture stamps [ns], oldest first

    def value(self, name, max_age_s=None):
        side, _, signal = name.partition("/")
        return self.q[side].copy() if signal == "q" and side in self.q else None

    def _samples(self, name, k):
        frame = self.frames[name]
        if name in self.pinned:
            stamps = list(self.pinned[name])[-k:]
        else:
            newest = time.monotonic_ns() // self.PERIOD_NS
            stamps = [(newest - i) * self.PERIOD_NS for i in reversed(range(k))]
        data = np.stack([frame.reshape(-1)] * len(stamps))
        return SimpleNamespace(data=data, t_ns=np.array(stamps, dtype=np.int64), n=len(stamps))

    def latest(self, name):
        return self._samples(name, 1)

    def last(self, name, k):
        return self._samples(name, k)

    def info(self, name):
        return SimpleNamespace(sample_shape=self.frames[name].shape)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None


class FakeEpisode:
    """An eval run whose arm reaches every accepted target at once."""

    def __init__(self, streams: FakeStreams, *, sides=("right",), dry_run=False, reject_after=None):
        self.streams = streams
        self.sides = list(sides)
        self.dry_run = dry_run
        self.instruction = "test"
        self.command_rate_hz = 200.0
        self.status = {"accepted": 0, "rejected": 0, "late": 0, "last_reject": None}
        self.commands: list[tuple[dict, dict | None]] = []
        self.finished: tuple | None = None
        self.closed = False
        self.end_reason: str | None = None
        self.end_detail = ""
        self._reject_after = reject_after
        self._lock = threading.Lock()

    active = property(lambda self: self.end_reason is None)
    rejected = property(lambda self: self.status["rejected"])

    def home(self, side):
        return HOME.copy()

    def begin(self):
        """What the service does when the eval starts: move the arms to home."""
        for side in self.sides:
            if side in self.streams.q:
                self.streams.q[side] = HOME.copy()
        return self

    def has_gripper(self, side):
        return True

    def rate(self, hz=None):
        return SimpleNamespace(sleep=lambda: time.sleep(0.0002))

    def q(self, side, max_age_s=0.5):
        return self.streams.q[side].copy()

    wait_q = q

    def command(self, q, gripper=None):
        with self._lock:
            if not self.active:
                return False
            if self._reject_after is not None and self.status["accepted"] >= self._reject_after:
                self.status["rejected"] += 1
                self.status["last_reject"] = "right: jump of 0.9 rad exceeds 0.011 rad"
                return True
            self.status["accepted"] += 1
            self.commands.append(({s: np.asarray(v).copy() for s, v in q.items()}, gripper))
            if not self.dry_run:
                for side, target in q.items():
                    self.streams.q[side] = np.asarray(target, dtype=np.float64).copy()
            return True

    def done(self, success=None, note="", timeout_s=10.0):
        self.finished = (success, note)
        self.end_reason = "done"
        return self.end_reason

    def close(self):
        self.closed = True


@pytest.fixture(scope="session")
def layout():
    """The real single-arm layout for the right arm of the bimanual rig."""
    from dual_flexiv_control.layout import DFCStateActionLayout
    from dual_flexiv_control.session import compose_config

    cfg = compose_config(["rig=bimanual", "runtime.sim=true"])
    return DFCStateActionLayout.from_arms(cfg.arms, ["q"], ["right"])


@pytest.fixture
def frames():
    rng = np.random.default_rng(0)
    return {name: rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
            for name in ("cam/static/left", "cam/static/right")}


@pytest.fixture
def streams(frames):
    return FakeStreams({"right": HOME}, frames)


@pytest.fixture
def rig(layout, frames):
    from dfc_agent.rig import Rig

    return Rig(layout, cameras=list(frames), rate_hz=100.0, max_joint_vel=1.0,
               parameters={"side": "right"})
