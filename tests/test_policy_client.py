"""The standalone policy client (``clients/dfc_policy_client``) against the REAL
producer code.

The client package re-implements the ring reader and stream discovery so that a
policy program never imports the control service. These tests pin that contract
from this side: the constants agree, bytes written by ``SharedRingBuffer`` read
back identically, a concurrent reader never sees a torn sample, and a live (sim)
session's streams are readable by an unrelated process.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import pytest

from dual_flexiv_control.streams import ring as service_ring
from dual_flexiv_control.streams.registry import StreamRegistry
from dual_flexiv_control.streams.registry import shm_name_for
from dual_flexiv_control.streams.ring import SharedRingBuffer
from dual_flexiv_control.streams.spec import StreamSpec

CLIENT_SRC = str(Path(__file__).resolve().parents[1] / "clients" / "dfc_policy_client" / "src")
if CLIENT_SRC not in sys.path:
    sys.path.insert(0, CLIENT_SRC)

from dfc_policy_client import ring as client_ring  # noqa: E402
from dfc_policy_client.ring import RingFormatError  # noqa: E402
from dfc_policy_client.ring import RingReader  # noqa: E402
from dfc_policy_client.streams import Streams  # noqa: E402


@pytest.fixture
def produced(tmp_path):
    """Publish real streams the way a node does; yields ``make(name, dim, ...)``."""
    run_id = f"pc{uuid.uuid4().hex[:10]}"
    registry = StreamRegistry(tmp_path / "runtime", run_id)
    rings: list[SharedRingBuffer] = []

    def make(name: str, dim: int, capacity: int = 64, dtype: str = "float64",
             sample_shape=None) -> SharedRingBuffer:
        spec = StreamSpec(name=name, dim=dim, capacity=capacity, dtype=dtype,
                          rate_hz=200.0, sample_shape=sample_shape)
        ring = SharedRingBuffer.create(shm_name_for(run_id, name), capacity, dim, dtype)
        rings.append(ring)
        registry.publish(spec, ring.name)
        return ring

    make.streams_dir = registry.dir
    yield make
    for ring in rings:
        ring.close()
        ring.unlink()


def test_layout_constants_match_the_control_service():
    assert client_ring.RING_MAGIC == service_ring._MAGIC
    assert client_ring.RING_VERSION == service_ring._VERSION
    assert client_ring._HEADER_LEN == service_ring._HEADER_LEN
    assert client_ring._H_WRITE_COUNT == service_ring._H_WRITE_COUNT
    assert client_ring._CODE_TO_DTYPE == service_ring._CODE_TO_DTYPE


def test_client_reads_what_the_service_wrote(produced):
    q = produced("right/q", 7)
    cam = produced("cam/static/left", 4 * 6 * 3, capacity=4, dtype="uint8", sample_shape=(4, 6, 3))
    now = time.monotonic_ns()
    for i in range(100):  # laps the 64-slot ring
        q.append(np.full(7, i, dtype=np.float64), now + i)
    frame = np.arange(72, dtype=np.uint8).reshape(4, 6, 3)
    cam.append(frame.ravel(), now)

    with Streams(produced.streams_dir) as streams:
        assert streams.names() == ["cam/static/left", "right/q"]
        mine, theirs = streams.last("right/q", 80), q.last(80)
        assert mine.n == 64 and not mine.overrun
        assert np.array_equal(mine.data, theirs.data)
        assert np.array_equal(mine.t_ns, theirs.t_ns)
        assert np.array_equal(mine.seq, theirs.seq)
        assert streams.value("right/q").tolist() == [99.0] * 7
        assert streams.info("right/q").rate_hz == 200.0
        assert np.array_equal(streams.image("cam/static/left"), frame)


def test_client_rejects_a_ring_of_another_version(produced):
    ring = produced("right/q", 7)
    ring._header[service_ring._H_VERSION] = service_ring._VERSION + 1  # a future layout
    with pytest.raises(RingFormatError, match="update dfc-policy-client"):
        RingReader(ring.name)
    with Streams(produced.streams_dir) as streams:
        with pytest.raises(RingFormatError):
            streams.latest("right/q")


def test_client_cannot_write_to_a_stream(produced):
    ring = produced("right/q", 7)
    ring.append(np.ones(7), time.monotonic_ns())
    reader = RingReader(ring.name)
    with pytest.raises(ValueError):
        reader._data[0, 0] = 123.0
    assert ring.latest().newest[0] == 1.0
    reader.close()


def test_a_reader_exiting_leaves_the_producers_segment_alone(produced):
    """A policy program is a separate program with its own resource tracker; it
    must not unlink (or warn about) the service's live segment when it exits."""
    ring = produced("right/q", 7)
    ring.append(np.ones(7), time.monotonic_ns())
    code = (
        "import sys; from dfc_policy_client.ring import RingReader;"
        f"r = RingReader({ring.name!r}); assert r.latest().n == 1"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": CLIENT_SRC})
    assert out.returncode == 0, out.stderr
    assert "resource_tracker" not in out.stderr and "leaked" not in out.stderr
    assert os.path.exists(f"/dev/shm/{ring.name}")
    ring.append(np.full(7, 2.0), time.monotonic_ns())
    assert ring.latest().newest[0] == 2.0


def _hammer(shm_name: str, dim: int, stop, started) -> None:
    ring = SharedRingBuffer.attach(shm_name)  # the single producer of this ring
    i = int(ring.write_count)
    started.set()
    while not stop.is_set():
        for _ in range(2000):
            ring.append(np.full(dim, i, dtype=np.float64), i)
            i += 1
    ring.close()


def test_concurrent_reader_never_sees_a_torn_or_mismatched_sample(produced):
    """A producer in another process laps a tiny ring flat out while the client
    reads batches: every returned row must be whole and carry its own index."""
    dim, capacity = 64, 16
    ring = produced("stress", dim, capacity=capacity)
    ctx = mp.get_context("spawn")
    stop, started = ctx.Event(), ctx.Event()
    writer = ctx.Process(target=_hammer, args=(ring.name, dim, stop, started))
    writer.start()
    reader = RingReader(ring.name)
    try:
        assert started.wait(30.0)
        deadline = time.monotonic() + 1.5
        reads = rows = overruns = 0
        while time.monotonic() < deadline:
            got = reader.last(12)
            reads += 1
            overruns += got.overrun
            if not got.n:
                continue
            rows += got.n
            # each row is one sample: constant, equal to its sequence index and timestamp
            assert np.array_equal(got.data, np.repeat(got.seq[:, None], dim, axis=1).astype(float))
            assert np.array_equal(got.t_ns, got.seq)
            assert np.all(np.diff(got.seq) == 1)
            stamps = reader.timestamps(12)
            assert stamps.size == 0 or np.all(np.diff(stamps) == 1)
        assert rows > 1000 and reader.write_count > capacity * 100, (reads, rows)
    finally:
        stop.set()
        writer.join(timeout=10.0)
        if writer.is_alive():
            writer.kill()
        reader.close()


# ---------------------------------------------------------------------------
# End-to-end (sim): an unrelated process reads a live session's streams
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_client_reads_a_live_sim_sessions_streams(tmp_path):
    from dual_flexiv_control import session as sess

    runtime_dir = tmp_path / "runtime"
    overrides = [
        "rig=bimanual", "runtime.sim=true", f"runtime.runtime_dir={runtime_dir}",
        f"recording.root={tmp_path / 'datasets'}", f"skill.root={tmp_path / 'skills'}",
        "arms.left.rate_hz=200", "arms.right.rate_hz=200",
        "cameras.wrist_left.width=64", "cameras.wrist_left.height=48",
        "cameras.wrist_right.width=64", "cameras.wrist_right.height=48",
        "cameras.static.width=64", "cameras.static.height=48",
    ]
    log_path = tmp_path / "daemon.log"
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(
            [sys.executable, "-m", "dual_flexiv_control.session", *overrides],
            stdin=subprocess.PIPE, stdout=logf, stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 90.0
        while (sess.read_state(runtime_dir) or {}).get("state") != "viewing":
            assert proc.poll() is None, f"daemon died:\n{open(log_path).read()[-3000:]}"
            assert time.monotonic() < deadline, open(log_path).read()[-3000:]
            time.sleep(0.2)

        # The read side as a policy program sees it: a separate interpreter that
        # can import the client but not the control service.
        code = r"""
import json, sys, time
from dfc_policy_client import Streams
assert "dual_flexiv_control" not in sys.modules
with Streams.open(sys.argv[1]) as s:
    s.wait_for(["right/q", "left/q"], timeout_s=30.0)
    deadline = time.monotonic() + 30.0
    while s.last("right/q", 100).n < 100 and time.monotonic() < deadline:
        time.sleep(0.05)
    a = s.last("right/q", 100); time.sleep(0.25); b = s.latest("right/q")
    cams = [n for n in s.names() if n.startswith("cam/")]
    deadline = time.monotonic() + 30.0
    while cams and s.image(cams[0]) is None and time.monotonic() < deadline:
        time.sleep(0.05)
    img = s.image(cams[0]) if cams else None
    print(json.dumps({
        "names": s.names(), "n": a.n, "dim": int(a.data.shape[1]), "overrun": a.overrun,
        "gapless": bool((a.seq[1:] - a.seq[:-1] == 1).all()),
        "age_s": b.age_s(), "advanced": int(b.seq[-1] - a.seq[-1]),
        "rate": s.rate_hz("right/q"), "finite": bool((a.data == a.data).all()),
        "cam": cams[0] if cams else None, "img_shape": None if img is None else list(img.shape),
        "img_dtype": None if img is None else str(img.dtype),
        "manifest_shape": list(s.info(cams[0]).sample_shape) if cams else None,
    }))
"""
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["PYTHONPATH"] = CLIENT_SRC
        out = subprocess.run([sys.executable, "-c", code, str(runtime_dir)],
                             capture_output=True, text=True, env=env, timeout=120)
        assert out.returncode == 0, out.stderr
        import json
        got = json.loads(out.stdout.strip().splitlines()[-1])
        assert {"right/q", "left/q", "right/dq", "right/tau"} <= set(got["names"])
        assert (got["n"], got["dim"]) == (100, 7)
        assert got["gapless"] and not got["overrun"] and got["finite"]
        assert got["age_s"] < 0.2, got           # live, on the shared monotonic clock
        assert got["advanced"] >= 20, got        # still being produced (~50 in 0.25 s)
        assert 100.0 < got["rate"] < 300.0, got  # nominal 200 Hz
        assert got["cam"] is not None and got["img_dtype"] is not None, got
        assert got["img_shape"] == got["manifest_shape"]
    finally:
        try:
            proc.stdin.write(b'{"cmd": "shutdown"}\n')
            proc.stdin.flush()
            proc.wait(timeout=60.0)
        except (OSError, subprocess.TimeoutExpired):
            proc.terminate()
            try:
                proc.wait(timeout=30.0)
            except subprocess.TimeoutExpired:
                proc.kill()


# ---------------------------------------------------------------------------
# Reading the rig's stereo depth stream from a policy program
# ---------------------------------------------------------------------------


def _depth_rig(produced, *, shape=(6, 8)):
    """A tiny static camera, its depth stream and the right arm's joints."""
    h, w = shape
    left = produced("cam/static/left", h * w * 3, capacity=8, dtype="uint8", sample_shape=[h, w, 3])
    depth = produced("cam/static/depth", h * w, capacity=4, dtype="float32", sample_shape=[h, w])
    q = produced("right/q", 7, capacity=256)
    return left, depth, q


def test_resting_depth_shot_pairs_depth_with_its_own_left_frame(produced):
    from dual_flexiv_control.scene_depth import resting_depth_shot

    left, depth, q = _depth_rig(produced)
    now = time.monotonic_ns()
    stamps = [now - int(ms * 1e6) for ms in (400, 300, 200, 100)]
    q.append(np.zeros(7), stamps[0] - 1_000_000)
    for i, t in enumerate(stamps):
        left.append(np.full(6 * 8 * 3, i, np.uint8), t)
        q.append(np.full(7, 1e-4 * i), t)
    plane = np.full((6, 8), 0.7, np.float32)
    plane[0, 0] = np.nan
    depth.append(plane.ravel(), stamps[1])  # the producer lags: depth of the 2nd capture

    with Streams(produced.streams_dir) as streams:
        shot = resting_depth_shot(streams, ["right"])
        assert shot is not None and shot.t_ns == stamps[1]
        assert shot.left.shape == (6, 8, 3) and np.all(shot.left == 1)  # not the newest frame
        assert shot.depth_m.shape == (6, 8) and not shot.valid[0, 0] and shot.valid[1:].all()


def test_resting_depth_shot_is_withheld_when_it_would_mislead(produced):
    from dual_flexiv_control.scene_depth import resting_depth_shot

    left, depth, q = _depth_rig(produced)
    with Streams(produced.streams_dir) as streams:
        assert resting_depth_shot(streams, ["right"]) is None  # nothing published yet
        assert resting_depth_shot(streams, ["left"]) is None   # no such arm: no stream

        now = time.monotonic_ns()
        t = now - 200_000_000
        q.append(np.zeros(7), t - 1_000_000)
        left.append(np.zeros(6 * 8 * 3, np.uint8), t)
        depth.append(np.ones(6 * 8, np.float32), t)
        q.append(np.zeros(7), now)
        assert resting_depth_shot(streams, ["right"]) is not None
        assert resting_depth_shot(streams, ["right"], max_age_s=0.1) is None  # too old

        q.append(np.full(7, 0.02), time.monotonic_ns())  # the arm moved after the capture
        assert resting_depth_shot(streams, ["right"]) is None
        q.append(np.full(7, 0.02), time.monotonic_ns())  # ...and it counts while the move is in history
        assert resting_depth_shot(streams, ["right"]) is None


def test_resting_depth_shot_needs_the_left_frame_and_joint_history(produced):
    from dual_flexiv_control.scene_depth import resting_depth_shot

    left, depth, q = _depth_rig(produced)
    now = time.monotonic_ns()
    t = now - 300_000_000
    depth.append(np.ones(6 * 8, np.float32), t)
    with Streams(produced.streams_dir) as streams:
        q.append(np.zeros(7), now)  # joint history starts after the capture
        left.append(np.zeros(6 * 8 * 3, np.uint8), t)
        assert resting_depth_shot(streams, ["right"]) is None


def test_robot_scene_depth_is_lazy_and_a_second_look_is_of_a_later_moment(produced):
    from types import SimpleNamespace

    from dual_flexiv_control.layout import DFCStateActionLayout
    from dual_flexiv_control.policy.code import Robot
    from dual_flexiv_control.session import compose_config

    cfg = compose_config(["rig=right_wrist"])
    layout = DFCStateActionLayout.from_arms(cfg.arms, ["q"], ["right"])
    robot = Robot(layout, {"right": layout.state_slice("right", "q")}, {}, 100.0)
    asked = []

    def source_at(t_ns):
        def source():
            asked.append(t_ns)
            return SimpleNamespace(t_ns=t_ns, left=None, depth_m=None, valid=None)
        return source

    state = np.zeros(layout.state_dim if hasattr(layout, "state_dim") else 8, np.float32)
    robot._observe({"observation.state": state})
    assert robot.scene_depth() is None  # a runner that offers no depth

    robot = Robot(layout, {"right": layout.state_slice("right", "q")}, {}, 100.0)
    before = time.monotonic_ns() - 300_000_000
    robot._observe({"observation.state": state, "scene_depth": source_at(before)})
    assert not asked  # not read until the program asks
    first = robot.scene_depth()
    assert first is not None and robot.scene_depth() is first and asked == [before]

    # The next observation is offered the very same frame: it predates the look
    # just made, so the program must take a fresh one instead.
    robot._observe({"observation.state": state, "scene_depth": source_at(before)})
    assert robot.scene_depth() is None
    robot._observe({"observation.state": state, "scene_depth": source_at(time.monotonic_ns() + 1)})
    assert robot.scene_depth() is not None
