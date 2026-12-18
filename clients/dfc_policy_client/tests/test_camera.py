"""Stereo reads on real file-backed rings, including a writer overtaking the reader."""
import time

import pytest

from conftest import publish_manifest
from dfc_policy_client.camera import CameraPairUnavailable, StaleObservation, camera_frames
from dfc_policy_client.streams import Streams

VIEWS = ("cam/static/left", "cam/static/right")


@pytest.fixture
def stereo(tmp_path, shm_dir, make_ring):
    rings = []
    for name in VIEWS:
        key = name.split("/")[-1]
        ring = make_ring(key, capacity=16, dtype="uint8")
        publish_manifest(tmp_path, name, key, ring, sample_shape=[1, 1, 3])
        rings.append(ring)
    with Streams(tmp_path, shm_dir=shm_dir) as streams:
        yield streams, *rings


def test_match_metadata_before_copying_only_one_payload_per_eye(stereo, monkeypatch):
    streams, left, right = stereo
    now = time.monotonic_ns()
    for i in range(8):
        left.append([i] * 3, now - (7 - i) * 30_000_000)
        if i <= 2:
            right.append([10 + i] * 3, now - (7 - i) * 30_000_000)
    for view in VIEWS:
        monkeypatch.setattr(streams._reader(view), "last", lambda k: pytest.fail("copied image history"))
    frames = camera_frames(streams, VIEWS, .25)
    assert [frame.item(0) for frame in frames.values()] == [2, 12]
    assert all(frame.shape == (1, 1, 3) for frame in frames.values())
    left.data[2] = 0
    assert frames[VIEWS[0]].item(0) == 2


def test_recycled_right_slot_restarts_whole_pair(stereo, monkeypatch):
    streams, left, right = stereo
    now = time.monotonic_ns()
    for ring in (left, right):
        ring.append([0] * 3, now - 200_000_000)
    read = streams.frame_at
    calls = []

    def racing(name, stamp):
        calls.append(name)
        if len(calls) == 2:
            for i in range(1, 17):
                left.append([i] * 3, now - 16 + i)
                right.append([10 + i] * 3, now - 16 + i)
        return read(name, stamp)

    monkeypatch.setattr(streams, "frame_at", racing)
    frames = camera_frames(streams, VIEWS, .25)
    assert calls == list(VIEWS) * 2
    assert [frame.item(0) for frame in frames.values()] == [16, 26]


def test_stale_after_copy_rejected(stereo, monkeypatch):
    streams, left, right = stereo
    for ring in (left, right):
        ring.append([1] * 3, 100)
    clock = [100]
    monkeypatch.setattr(time, "monotonic_ns", lambda: clock[0])
    read = streams.frame_at

    def delayed(name, stamp):
        clock[0] += 150_000_000
        return read(name, stamp)

    monkeypatch.setattr(streams, "frame_at", delayed)
    with pytest.raises(StaleObservation, match="is stale"):
        camera_frames(streams, VIEWS, .25)


def test_disjoint_timestamps_retry_then_require_an_exact_match(stereo, monkeypatch):
    streams, left, right = stereo
    now = time.monotonic_ns()
    left.append([1] * 3, now)
    right.append([2] * 3, now - 1)
    read = streams.timestamps
    calls = []

    def racing(name, count):
        calls.append(name)
        return read(name, count)

    monkeypatch.setattr(streams, "timestamps", racing)
    with pytest.raises(CameraPairUnavailable, match="no capture shared"):
        camera_frames(streams, VIEWS, .25)
    assert calls == list(VIEWS) * 3
    right.append([9] * 3, now)
    assert camera_frames(streams, VIEWS, .25)[VIEWS[1]].item(0) == 9


def test_dirty_timestamp_is_never_accepted(stereo):
    streams, left, _ = stereo
    left.append([1] * 3, 100)
    left.seq[0] = -1
    assert streams.frame_at(VIEWS[0], 100) is None
