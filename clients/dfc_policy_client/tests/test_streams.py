"""Stream discovery and by-name reads."""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pytest

from conftest import publish_manifest
from dfc_policy_client.ring import RingFormatError
from dfc_policy_client.streams import StreamNotFound
from dfc_policy_client.streams import Streams
from dfc_policy_client.streams import session_streams_dir


@pytest.fixture
def rig(tmp_path, shm_dir, make_ring):
    streams_dir = tmp_path / "runtime" / "run1" / "streams"
    q = make_ring("dfc_run1_right_q", capacity=16, dim=7)
    cam = make_ring("dfc_run1_cam_static_left", capacity=2, dim=2 * 4 * 3, dtype="uint8")
    publish_manifest(streams_dir, "right/q", "dfc_run1_right_q", q, rate_hz=200.0)
    publish_manifest(streams_dir, "cam/static/left", "dfc_run1_cam_static_left", cam,
                     sample_shape=[2, 4, 3])
    (tmp_path / "runtime" / "session.json").write_text(json.dumps({"run_id": "run1"}))
    streams = Streams(streams_dir, shm_dir=str(shm_dir), recheck_s=0.0)
    yield type("Rig", (), dict(streams=streams, q=q, cam=cam, streams_dir=streams_dir,
                               runtime_dir=tmp_path / "runtime", shm_dir=shm_dir))
    streams.close()


def test_lists_and_describes_published_streams(rig):
    assert rig.streams.names() == ["cam/static/left", "right/q"]
    info = rig.streams.info("right/q")
    assert (info.dim, info.capacity, info.dtype, info.rate_hz) == (7, 16, "float64", 200.0)
    assert info.sample_shape == (7,)
    assert rig.streams.has("right/q") and not rig.streams.has("left/q")


def test_unknown_stream_is_reported_by_name(rig):
    with pytest.raises(StreamNotFound, match="'left/q'"):
        rig.streams.latest("left/q")
    # ``right_q`` sanitises to the same manifest file as ``right/q`` but is not it.
    with pytest.raises(StreamNotFound):
        rig.streams.info("right_q")


def test_value_returns_the_newest_sample_or_none(rig):
    assert rig.streams.value("right/q") is None  # nothing produced yet
    rig.q.append(np.arange(7.0), t_ns=time.monotonic_ns())
    assert rig.streams.value("right/q").tolist() == list(range(7))
    assert rig.streams.last("right/q", 5).n == 1


def test_value_refuses_stale_data_when_asked(rig):
    rig.q.append(np.zeros(7), t_ns=time.monotonic_ns() - 2_000_000_000)
    assert rig.streams.value("right/q") is not None
    assert rig.streams.value("right/q", max_age_s=0.5) is None


def test_image_is_reshaped_from_the_published_sample_shape(rig):
    frame = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    rig.cam.append(frame.ravel(), t_ns=time.monotonic_ns())
    got = rig.streams.image("cam/static/left")
    assert got.shape == (2, 4, 3) and got.dtype == np.uint8
    assert np.array_equal(got, frame)
    assert rig.streams.image("cam/static/left", max_age_s=0.0) is None


def test_rate_is_measured_from_timestamps(rig):
    assert rig.streams.rate_hz("right/q") is None
    for i in range(11):
        rig.q.append(np.zeros(7), t_ns=1_000_000_000 + i * 5_000_000)  # 5 ms apart
    assert rig.streams.rate_hz("right/q") == pytest.approx(200.0)


def test_follows_a_producer_that_restarts(rig, make_ring):
    rig.q.append(np.full(7, 1.0), t_ns=1)
    assert rig.streams.value("right/q")[0] == 1.0
    os.unlink(rig.shm_dir / "dfc_run1_right_q")  # the arm node died...
    with pytest.raises(StreamNotFound, match="no live segment"):
        rig.streams.latest("right/q")
    fresh = make_ring("dfc_run1_right_q", capacity=16, dim=7)  # ...and was respawned
    fresh.append(np.full(7, 2.0), t_ns=2)
    assert rig.streams.value("right/q")[0] == 2.0


def test_wait_for_blocks_until_streams_appear(rig, make_ring):
    with pytest.raises(TimeoutError, match="left/q"):
        rig.streams.wait_for(["right/q", "left/q"], timeout_s=0.1)
    ring = make_ring("dfc_run1_left_q", dim=7)
    publish_manifest(rig.streams_dir, "left/q", "dfc_run1_left_q", ring)
    rig.streams.wait_for(["right/q", "left/q"], timeout_s=1.0)


def test_a_stream_still_starting_counts_as_not_found(rig, make_ring):
    ring = make_ring("dfc_run1_left_q", dim=7, magic=0)
    publish_manifest(rig.streams_dir, "left/q", "dfc_run1_left_q", ring)
    with pytest.raises(StreamNotFound, match="still starting"):
        rig.streams.latest("left/q")


def test_manifest_and_segment_must_agree(rig, make_ring):
    ring = make_ring("dfc_run1_left_q", dim=6)
    publish_manifest(rig.streams_dir, "left/q", "dfc_run1_left_q", ring)
    manifest = rig.streams_dir / "left_q.json"
    entry = json.loads(manifest.read_text())
    entry["dim"] = 7
    manifest.write_text(json.dumps(entry))
    with pytest.raises(RingFormatError, match="does not match its manifest"):
        rig.streams.latest("left/q")


def test_open_finds_the_running_session(rig, tmp_path):
    assert session_streams_dir(rig.runtime_dir) == str(rig.streams_dir)
    with Streams.open(rig.runtime_dir, shm_dir=str(rig.shm_dir)) as streams:
        assert "right/q" in streams.names()
    with pytest.raises(FileNotFoundError, match="no running session"):
        Streams.open(tmp_path / "nowhere")
    (rig.runtime_dir / "session.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="names no run"):
        Streams.open(rig.runtime_dir)
