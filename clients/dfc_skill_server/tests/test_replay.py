"""Read the episode in progress from a real decision socket with synthetic inputs."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_decisions import Episode, rig, wait_for

from dfc_policy_client import Session
from dfc_skill_server.decisions import AgentChannel
from dfc_skill_server.designs import DesignStore
from dfc_skill_server.replay import Replay
from dfc_skill_server.rollout import Rollout
from dual_flexiv_control.collection.live_mp4 import enable_live_mp4
from dual_flexiv_control.collection.video_index import LiveVideoIndex

LAUNCH = "a" * 32
CAMERA = "cam/static/left"
FEATURE = "observation.images.static_left"


def test_replay_from_open_recording(tmp_path):
    video = pytest.importorskip("lerobot.datasets.video_utils")
    encoder = video.StreamingVideoEncoder(fps=15, queue_maxsize=128, encoder_threads=1,
                                         vcodec="libsvtav1")
    if enable_live_mp4(SimpleNamespace(writer=SimpleNamespace(_streaming_encoder=encoder))) is None:
        pytest.skip("No hybrid MP4 support")
    start = time.monotonic_ns() - 10_000_000_000
    root = tmp_path / "agent"
    root.mkdir(mode=0o700)
    index = LiveVideoIndex(root, encoder, {CAMERA: FEATURE}, 15)
    encoder.start_episode([FEATURE], tmp_path)
    try:
        for row in range(100):
            # Half a second without observations. Camera time diverges from MP4 PTS.
            tick = start + round(row * 1e9 / 15) + (500_000_000 if row >= 20 else 0)
            encoder.feed_frame(FEATURE, np.full((96, 128, 3), row * 2, dtype=np.uint8))
            index.record(LAUNCH, {CAMERA: SimpleNamespace(newest_t_ns=tick - 10_000_000)}, tick)
        stub = rig()
        wait_for(lambda: Replay.open(root, LAUNCH, stub) is not None)
        reader = Replay.open(root, LAUNCH, stub)
        wait_for(lambda: len(reader._rows()) == 100)
        wait_for(lambda: reader.read([])["cameras"][CAMERA]["pending_frames"] < 40)
        assert reader.read([], timestamps_s=[0])["episode_rows"] == [0]
        assert reader.read([], timestamps_s=[1.55])["unavailable_s"] == [1.55]
        assert Replay.open(root, "b" * 32, stub) is None
        cancel = threading.Event()
        with TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=1) as pool:
            channel = AgentChannel(Path(directory) / "agent.sock", "continuous", None)
            channel.start()
            try:
                with Session.attach(channel.path, timeout_s=3, replay=True) as client:
                    wait_for(lambda: channel.peer is not None)
                    decisions = channel.begin(LAUNCH, cancel)
                    rollout = Rollout({}, decisions, stub, Episode(), None, None, None, {}, cancel.is_set,
                                      {"results": {}}, None, programs=(stub, "test", None),
                                      designs=DesignStore(root / "designs", {"test": True}, set()))
                    rollout.report["attempts"].append({
                        "skill": "test", "started_ns": start + 2_000_000_000,
                        "handoff_ns": start + 3_000_000_000, "ended_ns": start + 6_000_000_000,
                    })
                    answer = pool.submit(decisions.wait_for_skill, rollout._offer, cancel.is_set,
                                         tool=rollout._tool, designs=True)
                    offer = next(client.events())
                    assert offer.data["context"]["replay"]["latest_attempt"]["start_s"] == 2
                    info = offer.tool("replay")
                    assert info["recent_attempts"][0]["end_s"] == 3
                    assert info["cameras"][CAMERA]["encoding_lag_s"] > 0
                    assert not offer.tool("replay", attempt=1, timestamps_s=[1.2])["ok"]
                    result = offer.tool("replay", attempt=1, timestamps_s=[0.5])
                    assert result["episode_rows"] == [30] and result["timestamps_s"] == [0.49]
                    assert offer.tool("replay", start_s=2.5, end_s=3.5, count=2)["episode_rows"] == [30, 45]
                    assert encoder._threads[FEATURE].is_alive() and not answer.done()
                    offer.respond("hold")
                    assert answer.result(timeout=2) == "hold"
                    decisions.end("stop")
            finally:
                cancel.set()
                channel.close()
        path, _ = encoder.finish_episode()[FEATURE]
        from dfc_skill_server.replay_image import render_frames

        with video.av.open(str(path)) as container:
            frame = next(frame for i, frame in enumerate(container.decode(video=0)) if i == 30)
            assert render_frames([(0.49, frame.to_ndarray(format="bgr24"))]) == result["image"]
    finally:
        index.close()
        encoder.close()
    assert Replay.open(root, LAUNCH, stub) is None


def test_replay_drop_unknown_timestamp_pending_and_scope(tmp_path, monkeypatch):
    start = time.monotonic_ns() - 1_000_000_000
    path = tmp_path / f"video-{LAUNCH}.idx"
    header = {"launch_id": LAUNCH, "origin_ns": start, "fps": 15,
              "cameras": {CAMERA: "/test_streaming.mp4"}}
    stamps = [start, 0, -1, start + 200_000_000, start + 270_000_000]
    path.write_bytes(json.dumps(header).encode() + b"\n" + struct.pack("<5q", *stamps) + b"partial")
    path.chmod(0o644)
    assert Replay.open(tmp_path, LAUNCH, rig()) is None
    path.chmod(0o600)
    reader = Replay.open(tmp_path, LAUNCH, rig())

    def decode(path, fps, indices):
        assert indices == [2, 3]
        return 3, {2: np.zeros((16, 32, 3), dtype=np.uint8)}

    monkeypatch.setattr("dfc_skill_server.replay._video", decode)
    result = reader.read([], timestamps_s=[0.2, 0.27])
    assert result["episode_rows"] == [3]
    assert result["pending_s"] == [0.27] and result["encoding_lag_s"] == 0.07
    with pytest.raises(ValueError, match="Camera unavailable"):
        reader.read([], camera="cam/static/right")
    with pytest.raises(ValueError, match="No such skill"):
        reader.read([], attempt=1)
    path.unlink()
    with pytest.raises(ValueError, match="no longer available"):
        reader.read([])
