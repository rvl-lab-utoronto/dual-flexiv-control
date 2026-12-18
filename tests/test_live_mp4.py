"""Read the same synthetic recording on both sides of LeRobot finalization."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.collection.live_mp4 import enable_live_mp4


def _dataset(encoder):
    return SimpleNamespace(writer=SimpleNamespace(_streaming_encoder=encoder))


def test_unavailable_writer_keeps_existing_recording():
    assert enable_live_mp4(SimpleNamespace()) is None
    assert enable_live_mp4(_dataset(None)) is None
    def original():
        pass

    unsupported = SimpleNamespace(_episode_active=False, _video_paths={}, _dropped_frames={},
                                  start_episode=original)
    assert enable_live_mp4(_dataset(unsupported)) is None
    assert unsupported.start_episode is original


def test_no_hybrid_support_keeps_normal_encoder(monkeypatch):
    video = pytest.importorskip("lerobot.datasets.video_utils")
    encoder = video.StreamingVideoEncoder(fps=15, encoder_threads=1)
    original = encoder.start_episode
    monkeypatch.setattr(video.av, "ContainerFormat", lambda *args: SimpleNamespace(options=[]))
    assert enable_live_mp4(_dataset(encoder)) is None
    assert encoder.start_episode == original


@pytest.mark.parametrize("codec,configured,expected", [
    ("libsvtav1", None, 1), ("libsvtav1", 2, 2), ("h264", None, None),
])
def test_only_automatic_av1_parallelism_is_limited(tmp_path, codec, configured, expected):
    video = pytest.importorskip("lerobot.datasets.video_utils")
    encoder = video.StreamingVideoEncoder(fps=15, vcodec=codec, encoder_threads=configured)
    if enable_live_mp4(_dataset(encoder)) is None:
        pytest.skip("No hybrid MP4 support")
    keys = ["static_left", "static_right", "wrist_left", "wrist_right"]
    try:
        encoder.start_episode(keys, tmp_path)
        assert [encoder._threads[k].encoder_threads for k in keys] == [expected] * 4
    finally:
        encoder.close()


@pytest.mark.parametrize("codec", ["libsvtav1", "h264"])
def test_read_while_encoding_and_after_close(tmp_path, codec):
    video = pytest.importorskip("lerobot.datasets.video_utils")
    av = video.av
    if not any(c.name == "hybrid_fragmented" for o in av.ContainerFormat("mp4", "w").options
               if o.name == "movflags" for c in o.choices):
        pytest.skip("PyAV lacks hybrid MP4 support")
    if codec not in av.codecs_available:
        pytest.skip(f"PyAV lacks the {codec} encoder")

    fps, key = 15, "observation.images.static_left"
    encoder = video.StreamingVideoEncoder(fps=fps, queue_maxsize=128, encoder_threads=1, vcodec=codec)
    other = video.StreamingVideoEncoder(fps=fps, encoder_threads=1)
    original_start, original_run, original_open = other.start_episode, video._CameraEncoderThread.run, av.open
    assert enable_live_mp4(_dataset(encoder)) is encoder
    assert enable_live_mp4(_dataset(encoder)) is encoder
    assert other.start_episode == original_start
    assert video._CameraEncoderThread.run is original_run
    assert av.open is original_open

    def feed(index):
        encoder.feed_frame(key, np.full((96, 128, 3), 2 * index, dtype=np.uint8))

    encoder.start_episode([key], tmp_path)
    try:
        assert enable_live_mp4(_dataset(encoder)) is None
        path = encoder._video_paths[key]
        for index in range(100):
            feed(index)
        # Keep the encoder open while obtaining a real presentation frame.
        deadline = time.monotonic() + 10
        live = None
        while live is None and time.monotonic() < deadline:
            time.sleep(0.02)
            try:
                with av.open(str(path), "r") as handle:
                    stream = handle.streams.video[0]
                    handle.seek(int(1 / stream.time_base), stream=stream)
                    for frame in handle.decode(stream):
                        if round(frame.time * fps) == fps:
                            live = frame.to_ndarray(format="rgb24")
                            break
            except (OSError, av.error.FFmpegError):
                pass  # File creation and the first muxed fragment can race the reader.
        assert live is not None
        assert encoder._threads[key].is_alive()
        for index in range(100, 120):
            feed(index)
        assert not encoder._dropped_frames
        saved, stats = encoder.finish_episode()[key]
    finally:
        encoder.close()

    assert saved == path and stats
    with av.open(str(saved), "r") as handle:
        stream = handle.streams.video[0]
        assert stream.frames == 120
        assert stream.duration * stream.time_base == 120 / fps
        assert stream.average_rate == fps
        images = list(handle.decode(stream))
        assert len(images) == 120
        assert images[0].time == 0
        np.testing.assert_array_equal(live, images[fps].to_ndarray(format="rgb24"))
