"""A fake streaming encoder and ordinary temporary files only."""

import json
import struct
import threading
import time
from types import SimpleNamespace

import pytest

from dual_flexiv_control.collection import video_index


LAUNCH = "fe" * 16
CAMERAS = {"cam/wrist_right/color": "observation.images.wrist_right",
           "cam/static/left": "observation.images.static_left"}


@pytest.fixture
def setup(tmp_path):
    paths = {key: tmp_path / "video" / f"{key}.mp4" for key in CAMERAS.values()}
    encoder = SimpleNamespace(_video_paths=paths, _dropped_frames={})
    directory = tmp_path / "agent"
    directory.mkdir(mode=0o700)
    index = video_index.LiveVideoIndex(directory, encoder, CAMERAS, 15)
    try:
        yield index, encoder, directory / f"video-{LAUNCH}.idx"
    finally:
        index.close()


def _wait(condition):
    deadline = time.monotonic() + 3
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def test_live_camera_order_timestamps_and_drops(setup):
    idx, encoder, path = setup
    wrist, static = CAMERAS
    samples = {wrist: SimpleNamespace(newest_t_ns=97), static: SimpleNamespace(newest_t_ns=96)}
    idx.record(LAUNCH, samples, 100)
    _wait(path.exists)
    header, first = path.read_bytes().split(b"\n", 1)
    info = json.loads(header)
    assert info == {"launch_id": LAUNCH, "fps": 15, "origin_ns": 100,
                    "cameras": {s: str(encoder._video_paths[k]) for s, k in CAMERAS.items()}}
    assert list(info["cameras"]) == [wrist, static]
    assert first == struct.pack("<qq", 97, 96)
    assert path.stat().st_mode & 0o777 == 0o600

    encoder._dropped_frames[CAMERAS[static]] = 1
    idx.record(LAUNCH, None, 200)
    samples[wrist].newest_t_ns = None
    samples[static].newest_t_ns = 299
    idx.record(LAUNCH, samples, 300)
    _wait(lambda: path.stat().st_size == len(header) + 1 + 3 * 16)
    assert list(struct.iter_unpack("<qq", path.read_bytes().split(b"\n", 1)[1])) == [
        (97, 96), (-1, 0), (-1, 299)]
    idx.close()
    assert not list(path.parent.iterdir())


@pytest.mark.parametrize("fault", ["missing", "public", "link", "existing", "invalid", "changed", "drop"])
def test_failures_do_not_affect_the_recording_or_overwrite_files(setup, fault):
    idx, encoder, path = setup
    other = path.parent.parent / "other"
    other.write_text("untouched")
    if fault == "missing":
        path.parent.rmdir()
    if fault == "public":
        path.parent.chmod(0o755)
    if fault == "link":
        path.symlink_to(other)
    if fault == "existing":
        path.write_text("untouched")
    idx.record("../broken" if fault == "invalid" else LAUNCH, {}, 1)
    if fault in ("drop", "changed"):
        _wait(path.exists)
        if fault == "drop":
            encoder._dropped_frames[CAMERAS["cam/static/left"]] = 2
        idx.record("ab" * 16 if fault == "changed" else LAUNCH, {}, 2)
    _wait(lambda: not idx._worker.is_alive())
    idx.record(LAUNCH, {}, 3)
    assert other.read_text() == "untouched"
    if fault in ("link", "existing"):
        assert path.read_text() == "untouched"
    else:
        assert not path.exists()


def test_backpressure_disables_index_instead_of_skipping_a_row(setup, monkeypatch):
    idx, _, path = setup
    entered, release = threading.Event(), threading.Event()
    publish = video_index._publish

    def blocked(*args):
        assert threading.current_thread() is not threading.main_thread()
        entered.set()
        assert release.wait(timeout=3)
        return publish(*args)

    monkeypatch.setattr(video_index, "_publish", blocked)
    idx.record(LAUNCH, {}, 1)
    try:
        assert entered.wait(timeout=2)
        for stamp in range(idx._queue.maxsize + 1):
            idx.record(LAUNCH, {}, stamp + 2)
        assert idx._disabled
    finally:
        release.set()
    idx.close()
    assert not idx._worker.is_alive()
    assert not path.exists()
