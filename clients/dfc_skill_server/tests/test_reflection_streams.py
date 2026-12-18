"""Offline stream paging, episode identity and shared-file boundaries."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from dfc_skill_server.reflection_streams import EpisodeStreams

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
LAUNCH = "a" * 32
CAMERA = "observation.images.wrist_right"


@pytest.fixture
def dataset(tmp_path):
    meta = tmp_path / "meta"
    (meta / "episodes").mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({
        "fps": 10, "data_path": "data-{file_index}.parquet", "video_path": "video-{file_index}.mp4",
        "features": {CAMERA: {"dtype": "video"}, "action": {"dtype": "float32", "names": ["x"]}},
    }))
    episode = {"policy": {"server": {"skill": {"launch_id": LAUNCH}}},
               "rollout": {"recorded_timesteps": 3}}
    (meta / "dfc.json").write_text(json.dumps({"episodes": {"1": episode}}))
    pq.write_table(pa.table({
        "episode_index": [0, 1], "length": [3, 3],
        "data/chunk_index": [0, 0], "data/file_index": [2, 2],
        f"videos/{CAMERA}/chunk_index": [0, 0], f"videos/{CAMERA}/file_index": [3, 3],
        f"videos/{CAMERA}/from_timestamp": [0., .3], f"videos/{CAMERA}/to_timestamp": [.3, .6],
    }), meta / "episodes" / "file-000.parquet")
    pq.write_table(pa.table({
        "episode_index": [0] * 3 + [1] * 3, "frame_index": [0, 1, 2] * 2,
        "viz.tick_timestamp_ns": [10, 20, 30] * 2, "timestamp": [0., .1, .2] * 2,
        "action": [[9.]] * 3 + [[1.], [float("nan")], [3.]],
        "viz.left.gripper": [[0.]] * 3 + [[.03], [.04], [.05]],
        "viz_meta.left.gripper.valid": [1, 1, 1, 0, 1, 1],
        "viz_meta.left.gripper.timestamp_ns": [9, 19, 29, 9, 19, 31],
    }), tmp_path / "data-2.parquet")
    return tmp_path


def test_aligned_data_and_causal_replay(dataset):
    s = EpisodeStreams(dataset, 1, LAUNCH)
    catalog = s.catalog()
    assert catalog["frames"] == 3 and catalog["fps"] == 10 and catalog["cameras"] == [CAMERA]
    assert "action" in catalog["frame_columns"] and not catalog["full_rate"]
    actions = s.read("action")
    assert actions["metadata"]["names"] == ["x"]
    assert [r["action"] for r in actions["rows"]] == [[1.], [None], [3.]]
    json.dumps(actions, allow_nan=False)
    assert [r["frame_index"] for r in s.read("frame_index", stride="2")["rows"]] == [0, 2]
    assert s.sample_at(29, ["viz.left.gripper", "unknown"]) == {
        "frame_index": 1, "viz.tick_timestamp_ns": 20, "viz.left.gripper": [.04]}
    assert s.read("viz.left.gripper")["rows"][0]["viz_meta.left.gripper.valid"] == 0
    assert "viz.left.gripper" not in s.sample_at(10, ["viz.left.gripper"])
    assert "viz.left.gripper" not in s.sample_at(30, ["viz.left.gripper"])
    assert s.sample_at(30, ["action"])["action"] == [3.]
    with pytest.raises(ValueError):
        s.sample_at(9, ["action"])


def test_source_rate_paging_across_row_groups(dataset):
    folder = dataset / "full_rate_proprio/episode_000001"
    folder.mkdir(parents=True)
    rows = [{"stream": k, "timestamp_ns": 100 + i, "episode_time_s": i / 200,
             "sequence_index": i * 2, "values": [float(i) if k == "left/q" else float("inf")]}
            for i in range(8) for k in ("left/q", "right/wrench")]
    pq.write_table(pa.Table.from_pylist(rows), folder / "samples.parquet", row_group_size=3)
    counts = {"left/q": 8, "right/wrench": 8}
    ref = {"path": str(folder.relative_to(dataset)), "format": "dfc.full_rate_proprio.v1",
           "samples": 16, "streams": counts}
    path = dataset / "meta/dfc.json"
    data = json.loads(path.read_text())
    data["episodes"]["1"]["full_rate_proprio"] = ref
    path.write_text(json.dumps(data))
    manifest = {**ref, "episode_index": 1, "streams": {k: {"samples": n} for k, n in counts.items()}}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    s = EpisodeStreams(dataset, 1, LAUNCH)
    assert s.catalog()["full_rate"] == counts
    result = s.read("left/q", start="1", count="20", stride="3")
    assert [r["sequence_index"] for r in result["rows"]] == [2, 8, 14]
    assert [r["values"] for r in result["rows"]] == [[1.], [4.], [7.]]
    assert s.read("right/wrench", "7")["rows"][0]["values"] == [None]
    manifest["episode_index"] = 0
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        EpisodeStreams(dataset, 1, LAUNCH)


def test_shared_video_uses_only_episode_frames(dataset):
    av = pytest.importorskip("av")
    import cv2

    with av.open(str(dataset / "video-3.mp4"), "w") as video:
        stream = video.add_stream("mpeg4", rate=10)
        stream.width = stream.height = 64
        for i in range(6):
            rgb = np.full((64, 64, 3), (40 * i, 30, 10), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            video.mux(stream.encode(frame))
        video.mux(stream.encode())
    s = EpisodeStreams(dataset, 1, LAUNCH)
    for index in (0, 2):
        image = cv2.imdecode(np.frombuffer(s.frame(CAMERA, str(index)), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert image[..., 2].mean() == pytest.approx((index + 3) * 40, abs=5)
        native = s.rgb(CAMERA, index)
        assert native.shape == (64, 64, 3) and native.dtype == np.uint8
        assert native.mean(axis=(0, 1)) == pytest.approx([(index + 3) * 40, 30, 10], abs=5)
    for args in [(CAMERA, "-1"), (CAMERA, "3"), ("../file", "0")]:
        with pytest.raises(ValueError):
            s.frame(*args)


def test_depth_recording_round_trip_and_clock_checks(dataset):
    from dual_flexiv_control.recording import LiveVisualizationSidecar

    static, wrist = "cam/static/depth", "cam/wrist_right/depth"
    metadata = {name: SimpleNamespace(dtype="float32", sample_shape=(16, 32)) for name in (static, wrist)}
    writer = LiveVisualizationSidecar(dataset, 1, metadata, "test", fps=10)
    for i in range(3):
        values = np.full((16, 32), 0.4 + i * 0.01, dtype=np.float32)
        values[0, :7] = [np.nan, 0, 65.535, 65.536, 0.001, .1234, .1236]
        snapshot = {static: SimpleNamespace(newest=values, newest_t_ns=9 + 10 * i)}
        if i == 0:
            snapshot[wrist] = SimpleNamespace(newest=values, newest_t_ns=7)
        writer.add_frame(snapshot, 10 + i * 10)
        values.fill(0)
    path = dataset / "meta/dfc.json"
    data = json.loads(path.read_text())
    data["episodes"]["1"]["live_visualization"] = {"format": writer.FORMAT, "path": writer.commit(), "frames": 3}
    path.write_text(json.dumps(data))
    s = EpisodeStreams(dataset, 1, LAUNCH)
    assert s.catalog()["depth_mm"][static]["shape"] == [16, 32]
    assert s.catalog()["depth_mm"][wrist]["missing_frames"] == 2
    assert s.read(static)["rows"][0]["age_s"] == pytest.approx(1e-9)
    for i in (2, 0, 1):
        mm, stamp = s.depth_mm(static, i, tick=10 + 10 * i)
        assert mm.dtype == np.uint16 and stamp == 9 + 10 * i
        assert mm[3, 4] == 400 + 10 * i
        assert mm[0, :7].tolist() == [0, 0, 65535, 0, 1, 123, 124]
    assert s.depth_patch(wrist, "0", "1", "0", "2")["mm"] == [[0, 65535]]
    assert s.frame(static, "1").startswith(b"\xff\xd8")
    assert [r["valid"] for r in s.read(wrist)["rows"]] == [True, False, False]
    with pytest.raises(ValueError, match="valid depth"):
        s.depth_mm(wrist, 1)
    with pytest.raises(ValueError, match="ticks"):
        s.depth_mm(static, 2, tick=25)
    with pytest.raises(ValueError, match="patch"):
        s.depth_patch(static, 1, "31", "0", "2")
    manifest = writer.final_dir / "manifest.json"
    corrupted = json.loads(manifest.read_text())
    corrupted["streams"][static]["file"] = "../other.mkv"
    manifest.write_text(json.dumps(corrupted))
    with pytest.raises(ValueError, match="depth stream"):
        EpisodeStreams(dataset, 1, LAUNCH)


def test_launch_and_file_checks(dataset):
    with pytest.raises(ValueError):
        EpisodeStreams(dataset, 1, "b" * 32)
    path = dataset / "data-2.parquet"
    path.rename(dataset / "other.parquet")
    path.symlink_to("other.parquet")
    with pytest.raises(ValueError, match="unsafe"):
        EpisodeStreams(dataset, 1, LAUNCH)


@pytest.mark.parametrize("args", [("action", "-1"), ("action", "3"), ("action", "0", "201"),
                                  ("action", "0", "0"), ("action", "0", "1", "0"), ("../meta/info.json",)])
def test_invalid_page(dataset, args):
    with pytest.raises(ValueError):
        EpisodeStreams(dataset, 1, LAUNCH).read(*args)
