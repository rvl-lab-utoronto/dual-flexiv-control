"""Tests for the dashboard storage backend (dataset discovery + episode deletion).

The pure discovery/formatting paths run with just a hand-written ``meta/info.json``
(no lerobot). The list + delete round-trip is gated on ``lerobot`` being installed,
building a tiny real dataset and exercising re-index + folder-removal.
"""

from __future__ import annotations

from datetime import datetime
from datetime import timezone
import json
import os

import numpy as np
import pytest

from dual_flexiv_control.collection import read_dataset_metadata
from dual_flexiv_control.collection import write_dataset_metadata
from dual_flexiv_control.dashboard import storage


# --------------------------------------------------------------------------- #
# Pure paths (no lerobot)
# --------------------------------------------------------------------------- #


def test_human_size_units():
    assert storage.human_size(0) == "0 B"
    assert storage.human_size(1536) == "1.5 KB"
    assert storage.human_size(3 * 1024**3) == "3.0 GB"


def test_video_download_filename_is_stable_and_portable():
    assert (
        storage._video_filename("dfc/tape measure", 7, "static left")
        == "dfc-tape-measure-episode-0007-static-left.mp4"
    )


def test_episode_collected_date_prefers_metadata_and_falls_back_to_file(tmp_path):
    data = tmp_path / "episode.parquet"
    data.write_bytes(b"parquet")
    legacy_stamp = datetime(2026, 8, 24, 12, tzinfo=timezone.utc).timestamp()
    os.utime(data, (legacy_stamp, legacy_stamp))

    inferred = storage._episode_recorded_at(None, str(data), ())
    legacy = storage.EpisodeInfo(
        storage.EpisodeRef(tmp_path, "dfc/pick", 0),
        4,
        4 / 15,
        ("pick",),
        recorded_at=inferred,
    )
    persisted = storage.EpisodeInfo(
        storage.EpisodeRef(tmp_path, "dfc/pick", 1),
        4,
        4 / 15,
        ("pick",),
        recorded_at="2026-08-27T14:36:06.245466+00:00",
    )

    legacy_expected = datetime.fromtimestamp(
        legacy_stamp, timezone.utc
    ).astimezone().strftime("%Y-%m-%d %H:%M")
    persisted_expected = datetime.fromisoformat(
        "2026-08-27T14:36:06.245466+00:00"
    ).astimezone().strftime("%Y-%m-%d %H:%M")
    assert storage.episode_collected_date(legacy) == legacy_expected
    assert storage.episode_collected_date(persisted) == persisted_expected


def test_episode_download_contains_data_videos_schema_and_eval_metadata(tmp_path):
    data = tmp_path / "episode.parquet"
    video = tmp_path / "camera.mp4"
    data.write_bytes(b"parquet")
    video.write_bytes(b"mp4")
    ds = storage.DatasetInfo(
        repo_id="dfc/pick eval",
        path=str(tmp_path),
        num_episodes=1,
        num_frames=4,
        fps=15.0,
        video_keys=("observation.images.static_left",),
        size_bytes=10,
        kind="eval",
        features={"observation.state": {"dtype": "float32", "shape": [14]}},
    )
    episode = storage.EpisodeInfo(
        ref=storage.EpisodeRef(tmp_path, "dfc/pick eval", 7),
        length=4,
        duration_s=4 / 15,
        tasks=("pick",),
        data_path=str(data),
        videos=(
            storage.EpisodeVideo(
                key="observation.images.static_left",
                label="static_left",
                path=str(video),
                filename="camera.mp4",
                size_bytes=3,
            ),
        ),
        metadata={"rollout": {"completed": True}},
    )

    download = storage.episode_download(ds, episode)
    manifest = json.loads(download.manifest)

    assert download.filename == "dfc-pick-eval-episode-0007.tar.gz"
    assert download.manifest_path == "dfc-pick-eval-episode-0007/manifest.json"
    assert [item.archive_path for item in download.files] == [
        "dfc-pick-eval-episode-0007/data/episode.parquet",
        "dfc-pick-eval-episode-0007/videos/observation.images.static_left.mp4",
    ]
    assert manifest["dataset"]["features"]["observation.state"]["shape"] == [14]
    assert manifest["episode"]["metadata"]["rollout"]["completed"] is True
    assert manifest["files"]["videos"] == {
        "observation.images.static_left": "videos/observation.images.static_left.mp4"
    }
    assert download.size_bytes == len(download.manifest) + 7 + 3


def test_episode_download_requires_finalized_parquet(tmp_path):
    ds = storage.DatasetInfo(
        repo_id="dfc/eval",
        path=str(tmp_path),
        num_episodes=1,
        num_frames=4,
        fps=15.0,
        video_keys=(),
        size_bytes=0,
    )
    episode = storage.EpisodeInfo(
        storage.EpisodeRef(tmp_path, "dfc/eval", 0),
        4,
        4 / 15,
        (),
        data_path=None,
    )

    with pytest.raises(ValueError, match="no finalized Parquet"):
        storage.episode_download(ds, episode)


def test_save_episode_oopsie_annotation_uses_cluster_user_and_detects_stale_files(
    tmp_path,
):
    dataset = tmp_path / "dataset"
    data = dataset / "episode.parquet"
    data.parent.mkdir()
    data.write_bytes(b"first version")
    ds = storage.DatasetInfo(
        repo_id="dfc/pick",
        path=str(dataset),
        num_episodes=1,
        num_frames=4,
        fps=15,
        video_keys=(),
        size_bytes=data.stat().st_size,
    )
    episode = storage.EpisodeInfo(
        ds.episode_ref(0),
        4,
        4 / 15,
        ("pick",),
        data_path=str(data),
    )
    revision = storage.episode_revision(episode)

    saved = storage.save_episode_oopsie_annotation(
        ds,
        episode,
        "kutyash",
        {"outcome": "success"},
        expected_revision=revision,
    )

    assert saved["outcome"] == "success"
    assert storage.episode_oopsie_annotation(ds, 0, "kutyash") == saved

    data.write_bytes(b"a different payload version")
    with pytest.raises(RuntimeError, match="episode changed"):
        storage.save_episode_oopsie_annotation(
            ds,
            episode,
            "kutyash",
            {"outcome": "failure"},
            expected_revision=revision,
        )


def test_selected_episode_download_builds_format_archive_tree(tmp_path, monkeypatch):
    dataset_path = tmp_path / "dataset"
    dataset_path.mkdir()
    ds = storage.DatasetInfo(
        repo_id="dfc/pick",
        path=str(dataset_path),
        num_episodes=2,
        num_frames=8,
        fps=15,
        video_keys=(),
        size_bytes=0,
    )
    episodes = [
        storage.EpisodeInfo(ds.episode_ref(index), 4, 4 / 15, ("pick",))
        for index in (0, 1)
    ]
    monkeypatch.setattr(storage, "_EXPORT_ROOT", tmp_path / "exports")
    storage._EXPORT_ROOT.mkdir()

    def fake_export(refs, destination):
        assert [ref.episode_index for ref in refs] == [0, 1]
        destination.mkdir()
        (destination / "meta.json").write_bytes(b"metadata")

    monkeypatch.setattr(storage, "export_lerobot_subset", fake_export)

    bundle = storage.selected_episode_download(ds, episodes, "lerobot")

    assert bundle.format == "lerobot"
    assert bundle.filename == "dfc-pick-2-episodes-lerobot.tar.gz"
    assert [item.archive_path for item in bundle.files] == [
        "dfc-pick-lerobot/meta.json"
    ]
    assert bundle.size_bytes == len(b"metadata")


def test_oopsie_download_uses_cluster_username_as_operator(tmp_path, monkeypatch):
    dataset_path = tmp_path / "dataset"
    dataset_path.mkdir()
    ds = storage.DatasetInfo(
        repo_id="dfc/pick",
        path=str(dataset_path),
        num_episodes=1,
        num_frames=4,
        fps=15,
        video_keys=(),
        size_bytes=0,
    )
    episodes = [storage.EpisodeInfo(ds.episode_ref(0), 4, 4 / 15, ("pick",))]
    monkeypatch.setattr(storage, "_EXPORT_ROOT", tmp_path / "exports")
    storage._EXPORT_ROOT.mkdir()
    observed = {}

    def fake_identity(username):
        observed["username"] = username
        return object()

    class FakeSink:
        def __init__(self, destination, *, identity):
            self.destination = destination
            self.identity = identity

    def fake_convert(refs, *, reader, transforms, sink):
        assert [ref.episode_index for ref in refs] == [0]
        assert sink.identity is not None
        sink.destination.mkdir()
        (sink.destination / "episode.h5").write_bytes(b"hdf5")

    monkeypatch.setattr(
        storage.OopsieIdentity,
        "from_contributor_config",
        staticmethod(fake_identity),
    )
    monkeypatch.setattr(storage, "OopsieSink", FakeSink)
    monkeypatch.setattr(storage, "convert_episodes", fake_convert)

    bundle = storage.selected_episode_download(
        ds,
        episodes,
        "oopsie",
        cluster_username="jross02",
    )

    assert observed["username"] == "jross02"
    assert bundle.format == "oopsie"
    assert [item.archive_path for item in bundle.files] == [
        "dfc-pick-oopsie/episode.h5"
    ]


def test_selected_episode_download_rejects_unknown_format_and_foreign_ref(tmp_path):
    ds = storage.DatasetInfo(
        repo_id="dfc/pick",
        path=str(tmp_path / "pick"),
        num_episodes=1,
        num_frames=4,
        fps=15,
        video_keys=(),
        size_bytes=0,
    )
    episode = storage.EpisodeInfo(ds.episode_ref(0), 4, 4 / 15, ())
    with pytest.raises(ValueError, match="unknown download format"):
        storage.selected_episode_download(ds, [episode], "csv")

    foreign = storage.EpisodeInfo(
        storage.EpisodeRef(tmp_path / "other", "dfc/other", 0),
        4,
        4 / 15,
        (),
    )
    with pytest.raises(ValueError, match="do not belong"):
        storage.selected_episode_download(ds, [foreign], "lerobot")


def _write_fake_dataset(root, repo_id, *, episodes, frames, fps=15, videos=()):
    ds_dir = os.path.join(root, *repo_id.split("/"))
    os.makedirs(os.path.join(ds_dir, "meta"), exist_ok=True)
    info = {
        "total_episodes": episodes, "total_frames": frames,
        "fps": fps, "video_keys": list(videos),
    }
    with open(os.path.join(ds_dir, "meta", "info.json"), "w") as f:
        json.dump(info, f)
    # a payload file so size is non-zero
    with open(os.path.join(ds_dir, "data.bin"), "wb") as f:
        f.write(b"\0" * 2048)
    return ds_dir


def test_discover_datasets_reads_info(tmp_path):
    _write_fake_dataset(tmp_path, "dfc/pick", episodes=3, frames=18, videos=["observation.images.cam"])
    _write_fake_dataset(tmp_path, "handover", episodes=1, frames=5)
    found = {d.repo_id: d for d in storage.discover_datasets(str(tmp_path))}
    assert set(found) == {"dfc/pick", "handover"}
    pick = found["dfc/pick"]
    assert pick.num_episodes == 3 and pick.num_frames == 18 and pick.fps == 15
    assert pick.video_keys == ("observation.images.cam",)
    assert pick.size_bytes >= 2048


def test_discover_marks_eval_dataset_and_loads_policy_metadata(tmp_path):
    ds_dir = _write_fake_dataset(tmp_path, "dfc/pick_eval", episodes=1, frames=4)
    metadata = {
        "schema_version": 1,
        "kind": "eval",
        "dataset": {"task": {"instruction": "pick"}},
        "episodes": {"0": {"policy": {"name": "openpi"}, "metrics": {}}},
    }
    with open(os.path.join(ds_dir, "meta", "dfc.json"), "w") as f:
        json.dump(metadata, f)

    ds = storage.discover_datasets(str(tmp_path))[0]

    assert ds.kind == "eval"
    assert ds.metadata["episodes"]["0"]["policy"]["name"] == "openpi"


def test_discover_datasets_derives_v3_video_keys_from_features(tmp_path):
    ds_dir = _write_fake_dataset(tmp_path, "dfc/v3", episodes=1, frames=4)
    info_path = os.path.join(ds_dir, "meta", "info.json")
    with open(info_path) as f:
        info = json.load(f)
    info["features"] = {
        "observation.images.left": {"dtype": "video"},
        "observation.state": {"dtype": "float32"},
    }
    with open(info_path, "w") as f:
        json.dump(info, f)

    ds = storage.discover_datasets(str(tmp_path))[0]
    assert ds.video_keys == ("observation.images.left",)


def test_list_episodes_projects_wide_v3_metadata_without_huggingface(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    ds_dir = tmp_path / "dfc" / "wide"
    metadata_dir = ds_dir / "meta" / "episodes" / "chunk-000"
    data_path = ds_dir / "data" / "chunk-000" / "file-000.parquet"
    video_path = (
        ds_dir
        / "videos"
        / "observation.images.static_left"
        / "chunk-000"
        / "file-000.mp4"
    )
    metadata_dir.mkdir(parents=True)
    data_path.parent.mkdir(parents=True)
    video_path.parent.mkdir(parents=True)
    data_path.write_bytes(b"data")
    video_path.write_bytes(b"video")
    info = {
        "codebase_version": "v3.0",
        "total_episodes": 1,
        "total_frames": 9,
        "fps": 15,
        "chunks_size": 1000,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": (
            "videos/{video_key}/chunk-{chunk_index:03d}/"
            "file-{file_index:03d}.mp4"
        ),
        "features": {
            "observation.images.static_left": {"dtype": "video"},
        },
    }
    (ds_dir / "meta" / "info.json").write_text(json.dumps(info))
    columns = {
        "episode_index": pa.array([0], type=pa.int64()),
        "tasks": pa.array([["replug"]], type=pa.list_(pa.string())),
        "length": pa.array([9], type=pa.int64()),
        "dataset_from_index": pa.array([0], type=pa.int64()),
        "dataset_to_index": pa.array([9], type=pa.int64()),
        "data/chunk_index": pa.array([0], type=pa.int64()),
        "data/file_index": pa.array([0], type=pa.int64()),
        "videos/observation.images.static_left/chunk_index": pa.array(
            [0], type=pa.int64()
        ),
        "videos/observation.images.static_left/file_index": pa.array(
            [0], type=pa.int64()
        ),
    }
    # These deliberately wide stats fields are irrelevant to Storage and must
    # remain outside the projected read.
    columns.update(
        {
            f"stats/viz.signal_{index}/mean": pa.array(
                [[float(index)]], type=pa.list_(pa.float64())
            )
            for index in range(256)
        }
    )
    pq.write_table(pa.table(columns), metadata_dir / "file-000.parquet")

    dataset = storage.discover_datasets(str(tmp_path))[0]
    episodes = storage.list_episodes(dataset)

    assert [(episode.index, episode.length, episode.tasks) for episode in episodes] == [
        (0, 9, ("replug",))
    ]
    assert episodes[0].data_path == str(data_path)
    assert [video.path for video in episodes[0].videos] == [str(video_path)]


def test_list_episodes_reads_legacy_v2_jsonl_and_path_templates(tmp_path):
    ds_dir = tmp_path / "dfc" / "legacy"
    meta_dir = ds_dir / "meta"
    data_path = ds_dir / "data" / "chunk-000" / "episode_000007.parquet"
    video_path = (
        ds_dir
        / "videos"
        / "chunk-000"
        / "observation.images.static_left"
        / "episode_000007.mp4"
    )
    meta_dir.mkdir(parents=True)
    data_path.parent.mkdir(parents=True)
    video_path.parent.mkdir(parents=True)
    data_path.write_bytes(b"data")
    video_path.write_bytes(b"video")
    (meta_dir / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "total_episodes": 1,
                "total_frames": 5,
                "fps": 10,
                "chunks_size": 1000,
                "video_keys": ["observation.images.static_left"],
                "data_path": (
                    "data/chunk-{episode_chunk:03d}/"
                    "episode_{episode_index:06d}.parquet"
                ),
                "video_path": (
                    "videos/chunk-{episode_chunk:03d}/{video_key}/"
                    "episode_{episode_index:06d}.mp4"
                ),
            }
        )
    )
    (meta_dir / "episodes.jsonl").write_text(
        json.dumps(
            {
                "episode_index": 7,
                "tasks": ["legacy"],
                "length": 5,
            }
        )
        + "\n"
    )

    dataset = storage.discover_datasets(str(tmp_path))[0]
    episode = storage.list_episodes(dataset)[0]

    assert episode.ref == dataset.episode_ref(7)
    assert episode.duration_s == pytest.approx(0.5)
    assert episode.data_path == str(data_path)
    assert [video.path for video in episode.videos] == [str(video_path)]


def test_discover_empty_and_missing_root(tmp_path):
    assert storage.discover_datasets(str(tmp_path)) == []
    assert storage.discover_datasets(str(tmp_path / "nope")) == []


def test_delete_rejects_empty_and_invalid(tmp_path):
    _write_fake_dataset(tmp_path, "d", episodes=2, frames=4)
    ds = storage.discover_datasets(str(tmp_path))[0]
    with pytest.raises(ValueError):
        storage.delete_episodes(ds, [])
    with pytest.raises(ValueError):
        storage.delete_episodes(ds, [5])


def test_delete_all_removes_folder_without_lerobot(tmp_path):
    # Deleting every episode is a plain rmtree — no lerobot import on this path.
    ds_dir = _write_fake_dataset(tmp_path, "d", episodes=2, frames=4)
    ds = storage.discover_datasets(str(tmp_path))[0]
    assert storage.delete_episodes(ds, [0, 1]) == "dataset-removed"
    assert not os.path.exists(ds_dir)


# --------------------------------------------------------------------------- #
# Real dataset round-trip (needs lerobot)
# --------------------------------------------------------------------------- #

pytest.importorskip("lerobot")


def _build_dataset(root, repo_id, n_episodes, frames_per_ep):
    from hydra import compose, initialize_config_module
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    from dual_flexiv_control.collection import FrameBuilder, LeRobotRecorder
    from dual_flexiv_control.configs import register_configs
    from dual_flexiv_control.streams.ring import Samples
    from dual_flexiv_control.system import build_hardware_nodes

    register_configs()
    GlobalHydra.instance().clear()
    with initialize_config_module(config_module="dual_flexiv_control.conf", version_base=None):
        cfg = compose(config_name="config", overrides=[
            "rig=bimanual",  # wrist_left exists only on the full rig
            "runtime.sim=true",
            "cameras.wrist_left.width=32", "cameras.wrist_left.height=24",
            f"recording.root={root}", f"task.collection.repo_id={repo_id}",
            "task.collection.frequency_hz=15",
        ])
    c = OmegaConf.to_object(cfg)
    c.cameras = {"wrist_left": c.cameras["wrist_left"]}  # single tiny cam
    b = FrameBuilder(c.arms, ["left"], c.cameras, c.task.language_instruction,
                     c.task.state_signals, video=True)
    specs = {
        spec.name: spec
        for node in build_hardware_nodes(c, "storage-test")
        for spec in node.declare_streams()
    }
    b.bind_stream_metadata(specs)

    def smp(v, dt=np.float64):
        return Samples(data=np.asarray(v, dt).reshape(1, -1),
                       t_ns=np.array([1], np.int64), seq=np.array([0], np.int64))

    def obs():
        return {
            name: smp(np.arange(specs[name].dim) % 256, specs[name].dtype)
            for name in b.stream_names
        }

    rec = LeRobotRecorder(c.task.collection, c.recording, b.features())
    for ep in range(n_episodes):
        for i in range(frames_per_ep):
            rec.add_frame(b.build(obs(), {"left": 0.01 * i * np.ones(7)}, {"left": 0.1 * ep}))
        rec.save_episode()
    rec.finalize()


def test_list_and_partial_delete_reindexes(tmp_path):
    root = str(tmp_path)
    _build_dataset(root, "dfc/pick", n_episodes=3, frames_per_ep=6)
    # Only the most recent episode has source-rate data in a resumed dataset.
    dataset_path = tmp_path / "dfc/pick"
    sidecar = "full_rate_proprio/episode_000002"
    (dataset_path / sidecar).mkdir(parents=True)
    (dataset_path / sidecar / "samples.txt").write_text("episode 2")
    write_dataset_metadata(dataset_path, {
        "kind": "eval", "dataset": {}, "episodes": {
            "0": {}, "1": {}, "2": {"full_rate_proprio": {"path": sidecar}},
        },
    })

    ds = storage.discover_datasets(root)[0]
    eps = storage.list_episodes(ds)
    assert [e.index for e in eps] == [0, 1, 2]
    assert [e.ref for e in eps] == [ds.episode_ref(i) for i in range(3)]
    assert all(e.length == 6 for e in eps)
    assert eps[0].duration_s == pytest.approx(6 / 15)
    assert eps[0].tasks and eps[0].tasks[0]

    assert storage.delete_episodes(ds, [1]) == "reindexed"

    ds2 = storage.discover_datasets(root)[0]
    eps2 = storage.list_episodes(ds2)
    assert ds2.num_episodes == 2
    assert [e.index for e in eps2] == [0, 1]  # contiguous re-index
    assert "full_rate_proprio" not in eps2[0].metadata
    new_path = eps2[1].metadata["full_rate_proprio"]["path"]
    assert new_path == "full_rate_proprio/episode_000001"
    assert (dataset_path / new_path / "samples.txt").read_text() == "episode 2"

    # the rebuilt dataset must still load cleanly
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    reloaded = LeRobotDataset(ds2.repo_id, root=ds2.path)
    assert reloaded.num_episodes == 2 and reloaded.num_frames == 12


def test_move_whole_dataset_preserves_shards_and_sidecars(tmp_path, monkeypatch):
    from lerobot.datasets import dataset_tools

    _build_dataset(str(tmp_path), "dfc/source", n_episodes=2, frames_per_ep=6)
    source_path = tmp_path / "dfc/source"
    destination = tmp_path / "dfc/archive_eval"
    sidecar = "full_rate_proprio/episode_000001"
    (source_path / sidecar).mkdir(parents=True)
    (source_path / sidecar / "samples.txt").write_text("episode 1")
    annotations = {"operator": {"outcome": "success"}}
    original = {
        "kind": "eval",
        "dataset": {"task": {"name": "source"}},
        "episodes": {
            "0": {"live_visualization": {"path": "missing"}},
            "1": {
                "full_rate_proprio": {"path": sidecar},
                "episode_annotations": annotations,
            },
        },
    }
    write_dataset_metadata(source_path, original)
    (source,) = storage.discover_datasets(str(tmp_path))
    files = {
        path.relative_to(source_path): path.stat().st_ino
        for path in source_path.rglob("*") if path.is_file() and path.name != "dfc.json"
    }
    assert any(path.suffix == ".mp4" for path in files)

    def no_rebuild(*args, **kwargs):
        pytest.fail("a complete dataset needs no rebuild")

    monkeypatch.setattr(dataset_tools, "merge_datasets", no_rebuild)
    monkeypatch.setattr(dataset_tools, "delete_episodes", no_rebuild)
    replace = os.replace

    def fail_promotion(src, dst):
        if dst == destination:
            raise OSError("promotion failed")
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(storage.os, "replace", fail_promotion)
        with pytest.raises(OSError, match="promotion failed"):
            storage.move_episodes_to_task(tmp_path, [(source, [0, 1])], "archive")
    assert read_dataset_metadata(source_path) == original
    assert not destination.exists()

    result = storage.move_episodes_to_task(tmp_path, [(source, [1, 0])], "archive")
    assert result.removed_sources == ("dfc/source",)
    assert result.destinations == ("dfc/archive_eval",)
    assert not source_path.exists()
    assert not (destination / "DFC_EXPORT_MANIFEST.json").exists()
    for path, inode in files.items():
        assert (destination / path).stat().st_ino == inode
    moved = read_dataset_metadata(destination)
    assert moved["dataset"]["task"]["collection_repo_id"] == "dfc/archive"
    assert moved["episodes"]["1"]["task"]["name"] == "archive"
    assert moved["episodes"]["1"]["episode_annotations"] == annotations
    assert moved["episodes"]["1"]["full_rate_proprio"]["path"] == sidecar
    assert "live_visualization" not in moved["episodes"]["0"]

    # A queued request with the old DatasetInfo must not create an empty
    # recording directory that would block recording to this task again.
    with pytest.raises(FileNotFoundError, match="dfc/source"):
        storage.move_episodes_to_task(tmp_path, [(source, [0])], "other")
    assert not source_path.exists()
    assert not list(tmp_path.glob(".dfc-move-*"))


def test_move_selected_episodes_creates_named_task_and_reindexes_source(tmp_path, monkeypatch):
    from lerobot.datasets import dataset_tools
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = str(tmp_path)
    source_path = tmp_path / "dfc" / "source_task"
    dataset = LeRobotDataset.create(
        repo_id="dfc/source_task",
        fps=15,
        root=source_path,
        robot_type="test",
        use_videos=False,
        features={
            "observation.state": {
                "dtype": "float32",
                "shape": (2,),
                "names": ["q0", "q1"],
            },
            "action": {
                "dtype": "float32",
                "shape": (2,),
                "names": ["a0", "a1"],
            },
        },
    )
    for episode_index in range(3):
        for frame_index in range(6):
            dataset.add_frame(
                {
                    "observation.state": np.asarray(
                        [episode_index, frame_index], dtype=np.float32
                    ),
                    "action": np.asarray(
                        [frame_index, episode_index], dtype=np.float32
                    ),
                    "task": "Original instruction.",
                }
            )
        dataset.save_episode()
    dataset.finalize()
    marker_annotations = {
        str(index): {
            "recorded_at": f"2026-08-31T12:0{index}:00+00:00",
            "marker": f"source-{index}",
            "task": {
                "instruction": "Original instruction.",
                "collection_repo_id": "dfc/source_task",
            },
            "episode_annotations": {
                "kutyash": {"schema": "test", "taxonomy": f"episode-{index}"}
            },
        }
        for index in range(3)
    }
    write_dataset_metadata(
        source_path,
        {
            "schema_version": 1,
            "kind": "collection",
            "dataset": {
                "task": {
                    "instruction": "Original instruction.",
                    "collection_repo_id": "dfc/source_task",
                }
            },
            "episodes": marker_annotations,
        },
    )
    source = next(
        dataset
        for dataset in storage.discover_datasets(root)
        if dataset.repo_id == "dfc/source_task"
    )

    def no_merge(*args, **kwargs):
        pytest.fail("a single subset is already a complete dataset")

    monkeypatch.setattr(dataset_tools, "merge_datasets", no_merge)
    result = storage.move_episodes_to_task(
        root,
        [(source, [2, 0])],
        "sorted_task",
    )

    assert result.task_name == "sorted_task"
    assert result.moved_episodes == 2
    assert result.destinations == ("dfc/sorted_task",)
    assert result.removed_sources == ()
    by_repo = {dataset.repo_id: dataset for dataset in storage.discover_datasets(root)}
    assert set(by_repo) == {"dfc/source_task", "dfc/sorted_task"}
    assert by_repo["dfc/source_task"].num_episodes == 1
    assert by_repo["dfc/sorted_task"].num_episodes == 2

    source_metadata = read_dataset_metadata(by_repo["dfc/source_task"].path)
    assert source_metadata["episodes"]["0"]["marker"] == "source-1"
    moved_metadata = read_dataset_metadata(by_repo["dfc/sorted_task"].path)
    assert moved_metadata["dataset"]["task"] == {
        "instruction": "Original instruction.",
        "collection_repo_id": "dfc/sorted_task",
        "name": "sorted_task",
    }
    assert [
        moved_metadata["episodes"][str(index)]["marker"] for index in range(2)
    ] == ["source-0", "source-2"]
    assert moved_metadata["episodes"]["1"]["episode_annotations"] == (
        marker_annotations["2"]["episode_annotations"]
    )
    assert moved_metadata["episodes"]["0"]["task"] == {
        "instruction": "Original instruction.",
        "collection_repo_id": "dfc/sorted_task",
        "name": "sorted_task",
    }
    assert not any(path.name.startswith(".dfc-move-") for path in tmp_path.iterdir())

    reloaded_source = LeRobotDataset(
        "dfc/source_task", root=by_repo["dfc/source_task"].path
    )
    reloaded_destination = LeRobotDataset(
        "dfc/sorted_task", root=by_repo["dfc/sorted_task"].path
    )
    assert reloaded_source.num_episodes == 1
    assert reloaded_destination.num_episodes == 2


def test_move_refuses_existing_task_without_touching_source(tmp_path):
    source_path = tmp_path / "dfc" / "source"
    target_path = tmp_path / "dfc" / "taken"
    source_path.mkdir(parents=True)
    target_path.mkdir()
    (source_path / "sentinel").write_text("source")
    (target_path / "sentinel").write_text("target")
    source = storage.DatasetInfo(
        repo_id="dfc/source",
        path=str(source_path),
        num_episodes=1,
        num_frames=1,
        fps=1,
        video_keys=(),
        size_bytes=6,
    )

    with pytest.raises(FileExistsError, match="dfc/taken"):
        storage.move_episodes_to_task(
            tmp_path,
            [(source, [0])],
            "taken",
        )

    assert (source_path / "sentinel").read_text() == "source"
    assert (target_path / "sentinel").read_text() == "target"


def test_move_merges_a_complete_source_and_a_subset_in_repo_order(tmp_path):
    for repo in ("a", "b"):
        _build_dataset(str(tmp_path), f"dfc/{repo}", n_episodes=2, frames_per_ep=6)
        write_dataset_metadata(tmp_path / "dfc" / repo, {
            "kind": "collection",
            "episodes": {str(i): {"marker": f"{repo}-{i}"} for i in range(2)},
        })
    a, b = storage.discover_datasets(str(tmp_path))
    result = storage.move_episodes_to_task(tmp_path, [(b, [1]), (a, [1, 0])], "combined")
    assert result.removed_sources == ("dfc/a",)
    remainder, combined = storage.discover_datasets(str(tmp_path))
    assert remainder.metadata["episodes"]["0"]["marker"] == "b-0"
    assert combined.num_frames == 18
    assert [ep.metadata["marker"] for ep in storage.list_episodes(combined)] == [
        "a-0", "a-1", "b-1",
    ]


def test_move_appends_to_existing_storage_path_and_preserves_sidecars(tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def build(repo_id, episode_count):
        path = tmp_path.joinpath(*repo_id.split("/"))
        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            fps=15,
            root=path,
            robot_type="test",
            use_videos=False,
            features={
                "observation.state": {"dtype": "float32", "shape": (1,)},
                "action": {"dtype": "float32", "shape": (1,)},
            },
        )
        for episode_index in range(episode_count):
            for frame_index in range(2):
                dataset.add_frame(
                    {
                        "observation.state": np.asarray(
                            [episode_index], dtype=np.float32
                        ),
                        "action": np.asarray([frame_index], dtype=np.float32),
                        "task": "instruction",
                    }
                )
            dataset.save_episode()
        dataset.finalize()
        return path

    source_path = build("dfc/source", 2)
    destination_path = build("dfc/target", 1)

    def metadata(repo_id, markers):
        return {
            "schema_version": 1,
            "kind": "collection",
            "dataset": {
                "task": {
                    "name": repo_id.rsplit("/", 1)[-1],
                    "collection_repo_id": repo_id,
                }
            },
            "episodes": {
                str(index): {
                    "marker": marker,
                    "task": {"collection_repo_id": repo_id},
                    "full_rate_proprio": {
                        "format": "test",
                        "path": f"full_rate_proprio/episode_{index:06d}",
                    },
                }
                for index, marker in enumerate(markers)
            },
        }

    write_dataset_metadata(source_path, metadata("dfc/source", ["source-0", "source-1"]))
    write_dataset_metadata(destination_path, metadata("dfc/target", ["target-0"]))
    for path, values in (
        (source_path, ["source-0", "source-1"]),
        (destination_path, ["target-0"]),
    ):
        for index, value in enumerate(values):
            sidecar = path / "full_rate_proprio" / f"episode_{index:06d}"
            sidecar.mkdir(parents=True)
            (sidecar / "samples.txt").write_text(value)

    by_repo = {
        dataset.repo_id: dataset
        for dataset in storage.discover_datasets(str(tmp_path))
    }
    # A label was saved after the Storage tab populated its destination menu.
    latest = read_dataset_metadata(destination_path)
    latest["episodes"]["0"]["metrics"] = {"success": True}
    write_dataset_metadata(destination_path, latest)
    result = storage.move_episodes_to_task(
        tmp_path,
        [(by_repo["dfc/source"], [1])],
        existing_destinations={"collection": by_repo["dfc/target"]},
    )

    assert result.task_name == "target"
    assert result.destinations == ("dfc/target",)
    refreshed = {
        dataset.repo_id: dataset
        for dataset in storage.discover_datasets(str(tmp_path))
    }
    assert refreshed["dfc/source"].num_episodes == 1
    assert refreshed["dfc/target"].num_episodes == 2
    target_metadata = read_dataset_metadata(destination_path)
    assert target_metadata["episodes"]["0"]["metrics"] == {"success": True}
    assert [target_metadata["episodes"][str(i)]["marker"] for i in range(2)] == [
        "target-0",
        "source-1",
    ]
    assert target_metadata["episodes"]["1"]["task"] == {
        "collection_repo_id": "dfc/target",
        "name": "target",
    }
    assert (
        destination_path
        / "full_rate_proprio"
        / "episode_000001"
        / "samples.txt"
    ).read_text() == "source-1"
    assert (
        source_path / "full_rate_proprio" / "episode_000000" / "samples.txt"
    ).read_text() == "source-0"
