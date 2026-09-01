"""DFC bridge to the installed official OopsieData annotation application."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from dual_flexiv_control.collection import read_dataset_metadata
from dual_flexiv_control.collection import write_dataset_metadata
from dual_flexiv_control.dashboard import oopsie_annotator
from dual_flexiv_control.dashboard import storage
from dual_flexiv_control.datasets import EpisodeAsset
from dual_flexiv_control.datasets import EpisodeData
from dual_flexiv_control.datasets import oopsie_annotation_attrs
from dual_flexiv_control.datasets import read_oopsie_annotation_attrs


def _selection(tmp_path, monkeypatch):
    from oopsie_data_tools.annotation_tool.episode_recorder import write_mp4

    dataset = tmp_path / "dataset"
    data = dataset / "episode.parquet"
    video = dataset / "camera.mp4"
    dataset.mkdir()
    data.write_bytes(b"immutable parquet")
    write_mp4(video, np.zeros((10, 180, 180, 3), dtype=np.uint8), 10)
    existing = oopsie_annotation_attrs(
        {"outcome": "success"},
        annotated_at="2026-08-31T11:00:00+00:00",
    )
    episode_metadata = {
        "recorded_at": "2026-08-31T10:00:00+00:00",
        # A DFC metric is not a human OopsieData annotation.
        "metrics": {"success": True},
        "episode_annotations": {"qtcc": existing},
    }
    write_dataset_metadata(
        dataset,
        {
            "schema_version": 1,
            "kind": "collection",
            "episodes": {"0": episode_metadata},
        },
    )
    ds = storage.DatasetInfo(
        repo_id="dfc/pick",
        path=str(dataset),
        num_episodes=1,
        num_frames=10,
        fps=10,
        video_keys=("observation.images.static",),
        size_bytes=data.stat().st_size + video.stat().st_size,
        kind="collection",
    )
    episode = storage.EpisodeInfo(
        ds.episode_ref(0),
        10,
        1.0,
        ("Pick up the object.",),
        data_path=str(data),
        videos=(
            storage.EpisodeVideo(
                key="observation.images.static",
                label="static",
                path=str(video),
                filename="camera.mp4",
                size_bytes=video.stat().st_size,
            ),
        ),
        metadata=episode_metadata,
    )
    frames = tuple(
        {
            "observation.state": np.asarray(
                [0.01 * index, 0.09 - 0.005 * index], dtype=np.float32
            ),
            "action": np.asarray(
                [0.02 * index, index / 9], dtype=np.float32
            ),
        }
        for index in range(10)
    )
    source_episode = EpisodeData(
        ref=episode.ref,
        fps=10,
        features={
            "observation.state": {
                "dtype": "float32",
                "shape": [2],
                "names": ["left.q.0", "left.gripper.0"],
            },
            "action": {
                "dtype": "float32",
                "shape": [2],
                "names": ["left.q_d.0", "left.gripper"],
            },
            "observation.images.static": {
                "dtype": "video",
                "shape": [180, 180, 3],
                "names": ["height", "width", "channels"],
            },
        },
        frames=frames,
        tasks=episode.tasks,
        metadata=episode_metadata,
        assets={
            "observation.images.static": EpisodeAsset(
                "observation.images.static",
                video,
                "video/mp4",
            )
        },
    )

    class FakeReader:
        format_name = "lerobot"

        def read_episode(self, ref):
            assert ref == source_episode.ref
            return source_episode

    monkeypatch.setattr(
        oopsie_annotator,
        "LeRobotEpisodeReader",
        lambda *, decode_videos: FakeReader(),
    )
    config = tmp_path / "oopsie-config"
    config.mkdir()
    (config / "contributor_config.yaml").write_text(
        "lab_id: registered_lab\nhuggingface_token: hf_secret\n"
    )
    monkeypatch.setenv("OOPSIE_CONFIG_DIR", str(config))
    return ds, episode, data, video


def test_task_workspace_tracks_rollouts_across_source_datasets(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    h5py = pytest.importorskip("h5py")
    sources = []
    episodes = []
    for ordinal, (leaf, kind) in enumerate(
        (("pick", "collection"), ("pick_eval", "eval"))
    ):
        dataset_path = tmp_path / leaf
        dataset_path.mkdir()
        data_path = dataset_path / "episode.parquet"
        data_path.write_bytes(f"episode-{ordinal}".encode())
        dataset = storage.DatasetInfo(
            repo_id=f"dfc/{leaf}",
            path=str(dataset_path),
            num_episodes=1,
            num_frames=2,
            fps=10,
            video_keys=(),
            size_bytes=data_path.stat().st_size,
            kind=kind,
        )
        episode = storage.EpisodeInfo(
            dataset.episode_ref(0),
            2,
            0.2,
            ("Pick up the object.",),
            data_path=str(data_path),
        )
        sources.append((dataset, (episode,)))
        episodes.append(episode)

    class FakeSink:
        def __init__(self, destination, *, identity):
            self.destination = destination
            self.identity = identity

    def fake_convert(refs, *, reader, transforms, sink):
        del reader, transforms
        sink.destination.mkdir(parents=True)
        for ordinal, ref in enumerate(refs):
            with h5py.File(sink.destination / f"episode-{ordinal}.h5", "w") as handle:
                handle.attrs["dfc_source_ref"] = json.dumps(ref.to_dict())
        return SimpleNamespace(output_path=sink.destination)

    monkeypatch.setattr(
        oopsie_annotator.OopsieIdentity,
        "from_contributor_config",
        staticmethod(lambda _annotator: object()),
    )
    monkeypatch.setattr(oopsie_annotator, "OopsieSink", FakeSink)
    monkeypatch.setattr(oopsie_annotator, "convert_episodes", fake_convert)
    monkeypatch.setattr(
        oopsie_annotator,
        "LeRobotEpisodeReader",
        lambda *, decode_videos: object(),
    )

    workspace = oopsie_annotator.prepare_task_workspace(
        tuple(sources),
        "kutyash",
    )
    try:
        assert [target.episode for target in workspace.targets] == episodes
        assert [target.dataset_kind for target in workspace.targets] == [
            "collection",
            "eval",
        ]
        assert [target.dataset_path for target in workspace.targets] == [
            str((tmp_path / "pick").absolute()),
            str((tmp_path / "pick_eval").absolute()),
        ]
    finally:
        shutil.rmtree(workspace.cleanup_root, ignore_errors=True)


def test_workspace_is_full_oopsie_episode_and_syncs_official_attrs(
    tmp_path, monkeypatch
):
    h5py = pytest.importorskip("h5py")
    from oopsie_data_tools.annotation_tool.annotator_server import app
    from oopsie_data_tools.annotation_tool.annotator_server import configure_runtime

    ds, episode, data, video = _selection(tmp_path, monkeypatch)
    original_data = data.read_bytes()
    original_video = video.read_bytes()
    workspace = oopsie_annotator.prepare_task_workspace(
        ((ds, (episode,)),),
        "kutyash",
    )
    try:
        target = workspace.targets[0]
        with h5py.File(target.h5_path, "r") as handle:
            assert handle.attrs["schema"] == "oopsiedata_format_v1"
            assert handle.attrs["language_instruction"] == "Pick up the object."
            assert handle.attrs["lab_id"] == "registered_lab"
            assert handle.attrs["operator_name"] == "kutyash"
            assert handle.attrs["robot_profile"] != "{}"
            assert handle["observations/robot_states/joint_position"].shape == (10, 1)
            assert handle["observations/robot_states/gripper_position"].shape == (
                10,
                1,
            )
            assert handle["actions/joint_position"].shape == (10, 1)
            assert handle["actions/gripper_position"].shape == (10, 1)
            assert "qtcc" in handle["episode_annotations"]
            assert "kutyash" not in handle["episode_annotations"]
            assert "static" in handle["observations/video_paths"]

        configure_runtime(workspace.root, "kutyash", browse_only=True)
        client = app.test_client()
        index = client.get("/")
        assert index.status_code == 200
        assert b"Robot Rollout Annotation" in index.data
        listing = client.get("/api/h5/list").get_json()
        assert [item["rel_path"] for item in listing] == [target.h5_path.name]
        sample = client.get(
            "/api/h5/sample", query_string={"path": target.h5_path.name}
        ).get_json()
        assert set(sample["video_urls"]) == {"static"}
        fields = sample["episode_fields"]
        assert fields["robot_profile"]["robot_name"] == "flexiv_rizon_4s"
        assert fields["robot_states"]["joint_position"]["shape"] == [10, 1]
        saved = client.post(
            "/api/h5/annotations",
            query_string={"path": target.h5_path.name},
            json={
                "outcome": "failure",
                "episode_description": "The object slipped.",
                "failure_category": ["grasp"],
                "severity": "low",
                "additional_notes": "Retry.",
            },
        )
        assert saved.status_code == 200
        assert saved.get_json()["status"] == "saved"

        fingerprints = {}
        assert oopsie_annotator.sync_workspace(workspace, fingerprints) == 1
        assert oopsie_annotator.sync_workspace(workspace, fingerprints) == 0

        metadata = read_dataset_metadata(ds.path)
        attrs = metadata["episodes"]["0"]["episode_annotations"]["kutyash"]
        assert set(attrs) == {
            "schema",
            "source",
            "timestamp",
            "episode_description",
            "taxonomy_schema",
            "additional_notes",
            "success",
            "taxonomy",
        }
        assert read_oopsie_annotation_attrs(attrs) == {
            "outcome": "failure",
            "episode_description": "The object slipped.",
            "failure_category": ["grasp"],
            "severity": "low",
            "additional_notes": "Retry.",
        }
        assert data.read_bytes() == original_data
        assert video.read_bytes() == original_video
    finally:
        shutil.rmtree(workspace.cleanup_root, ignore_errors=True)


def test_workspace_refuses_to_attach_after_source_episode_changes(
    tmp_path, monkeypatch
):
    h5py = pytest.importorskip("h5py")
    from oopsie_data_tools.annotation_tool.annotation_schema import write_annotation_attrs

    ds, episode, data, _video = _selection(tmp_path, monkeypatch)
    workspace = oopsie_annotator.prepare_workspace(ds, (episode,), "kutyash")
    try:
        with h5py.File(workspace.targets[0].h5_path, "r+") as handle:
            group = handle.require_group("episode_annotations").require_group("kutyash")
            write_annotation_attrs(group, {"outcome": "success"})
        data.write_bytes(b"reindexed payload")

        with pytest.raises(RuntimeError, match="changed while annotating"):
            oopsie_annotator.sync_workspace(workspace)
    finally:
        shutil.rmtree(workspace.cleanup_root, ignore_errors=True)
