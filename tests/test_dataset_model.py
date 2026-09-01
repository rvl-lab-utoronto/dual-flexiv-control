"""Source-neutral episode references and lossless LeRobot loading."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.datasets import EpisodeData
from dual_flexiv_control.datasets import EpisodeAsset
from dual_flexiv_control.datasets import EpisodeReader
from dual_flexiv_control.datasets import EpisodeRef


def test_episode_ref_is_absolute_hashable_and_json_safe(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ref = EpisodeRef("datasets/dfc/pick", "dfc/pick", np.int64(3))

    assert ref.dataset_path == tmp_path / "datasets" / "dfc" / "pick"
    assert ref.key == (str(ref.dataset_path), "dfc/pick", 3)
    assert ref.label == "dfc/pick#3"
    assert ref.to_dict() == {
        "dataset_path": str(ref.dataset_path),
        "repo_id": "dfc/pick",
        "episode_index": 3,
    }
    assert EpisodeRef.from_dict(ref.to_dict()) == ref
    assert EpisodeRef.from_dataset(
        SimpleNamespace(path=ref.dataset_path, repo_id=ref.repo_id), 3
    ) == ref


@pytest.mark.parametrize("repo_id", ["", "/absolute", "a//b", "a/../b", "./a"])
def test_episode_ref_rejects_ambiguous_repo_ids(tmp_path, repo_id):
    with pytest.raises(ValueError, match="repo_id"):
        EpisodeRef(tmp_path, repo_id, 0)


def test_episode_ref_rejects_invalid_index(tmp_path):
    with pytest.raises(ValueError, match="non-negative"):
        EpisodeRef(tmp_path, "dfc/pick", -1)
    with pytest.raises(TypeError, match="integer"):
        EpisodeRef(tmp_path, "dfc/pick", 1.5)


def test_episode_data_has_stable_outer_containers_and_derived_values(tmp_path):
    frames = [{"timestamp": np.float32(0), "action": np.arange(2)}]
    episode = EpisodeData(
        ref=EpisodeRef(tmp_path, "dfc/pick", 0),
        fps=20,
        features={"action": {"dtype": "float32", "shape": [2]}},
        frames=frames,
        tasks=["pick"],
        metadata={"success": True},
        source_metadata={"format": "test"},
        transform_history=[{"name": "test", "version": 1}],
        assets={
            "observation.images.cam": EpisodeAsset(
                "observation.images.cam", tmp_path / "cam.mp4", "video/mp4"
            )
        },
    )
    frames.append({"timestamp": np.float32(1)})

    assert episode.frame_count == 1
    assert episode.duration_s == pytest.approx(0.05)
    assert episode.tasks == ("pick",)
    assert episode.metadata == {"success": True}
    assert episode.transform_history == ({"name": "test", "version": 1},)
    assert episode.assets["observation.images.cam"].path == tmp_path / "cam.mp4"
    assert isinstance(episode, EpisodeData)


def test_episode_data_rejects_invalid_transform_history(tmp_path):
    with pytest.raises(TypeError, match="transform history"):
        EpisodeData(
            ref=EpisodeRef(tmp_path, "dfc/pick", 0),
            fps=20,
            features={},
            frames=(),
            transform_history=("not metadata",),
        )


def test_episode_reader_protocol_is_runtime_checkable():
    class Reader:
        format_name = "test"

        def read_episode(self, ref):
            return ref

    assert isinstance(Reader(), EpisodeReader)


def test_lerobot_reader_preserves_columns_and_annotations(tmp_path):
    pytest.importorskip("lerobot")
    from test_replay import _build_dataset

    from dual_flexiv_control.collection.dataset_metadata import add_episode_metadata
    from dual_flexiv_control.collection.dataset_metadata import initialize_dataset_metadata
    from dual_flexiv_control.dashboard import storage
    from dual_flexiv_control.datasets.lerobot import LeRobotEpisodeReader

    _build_dataset(str(tmp_path), "dfc/source", n_episodes=1, frames_per_ep=3)
    dataset_path = tmp_path / "dfc" / "source"
    initialize_dataset_metadata(
        dataset_path,
        kind="eval",
        dataset={"task": {"instruction": "pick"}},
    )
    add_episode_metadata(dataset_path, 0, {"metrics": {"success": True}})
    dataset = storage.discover_datasets(str(tmp_path))[0]

    episode = LeRobotEpisodeReader().read_episode(dataset.episode_ref(0))

    assert episode.ref == dataset.episode_ref(0)
    assert episode.frame_count == 3
    assert episode.tasks
    assert episode.metadata == {"metrics": {"success": True}}
    assert episode.source_metadata["format"] == "lerobot"
    assert episode.source_metadata["episode"]["episode_index"] == 0
    assert set(episode.features) <= set(episode.frames[0])
    assert "observation.state" in episode.frames[0]
    assert "action" in episode.frames[0]
    assert any(key.startswith("observation.images.") for key in episode.frames[0])
    assert isinstance(episode.frames[0]["observation.state"], np.ndarray)
    assert set(episode.assets) == {"observation.images.wrist_left"}

    compact = LeRobotEpisodeReader(decode_videos=False).read_episode(
        dataset.episode_ref(0)
    )
    assert not any(
        key.startswith("observation.images.") for key in compact.frames[0]
    )
    assert compact.assets == episode.assets
