"""Exercise each local consumer against real LeRobot v3 tables."""

import json
from pathlib import Path

import numpy as np
import pytest

from dual_flexiv_control.dashboard import storage, training_dataset
from dual_flexiv_control.datasets import LeRobotEpisodeReader, export_lerobot_subset
from dual_flexiv_control.skills import skill_from_episode_ref
from dual_flexiv_control.viser import replay as viser_replay


pytest.importorskip("lerobot")
pq = pytest.importorskip("pyarrow.parquet")


@pytest.fixture
def recordings(tmp_path, monkeypatch):
    from lerobot.datasets import dataset_metadata, dataset_tools
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path / "recordings"
    for name, values in (("source", [10, 20, 30]), ("target", [40])):
        repo_id = f"dfc/{name}"
        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            root=root / repo_id,
            fps=15,
            robot_type="test",
            use_videos=False,
            features={
                "observation.state": {
                    "dtype": "float32",
                    "shape": (2,),
                    "names": ["left.q.0", "left.q.1"],
                },
                "action": {
                    "dtype": "float32",
                    "shape": (2,),
                    "names": ["left.q_d.0", "left.q_d.1"],
                },
            },
        )
        for value in values:
            for frame in range(2):
                dataset.add_frame(
                    {
                        "observation.state": np.array([value, frame], dtype=np.float32),
                        "action": np.array([frame, value], dtype=np.float32),
                        "task": name,
                    }
                )
            dataset.save_episode()
        dataset.finalize()

    # Catch bypasses in LeRobot's own nested constructors during merge/delete
    # as well as in the dashboard's first open of each source.
    def unprojected(root):
        pytest.fail(f"unprojected episode metadata load at {root}")

    monkeypatch.setattr(dataset_metadata, "load_episodes", unprojected)
    monkeypatch.setattr(dataset_tools, "load_episodes", unprojected)
    by_repo = {ds.repo_id: ds for ds in storage.discover_datasets(str(root))}
    return by_repo["dfc/source"], by_repo["dfc/target"]


def _check_statistics(path, expected):
    """Each episode's first state coordinate identifies its source after reindexing."""
    meta = Path(path) / "meta"
    table = pq.read_table(
        meta / "episodes", columns=["episode_index", "stats/observation.state/mean"]
    )
    rows = table.sort_by("episode_index").to_pylist()
    assert [row["episode_index"] for row in rows] == list(range(len(expected)))
    assert [row["stats/observation.state/mean"][0] for row in rows] == expected
    stats = json.loads((meta / "stats.json").read_text())
    assert stats["observation.state"]["mean"][0] == pytest.approx(np.mean(expected))


def test_partial_move_appends_and_keeps_stats_on_both_sides(recordings, tmp_path):
    source, target = recordings
    storage.move_episodes_to_task(
        tmp_path / "recordings",
        [(source, [1])],
        existing_destinations={"collection": target},
    )
    _check_statistics(source.path, [10, 30])
    _check_statistics(target.path, [40, 20])


def test_stale_replay_after_move_does_not_recreate_source(recordings, tmp_path):
    source, _ = recordings
    ref = source.episode_ref(0)
    storage.move_episodes_to_task(
        tmp_path / "recordings", [(source, [0, 1, 2])], "renamed"
    )
    _check_statistics(tmp_path / "recordings/dfc/renamed", [10, 20, 30])
    with pytest.raises(FileNotFoundError):
        viser_replay.read_episode(ref)
    assert not ref.dataset_path.exists()


def test_standalone_export_and_delete_keep_stats(recordings, tmp_path):
    source, _ = recordings
    subset = export_lerobot_subset([source.episode_ref(1)], tmp_path / "export")
    _check_statistics(subset, [20])
    storage.delete_episodes(source, [1])
    _check_statistics(source.path, [10, 30])


def test_episode_readers_use_projected_metadata(recordings):
    source, _ = recordings
    ref = source.episode_ref(1)
    episode = LeRobotEpisodeReader().read_episode(ref)
    np.testing.assert_array_equal(episode.frames[0]["observation.state"], [20, 0])
    frames, _ = viser_replay.read_episode(ref)
    np.testing.assert_array_equal(frames[0]["real_q"]["left"], [20, 0])
    skill = skill_from_episode_ref(ref, "test")
    np.testing.assert_array_equal(skill.q["left"], [[0, 20], [1, 20]])


def test_rerun_replay_uses_projected_metadata(recordings):
    pytest.importorskip("rerun.blueprint")
    from dual_flexiv_control.dashboard import replay

    source, _ = recordings
    frames, _ = replay.read_episode(source.episode_ref(1))
    np.testing.assert_array_equal(frames[0]["real_q"]["left"], [20, 0])


def test_training_merge_keeps_stats(recordings, tmp_path, monkeypatch):
    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path / "training"))
    compiled = training_dataset.compile_training_datasets(recordings)
    _check_statistics(compiled.path, [10, 20, 30, 40])


def test_projection_keeps_order_across_shards_and_chunks(tmp_path):
    import pyarrow as pa

    from dual_flexiv_control.lerobot_local import load_projected_episodes

    for chunk, file, index in [(1, 0, 2), (0, 1, 1), (0, 0, 0)]:
        path = tmp_path / f"meta/episodes/chunk-{chunk:03d}/file-{file:03d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({
                "episode_index": [index],
                "videos/cam/file_index": [index + 7],
                "stats/action/mean": [[42.0]],
            }),
            path,
        )

    episodes = load_projected_episodes(tmp_path)
    assert episodes.to_list() == [
        {"episode_index": i, "videos/cam/file_index": i + 7} for i in range(3)
    ]


def test_overlapping_local_readers_restore_hooks_and_offline_flags(monkeypatch):
    import os
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from lerobot.datasets import dataset_metadata, dataset_tools, dataset_writer
    from dual_flexiv_control import lerobot_local

    modules = (dataset_metadata, dataset_tools, dataset_writer)

    def original(path):
        return "original"

    for module in modules:
        monkeypatch.setattr(module, "load_episodes", original)
    monkeypatch.setattr(lerobot_local, "load_projected_episodes", lambda path: "projected")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.delenv("HF_DATASETS_OFFLINE", raising=False)
    entered, finish = Event(), Event()

    def reader():
        with lerobot_local.local_dataset_tools():
            entered.set()
            assert finish.wait(timeout=10)
            assert os.environ["HF_HUB_OFFLINE"] == os.environ["HF_DATASETS_OFFLINE"] == "1"
            assert all(m.load_episodes(".") == "projected" for m in modules)

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            with pytest.raises(ValueError, match="test failure"), lerobot_local.local_lerobot():
                future = pool.submit(reader)
                assert entered.wait(timeout=10)
                with lerobot_local.local_dataset_tools():
                    assert all(m.load_episodes(".") == "projected" for m in modules)
                raise ValueError("test failure")
            # The worker still has the hooks installed. This caller has left.
            assert all(m.load_episodes(".") == "original" for m in modules)
        finally:
            finish.set()
        future.result(timeout=10)
    assert all(m.load_episodes is original for m in modules)
    assert os.environ["HF_HUB_OFFLINE"] == "0"
    assert "HF_DATASETS_OFFLINE" not in os.environ
