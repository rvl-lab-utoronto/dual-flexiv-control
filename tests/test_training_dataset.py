"""Multi-dataset compilation for one policy-learning launch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dual_flexiv_control.collection import write_dataset_metadata
from dual_flexiv_control.dashboard import storage
from dual_flexiv_control.dashboard import training_dataset


pytest.importorskip("lerobot")


def _build_source(
    root: Path,
    repo_id: str,
    task: str,
    episodes: int,
    *,
    with_viz_telemetry: bool = False,
) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    path = root.joinpath(*repo_id.split("/"))
    features = {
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
    }
    if with_viz_telemetry:
        features["viz.left.q"] = {
            "dtype": "float64",
            "shape": (2,),
        }
        features["viz_meta.left.q.valid"] = {
            "dtype": "float32",
            "shape": (1,),
            "names": ["valid"],
        }

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=15,
        root=path,
        robot_type="test",
        use_videos=False,
        features=features,
    )
    for episode_index in range(episodes):
        for frame_index in range(2):
            frame = {
                "observation.state": np.asarray(
                    [episode_index, frame_index], dtype=np.float32
                ),
                "action": np.asarray(
                    [frame_index, episode_index], dtype=np.float32
                ),
                "task": task,
            }
            if with_viz_telemetry:
                frame["viz.left.q"] = np.asarray(
                    [episode_index, frame_index], dtype=np.float64
                )
                frame["viz_meta.left.q.valid"] = np.asarray(
                    [1], dtype=np.float32
                )
            dataset.add_frame(frame)
        dataset.save_episode()
    dataset.finalize()
    write_dataset_metadata(
        path,
        {
            "schema_version": 1,
            "kind": "collection",
            "dataset": {"task": {"instruction": task}},
            "episodes": {
                str(index): {
                    "marker": f"{repo_id}-{index}",
                    "episode_annotations": {
                        "kutyash": {"taxonomy": f"annotation-{index}"}
                    },
                }
                for index in range(episodes)
            },
        },
    )


def _make_episode_metadata_reference_stale(path: Path) -> None:
    metadata_path = next((path / "meta" / "episodes").glob("chunk-*/*.parquet"))
    table = pq.read_table(metadata_path)
    column_name = "meta/episodes/file_index"
    column_index = table.schema.get_field_index(column_name)
    field = table.schema.field(column_index)
    values = table[column_name].to_pylist()
    values[-1] = 1
    table = table.set_column(
        column_index,
        field,
        pa.array(values, type=field.type),
    )
    pq.write_table(table, metadata_path)


def test_compile_training_datasets_preserves_tasks_annotations_and_sources(
    tmp_path, monkeypatch
):
    source_root = tmp_path / "recordings"
    _build_source(
        source_root,
        "dfc/beta",
        "Place the plug.",
        2,
        with_viz_telemetry=True,
    )
    _build_source(source_root, "dfc/alpha", "Pick up the plug.", 1)
    _make_episode_metadata_reference_stale(source_root / "dfc" / "beta")
    sources = storage.discover_datasets(str(source_root))
    source_info = {
        dataset.repo_id: (Path(dataset.path) / "meta" / "info.json").read_bytes()
        for dataset in sources
    }
    source_episode_metadata = {
        dataset.repo_id: {
            path.relative_to(dataset.path): path.read_bytes()
            for path in (Path(dataset.path) / "meta" / "episodes").glob(
                "chunk-*/*.parquet"
            )
        }
        for dataset in sources
    }
    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path / "train"))

    compiled = training_dataset.compile_training_datasets(sources)

    assert compiled.repo_id.startswith("dfc/combined-")
    assert compiled.num_episodes == 3
    assert compiled.num_frames == 6
    assert not any(
        key.startswith(("viz.", "viz_meta.")) for key in compiled.features
    )
    assert Path(compiled.path).parts[-2:] == tuple(compiled.repo_id.split("/"))
    assert [episode.tasks for episode in storage.list_episodes(compiled)] == [
        ("Pick up the plug.",),
        ("Place the plug.",),
        ("Place the plug.",),
    ]
    assert compiled.metadata["episodes"]["0"]["marker"] == "dfc/alpha-0"
    assert compiled.metadata["episodes"]["1"]["episode_annotations"] == {
        "kutyash": {"taxonomy": "annotation-0"}
    }
    assert compiled.metadata["episodes"]["2"][
        "training_compilation_source"
    ] == {"repo_id": "dfc/beta", "episode_index": 1}

    manifest = json.loads(
        (Path(compiled.path) / "DFC_TRAINING_COMPILATION.json").read_text()
    )
    assert [source["repo_id"] for source in manifest["sources"]] == [
        "dfc/alpha",
        "dfc/beta",
    ]
    assert {
        dataset.repo_id: (Path(dataset.path) / "meta" / "info.json").read_bytes()
        for dataset in sources
    } == source_info
    assert {
        dataset.repo_id: {
            path.relative_to(dataset.path): path.read_bytes()
            for path in (Path(dataset.path) / "meta" / "episodes").glob(
                "chunk-*/*.parquet"
            )
        }
        for dataset in sources
    } == source_episode_metadata
    assert not any(
        path.name.startswith(".")
        for path in (tmp_path / "train" / "compiled_datasets").iterdir()
    )
