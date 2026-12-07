"""Format-specific dataset writers."""

from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

from dual_flexiv_control.datasets import DfcGripperPositionTransform
from dual_flexiv_control.datasets import EpisodeAsset
from dual_flexiv_control.datasets import EpisodeData
from dual_flexiv_control.datasets import EpisodeRef
from dual_flexiv_control.datasets import OopsieIdentity
from dual_flexiv_control.datasets import OopsieSink
from dual_flexiv_control.datasets import export_lerobot_subset
from dual_flexiv_control.datasets import oopsie_annotation_attrs


def _oopsie_episode(tmp_path, *, measured_gripper=True):
    from oopsie_data_tools.annotation_tool.episode_recorder import write_mp4

    video_path = tmp_path / "camera.mp4"
    if not video_path.exists():
        write_mp4(
            video_path,
            np.zeros((10, 180, 180, 3), dtype=np.uint8),
            10,
        )
    state_names = ["left.q.0"]
    if measured_gripper:
        state_names.append("left.gripper.0")
    frames = []
    for index in range(10):
        state = [0.01 * index]
        if measured_gripper:
            state.append(0.09 - 0.005 * index)
        frames.append({
            "observation.state": np.asarray(state, dtype=np.float32),
            "action": np.asarray([0.02 * index, index / 9], dtype=np.float32),
        })
    episode = EpisodeData(
        ref=EpisodeRef(tmp_path / "source", "dfc/demo", 0),
        fps=10,
        features={
            "observation.state": {
                "dtype": "float32",
                "shape": [len(state_names)],
                "names": state_names,
            },
            "action": {
                "dtype": "float32",
                "shape": [2],
                "names": ["left.q_d.0", "left.gripper"],
            },
            "observation.images.camera": {
                "dtype": "video",
                "shape": [180, 180, 3],
                "names": ["height", "width", "channels"],
            },
        },
        frames=tuple(frames),
        tasks=("Move the object.",),
        metadata={
            "recorded_at": "2026-08-31T12:00:00+00:00",
            "metrics": {"success": True},
        },
        assets={
            "observation.images.camera": EpisodeAsset(
                "observation.images.camera",
                video_path,
                "video/mp4",
            )
        },
    )
    return DfcGripperPositionTransform()(episode)


def test_oopsie_sink_writes_and_validates_physical_gripper_widths(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("oopsie_data_tools")
    output = tmp_path / "oopsie"
    sink = OopsieSink(
        output,
        identity=OopsieIdentity(lab_id="test_lab", operator_name="tester"),
    )

    sink.write_episode(_oopsie_episode(tmp_path))
    assert sink.finalize() == output

    h5_path = output / "dfc-demo-episode-0000.h5"
    with h5py.File(h5_path, "r") as handle:
        assert handle.attrs["schema"] == "oopsiedata_format_v1"
        assert handle.attrs["lab_id"] == "test_lab"
        np.testing.assert_allclose(
            handle["observations/robot_states/gripper_position"][:, 0],
            np.linspace(0.09, 0.045, 10),
            atol=1e-7,
        )
        np.testing.assert_allclose(
            handle["actions/gripper_position"][:, 0],
            np.linspace(0.1, 0.0, 10),
            atol=1e-7,
        )
        assert handle["actions/joint_position"].shape == (10, 1)
        assert handle["actions/joint_velocity"].shape is None
        assert "episode_annotations" not in handle
    manifest = json.loads((output / "conversion-manifest.json").read_text())
    assert manifest["validation"] == "passed (annotations optional)"
    assert manifest["episodes"][0]["source"]["episode_index"] == 0


def test_oopsie_sink_refuses_to_invent_missing_measured_gripper_state(tmp_path):
    pytest.importorskip("oopsie_data_tools")
    output = tmp_path / "oopsie"
    sink = OopsieSink(
        output,
        identity=OopsieIdentity(lab_id="test_lab", operator_name="tester"),
    )
    with pytest.raises(ValueError, match="command, not a measurement"):
        sink.write_episode(_oopsie_episode(tmp_path, measured_gripper=False))
    sink.abort()
    assert not output.exists()


def test_oopsie_sink_uses_valid_dfc_visualization_gripper_measurements(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("oopsie_data_tools")
    episode = _oopsie_episode(tmp_path, measured_gripper=False)
    measured = np.linspace(0.09, 0.045, len(episode.frames))
    episode = replace(
        episode,
        features={
            **episode.features,
            "viz.left.gripper": {"dtype": "float64", "shape": [3]},
            "viz_meta.left.gripper.valid": {
                "dtype": "float32",
                "shape": [1],
                "names": ["valid"],
            },
        },
        frames=tuple(
            {
                **frame,
                "viz.left.gripper": np.asarray([width, 2.0, 0.0]),
                "viz_meta.left.gripper.valid": np.asarray([1.0]),
            }
            for frame, width in zip(episode.frames, measured, strict=True)
        ),
    )
    output = tmp_path / "oopsie-viz-gripper"
    sink = OopsieSink(
        output,
        identity=OopsieIdentity(lab_id="test_lab", operator_name="tester"),
    )

    sink.write_episode(episode)
    sink.finalize()

    with h5py.File(output / "dfc-demo-episode-0000.h5", "r") as handle:
        np.testing.assert_allclose(
            handle["observations/robot_states/gripper_position"][:, 0],
            measured,
        )


def test_oopsie_sink_rejects_invalid_visualization_gripper_measurement(tmp_path):
    pytest.importorskip("oopsie_data_tools")
    episode = _oopsie_episode(tmp_path, measured_gripper=False)
    episode = replace(
        episode,
        features={
            **episode.features,
            "viz.left.gripper": {"dtype": "float64", "shape": [3]},
            "viz_meta.left.gripper.valid": {
                "dtype": "float32",
                "shape": [1],
                "names": ["valid"],
            },
        },
        frames=tuple(
            {
                **frame,
                "viz.left.gripper": np.asarray([0.08, 2.0, 0.0]),
                "viz_meta.left.gripper.valid": np.asarray(
                    [0.0 if index == 3 else 1.0]
                ),
            }
            for index, frame in enumerate(episode.frames)
        ),
    )
    output = tmp_path / "oopsie-invalid-viz-gripper"
    sink = OopsieSink(
        output,
        identity=OopsieIdentity(lab_id="test_lab", operator_name="tester"),
    )

    with pytest.raises(ValueError, match="first at frame 3"):
        sink.write_episode(episode)
    sink.abort()


def test_oopsie_sink_carries_full_human_annotations_for_each_user(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("oopsie_data_tools")
    original = _oopsie_episode(tmp_path)
    kutyash = oopsie_annotation_attrs(
        {"outcome": "success", "additional_notes": "Clean."},
        annotated_at="2026-08-31T12:00:00+00:00",
    )
    qtcc = oopsie_annotation_attrs(
        {
            "outcome": "failure",
            "episode_description": "Object slipped during placement.",
            "failure_category": ["manipulation"],
            "severity": "low",
            "additional_notes": "Retry suggested.",
        },
        annotated_at="2026-08-31T12:01:00+00:00",
    )
    episode = replace(
        original,
        metadata={
            **original.metadata,
            "episode_annotations": {"kutyash": kutyash, "qtcc": qtcc},
        },
    )
    output = tmp_path / "annotated-oopsie"
    sink = OopsieSink(
        output,
        identity=OopsieIdentity(lab_id="test_lab", operator_name="exporter"),
    )

    sink.write_episode(episode)
    sink.finalize()

    with h5py.File(output / "dfc-demo-episode-0000.h5", "r") as handle:
        annotations = handle["episode_annotations"]
        assert set(annotations) == {"kutyash", "qtcc"}
        assert annotations["kutyash"].attrs["source"] == "human"
        assert annotations["kutyash"].attrs["timestamp"] == kutyash["timestamp"]
        assert annotations["kutyash"].attrs["success"] == 1.0
        taxonomy = json.loads(annotations["qtcc"].attrs["taxonomy"])
        assert taxonomy == {
            "outcome": "failure",
            "failure_category": ["manipulation"],
            "severity": "low",
        }
        assert annotations["qtcc"].attrs["success"] == 0.0
        assert annotations["qtcc"].attrs["additional_notes"] == "Retry suggested."

    manifest = json.loads((output / "conversion-manifest.json").read_text())
    assert manifest["episodes"][0]["annotation_carried"] is True
    assert manifest["episodes"][0]["annotation_annotators"] == ["kutyash", "qtcc"]


def test_oopsie_identity_reads_lab_without_retaining_token(tmp_path, monkeypatch):
    config_dir = tmp_path / "oopsie-config"
    config_dir.mkdir()
    (config_dir / "contributor_config.yaml").write_text(
        "lab_id: registered_lab\nhuggingface_token: hf_secret\n"
    )
    monkeypatch.setenv("OOPSIE_CONFIG_DIR", str(config_dir))

    identity = OopsieIdentity.from_contributor_config("Operator")

    assert identity == OopsieIdentity("registered_lab", "Operator")
    assert not hasattr(identity, "huggingface_token")


def test_lerobot_subset_export_is_reindexed_and_records_source_mapping(tmp_path):
    pytest.importorskip("lerobot")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from test_replay import _build_dataset

    source_root = tmp_path / "datasets"
    _build_dataset(str(source_root), "dfc/source", n_episodes=3, frames_per_ep=3)
    source_path = source_root / "dfc" / "source"
    destination = tmp_path / "exported"

    export_lerobot_subset(
        [
            EpisodeRef(source_path, "dfc/source", 0),
            EpisodeRef(source_path, "dfc/source", 2),
        ],
        destination,
    )

    exported = LeRobotDataset("dfc/source", root=destination)
    assert exported.num_episodes == 2
    assert exported.num_frames == 6
    manifest = json.loads((destination / "DFC_EXPORT_MANIFEST.json").read_text())
    assert manifest["episodes"] == [
        {"source_index": 0, "export_index": 0},
        {"source_index": 2, "export_index": 1},
    ]
