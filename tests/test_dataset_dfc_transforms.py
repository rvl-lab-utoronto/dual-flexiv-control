"""DFC episode semantic transforms."""

from __future__ import annotations

import numpy as np
import pytest

from dual_flexiv_control.datasets import DfcGripperPositionTransform
from dual_flexiv_control.datasets import EpisodeData
from dual_flexiv_control.datasets import EpisodeRef
from dual_flexiv_control.datasets import GRAV_GRIPPER_WIDTHS
from dual_flexiv_control.datasets import GripperWidthRange


def _episode(tmp_path, *, frames=None, names=None):
    names = names or [
        "left.q_d.0",
        "left.gripper",
        "right.q_d.0",
        "right.gripper",
    ]
    frames = frames or (
        {"action": np.array([0.1, 0.0, 0.2, 1.0], dtype=np.float32)},
        {"action": np.array([0.3, 0.5, 0.4, 0.25], dtype=np.float32)},
    )
    return EpisodeData(
        ref=EpisodeRef(tmp_path, "dfc/demo", 0),
        fps=20,
        features={
            "action": {
                "dtype": "float32",
                "shape": [len(names)],
                "names": names,
            }
        },
        frames=tuple(frames),
    )


def test_grav_width_range_matches_dfc_closed_fraction():
    assert GRAV_GRIPPER_WIDTHS.physical_width(0.0) == pytest.approx(0.100)
    assert GRAV_GRIPPER_WIDTHS.physical_width(0.5) == pytest.approx(0.050)
    assert GRAV_GRIPPER_WIDTHS.physical_width(1.0) == pytest.approx(0.0)


def test_dfc_gripper_transform_adds_physical_widths_and_preserves_source(tmp_path):
    episode = _episode(tmp_path)
    original = [np.array(frame["action"], copy=True) for frame in episode.frames]

    converted = DfcGripperPositionTransform()(episode)

    np.testing.assert_allclose(
        converted.frames[0]["action.gripper_position"], [0.100, 0.0]
    )
    np.testing.assert_allclose(
        converted.frames[1]["action.gripper_position"], [0.050, 0.075]
    )
    assert converted.features["action.gripper_position"] == {
        "dtype": "float64",
        "shape": [2],
        "names": ["left.gripper_position", "right.gripper_position"],
        "unit": "m",
        "semantics": "absolute opening width command",
    }
    for frame, expected in zip(converted.frames, original):
        np.testing.assert_array_equal(frame["action"], expected)
    assert "action.gripper_position" not in episode.features
    assert converted.transform_history == ({
        "name": "dfc_gripper_position",
        "version": 1,
        "source_key": "action",
        "source_names": ["left.gripper", "right.gripper"],
        "output_key": "action.gripper_position",
        "device": "Flexiv GRAV/GN01",
        "widths_by_side": {
            "left": {"open_width_m": 0.1, "closed_width_m": 0.0},
            "right": {"open_width_m": 0.1, "closed_width_m": 0.0},
        },
    },)


def test_dfc_gripper_transform_supports_live_per_side_endpoints(tmp_path):
    converted = DfcGripperPositionTransform(
        widths_by_side={
            "left": GripperWidthRange(0.090, 0.010),
            "right": GripperWidthRange(0.080, 0.020),
        }
    )(_episode(tmp_path))

    np.testing.assert_allclose(
        converted.frames[1]["action.gripper_position"], [0.050, 0.065]
    )
    assert converted.transform_history[0]["widths_by_side"]["left"] == {
        "open_width_m": 0.09,
        "closed_width_m": 0.01,
    }


@pytest.mark.parametrize(
    ("open_width_m", "closed_width_m"),
    [(0.0, 0.0), (0.01, 0.02), (0.1, -0.01), (float("nan"), 0.0)],
)
def test_gripper_width_range_rejects_invalid_physical_endpoints(
    open_width_m, closed_width_m
):
    with pytest.raises(ValueError, match="gripper widths"):
        GripperWidthRange(open_width_m, closed_width_m)


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan")])
def test_grav_width_range_rejects_invalid_normalized_values(value):
    with pytest.raises(ValueError, match="normalized gripper"):
        GRAV_GRIPPER_WIDTHS.physical_width(value)


def test_dfc_gripper_transform_rejects_unnamed_or_missing_gripper_columns(tmp_path):
    transform = DfcGripperPositionTransform()
    unnamed = _episode(tmp_path)
    unnamed = EpisodeData(
        ref=unnamed.ref,
        fps=unnamed.fps,
        features={"action": {"dtype": "float32", "shape": [4]}},
        frames=unnamed.frames,
    )
    with pytest.raises(ValueError, match="named DFC action"):
        transform(unnamed)

    without_gripper = _episode(
        tmp_path,
        names=["left.q_d.0"],
        frames=({"action": np.array([0.1])},),
    )
    with pytest.raises(ValueError, match="no '<side>.gripper'"):
        transform(without_gripper)


def test_dfc_gripper_transform_rejects_bad_frame_or_existing_output(tmp_path):
    transform = DfcGripperPositionTransform()
    out_of_range = _episode(
        tmp_path,
        names=["left.gripper"],
        frames=({"action": np.array([1.2])},),
    )
    with pytest.raises(ValueError, match="frame 0 'left'.*within"):
        transform(out_of_range)

    missing_value = _episode(
        tmp_path,
        names=["left.q_d.0", "left.gripper"],
        frames=({"action": np.array([0.1])},),
    )
    with pytest.raises(ValueError, match="column 1"):
        transform(missing_value)

    converted = transform(_episode(tmp_path))
    with pytest.raises(ValueError, match="already contains"):
        transform(converted)
