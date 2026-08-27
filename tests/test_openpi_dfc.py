"""Pure shape/coordinate tests for the OpenPI DFC deployment overlay."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from deploy.openpi_dfc.dfc_policy import ACTION_DIM
from deploy.openpi_dfc.dfc_policy import OpenPIActionDeltas
from deploy.openpi_dfc.dfc_policy import OpenPIInputs
from deploy.openpi_dfc.dfc_policy import OpenPIOutputs
from deploy.openpi_dfc.dfc_policy import STATE_DIM
from deploy.openpi_dfc import train_dfc_policy


def test_training_cli_enables_wandb_by_default_and_allows_opt_out(
    tmp_path, monkeypatch
):
    required = [
        "train_dfc_policy.py",
        "--dataset-repo-id",
        "dfc/current",
        "--dataset-root",
        str(tmp_path / "dataset"),
        "--dataset-home",
        str(tmp_path),
        "--output-dir",
        str(tmp_path / "output"),
    ]

    monkeypatch.setattr(sys, "argv", required)
    assert train_dfc_policy._parse_args().wandb is True

    monkeypatch.setattr(sys, "argv", [*required, "--no-wandb"])
    assert train_dfc_policy._parse_args().wandb is False


def test_dfc_inputs_use_base_view_and_mask_nonexistent_wrist_cameras():
    left = np.full((3, 8, 12), 0.5, dtype=np.float32)
    right = np.full((8, 12, 3), 255, dtype=np.uint8)
    result = OpenPIInputs()({
        "observation/state": np.arange(STATE_DIM),
        "observation/images/static_left": left,
        "observation/images/static_right": right,
        "prompt": "handover",
    })

    assert result["state"].shape == (STATE_DIM,)
    assert result["image"]["base_0_rgb"].shape == (8, 12, 3)
    assert np.all(result["image"]["base_0_rgb"] == 127)
    assert result["image_mask"] == {
        "base_0_rgb": np.True_,
        "left_wrist_0_rgb": np.False_,
        "right_wrist_0_rgb": np.False_,
    }
    assert not np.any(result["image"]["left_wrist_0_rgb"])
    assert result["prompt"] == "handover"


def test_dfc_inputs_use_unmasked_wrist_views_and_allow_masked_base():
    left_wrist = np.full((6, 10, 3), 21, dtype=np.uint8)
    right_wrist = np.full((3, 6, 10), 42, dtype=np.uint8)

    result = OpenPIInputs()({
        "observation/state": np.arange(STATE_DIM),
        "observation/images/wrist_left": left_wrist,
        "observation/images/wrist_right": right_wrist,
    })

    assert result["image_mask"] == {
        "base_0_rgb": np.False_,
        "left_wrist_0_rgb": np.True_,
        "right_wrist_0_rgb": np.True_,
    }
    assert not np.any(result["image"]["base_0_rgb"])
    np.testing.assert_array_equal(result["image"]["left_wrist_0_rgb"], left_wrist)
    assert result["image"]["right_wrist_0_rgb"].shape == (6, 10, 3)


def test_dfc_inputs_reject_masking_every_camera():
    with pytest.raises(ValueError, match="at least one DFC training camera"):
        OpenPIInputs()({"observation/state": np.zeros(STATE_DIM)})


def test_training_camera_selection_validates_masks_and_dataset_features(tmp_path):
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta" / "info.json").write_text(
        json.dumps(
            {
                "features": {
                    "observation.images.static_left": {"dtype": "video"},
                    "observation.images.wrist_left": {"dtype": "video"},
                }
            }
        )
    )

    assert train_dfc_policy._masked_cameras("wrist_right") == ("wrist_right",)
    assert train_dfc_policy._active_camera_keys(dataset, ("wrist_right",)) == (
        "static_left",
        "wrist_left",
    )
    with pytest.raises(ValueError, match="wrist_right"):
        train_dfc_policy._active_camera_keys(dataset, ("wrist_left",))


def test_training_gpu_request_respects_existing_visible_devices(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,7")

    train_dfc_policy._request_gpus(1)

    assert train_dfc_policy.os.environ["CUDA_VISIBLE_DEVICES"] == "4"
    with pytest.raises(ValueError, match="requested 2 GPU"):
        train_dfc_policy._request_gpus(2)


def test_dfc_joint_delta_transform_round_trips_interleaved_grippers():
    state = np.arange(STATE_DIM, dtype=np.float64)
    actions = np.tile(np.arange(ACTION_DIM, dtype=np.float64), (4, 1))
    original = {"state": state, "actions": actions}

    delta = OpenPIActionDeltas()(original)
    restored = OpenPIActionDeltas(inverse=True)(delta)

    np.testing.assert_allclose(restored["actions"], actions)
    np.testing.assert_allclose(delta["actions"][:, 0:7], actions[:, 0:7] - state[0:7])
    np.testing.assert_allclose(delta["actions"][:, 8:15], actions[:, 8:15] - state[7:14])
    np.testing.assert_allclose(delta["actions"][:, [7, 15]], actions[:, [7, 15]])
    np.testing.assert_allclose(original["actions"], actions)  # input was not mutated


def test_dfc_contract_rejects_aloha_sized_actions():
    with pytest.raises(ValueError, match="16"):
        OpenPIInputs()({
            "observation/state": np.zeros(STATE_DIM),
            "observation/images/static_left": np.zeros((8, 12, 3)),
            "actions": np.zeros((50, 14)),
        })


def test_dfc_outputs_crop_openpi_padding():
    actions = np.arange(50 * 32).reshape(50, 32)
    result = OpenPIOutputs()({"actions": actions})
    assert result["actions"].shape == (50, ACTION_DIM)
    np.testing.assert_array_equal(result["actions"], actions[:, :ACTION_DIM])


def test_checked_in_norm_stats_match_dfc_dimensions_and_provenance():
    root = Path(__file__).parents[1] / "deploy" / "openpi_dfc"
    stats = json.loads((root / "norm_stats.json").read_text())["norm_stats"]
    metadata = json.loads((root / "norm_stats.metadata.json").read_text())

    for field in ("mean", "std", "q01", "q99"):
        assert len(stats["state"][field]) == STATE_DIM
        assert len(stats["actions"][field]) == ACTION_DIM
    assert metadata["frames"] == 936
    assert metadata["action_horizon"] == 50
