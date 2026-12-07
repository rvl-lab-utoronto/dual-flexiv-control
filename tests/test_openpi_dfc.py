"""Pure shape/coordinate tests for the OpenPI DFC deployment overlay."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from deploy.openpi_dfc.dfc_policy import ACTION_DIM
from deploy.openpi_dfc.dfc_policy import CAMERA_KEYS
from deploy.openpi_dfc.dfc_policy import DFCOutputSpaceActions
from deploy.openpi_dfc.dfc_policy import OpenPIActionDeltas
from deploy.openpi_dfc.dfc_policy import OpenPIDeltaQpos
from deploy.openpi_dfc.dfc_policy import OpenPIInputs
from deploy.openpi_dfc.dfc_policy import OpenPIOutputs
from deploy.openpi_dfc.dfc_policy import OpenPIProprioMask
from deploy.openpi_dfc.dfc_policy import PROPRIO_ARMS
from deploy.openpi_dfc.dfc_policy import STATE_DIM
from deploy.openpi_dfc.dfc_policy import parse_camera_keys
from deploy.openpi_dfc.dfc_policy import parse_proprio_arms
from deploy.openpi_dfc.dfc_policy import policy_warmup_observation
from deploy.openpi_dfc.dfc_policy import restore_masked_proprio_action_offsets
from deploy.openpi_dfc.dfc_policy import training_action_sequence_keys
from deploy.openpi_dfc.force_conditioning import RawForceFeatures
from deploy.openpi_dfc import train_dfc_policy
from deploy.openpi_dfc import compute_norm_stats


def test_policy_camera_keys_are_shared_validated_and_canonically_ordered():
    assert CAMERA_KEYS == ("static_left", "wrist_left", "wrist_right")
    assert train_dfc_policy.CAMERA_KEYS == CAMERA_KEYS
    assert parse_camera_keys("wrist_right, static_left") == (
        "static_left",
        "wrist_right",
    )
    with pytest.raises(ValueError, match="unknown policy camera"):
        parse_camera_keys("static_left,overhead")
    with pytest.raises(ValueError, match="at least one policy camera"):
        parse_camera_keys("")


def test_policy_warmup_observation_matches_enabled_server_contract():
    observation = policy_warmup_observation(
        ("static_left", "wrist_right"), "replug the connector"
    )

    assert observation["observation/state"].shape == (STATE_DIM,)
    assert observation["observation/state"].dtype == np.float32
    assert observation["prompt"] == "replug the connector"
    assert observation["observation/images/static_left"].shape == (224, 224, 3)
    assert observation["observation/images/static_left"].dtype == np.uint8
    assert observation["observation/images/wrist_right"].shape == (224, 224, 3)
    assert "observation/images/wrist_left" not in observation


def test_force_adaln_warmup_and_openpi_input_contract():
    observation = policy_warmup_observation(
        ("static_left",),
        force_window_frames=15,
        force_wrench_dim=6,
    )
    history = observation["observation/force_history"]
    valid = observation["observation/force_history_valid"]
    assert history.shape == (15, 6)
    assert history.dtype == np.float32
    assert valid.shape == (15,)
    assert valid.dtype == np.bool_

    transformed = OpenPIInputs()(observation)
    np.testing.assert_array_equal(transformed["force_history"], history)
    np.testing.assert_array_equal(transformed["force_history_valid"], valid)


def test_raw_force_adaln_uses_checkpoint_ema_and_quantile_scaling(tmp_path):
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "force_vae.pt"
    torch.save(
        {
            "format": "openpi-force-vae-v2",
            "model_config": {"wrench_dim": 2},
            "preprocessing": {"ema_alpha": 0.5},
            "normalization": {
                "q01": np.asarray([0.0, -2.0], dtype=np.float32),
                "q99": np.asarray([10.0, 2.0], dtype=np.float32),
            },
        },
        checkpoint,
    )
    transform = RawForceFeatures(str(checkpoint), window_frames=3)
    source = {
        "force_history": np.asarray(
            [[2.0, 0.0], [8.0, 2.0], [100.0, 100.0]], dtype=np.float32
        ),
        "force_history_valid": np.asarray([True, True, False]),
        "untouched": "value",
    }

    result = transform(source)

    # EMA values are [2, 0], [5, 1], [5, 1]; invalid frames hold the previous
    # value. Quantile scaling maps q01..q99 to -1..1 without clipping.
    expected = np.asarray(
        [[-0.6, 0.0], [0.0, 0.5], [0.0, 0.5]], dtype=np.float32
    )
    np.testing.assert_allclose(result["force_features"], expected, atol=1e-6)
    assert result["untouched"] == "value"
    assert "force_history" not in result
    assert "force_history_valid" not in result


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
    assert train_dfc_policy._parse_args().output_space == "qpos"
    assert train_dfc_policy._parse_args().masked_proprio == ""
    assert train_dfc_policy._parse_args().freeze_paligemma_backbone is False
    assert train_dfc_policy._parse_args().resume is False

    monkeypatch.setattr(
        sys,
        "argv",
        [
            *required,
            "--no-wandb",
            "--freeze-paligemma-backbone",
            "--resume",
        ],
    )
    options = train_dfc_policy._parse_args()
    assert options.wandb is False
    assert options.freeze_paligemma_backbone is True
    assert options.resume is True


def test_proprio_arm_masks_allow_either_or_both_arms():
    assert PROPRIO_ARMS == ("left", "right")
    assert parse_proprio_arms("") == ()
    assert parse_proprio_arms("right,left") == ("left", "right")
    with pytest.raises(ValueError, match="unknown proprioception arm"):
        parse_proprio_arms("torso")


def test_proprio_mask_zeros_selected_normalized_state_without_mutating_input():
    state = np.arange(STATE_DIM, dtype=np.float32) + 1
    original = {"state": state}

    left_masked = OpenPIProprioMask(("left",))(original)
    both_masked = OpenPIProprioMask(("left", "right"))(original)

    assert not np.any(left_masked["state"][:7])
    np.testing.assert_array_equal(left_masked["state"][7:], state[7:])
    assert not np.any(both_masked["state"])
    np.testing.assert_array_equal(original["state"], state)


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


def test_training_packages_force_vae_in_committed_checkpoints(tmp_path):
    source = tmp_path / "assets" / "force_vae.pt"
    source.parent.mkdir()
    source.write_bytes(b"frozen force model")
    checkpoints = tmp_path / "checkpoints"
    committed = checkpoints / "config" / "run" / "20000"
    incomplete = checkpoints / "config" / "run" / "30000"
    temporary = checkpoints / "config" / "run" / "40000.tmp"
    for checkpoint in (committed, incomplete, temporary):
        checkpoint.mkdir(parents=True)
        (checkpoint / "_CHECKPOINT_METADATA").write_text("{}")
    (committed / "params").mkdir()
    (committed / "params" / "_METADATA").write_text("{}")
    (temporary / "params").mkdir()
    (temporary / "params" / "_METADATA").write_text("{}")

    train_dfc_policy._package_force_vae_checkpoints(checkpoints, source)

    packaged = committed / "assets" / "dual_flexiv" / "force_vae.pt"
    assert packaged.read_bytes() == source.read_bytes()
    assert not (incomplete / "assets" / "dual_flexiv" / "force_vae.pt").exists()
    assert not (temporary / "assets" / "dual_flexiv" / "force_vae.pt").exists()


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


def test_norm_stats_finite_difference_commanded_q_for_delta_qpos():
    state = np.arange(2 * STATE_DIM, dtype=np.float64).reshape(2, STATE_DIM)
    actions = np.arange(2 * ACTION_DIM, dtype=np.float64).reshape(2, ACTION_DIM)
    episodes = np.zeros(2, dtype=np.int64)

    qpos = compute_norm_stats._action_chunks(
        state, actions, episodes, 1, "qpos"
    )
    delta_qpos = compute_norm_stats._action_chunks(
        state, actions, episodes, 2, "delta_qpos"
    )

    np.testing.assert_allclose(qpos[:, 0, 0:7], actions[:, 0:7] - state[:, 0:7])
    np.testing.assert_allclose(qpos[:, 0, 8:15], actions[:, 8:15] - state[:, 7:14])
    np.testing.assert_allclose(qpos[:, 0, [7, 15]], actions[:, [7, 15]])
    np.testing.assert_allclose(
        delta_qpos[:, 0, 0:7], actions[:, 0:7] - state[:, 0:7]
    )
    np.testing.assert_allclose(
        delta_qpos[:, 0, 8:15], actions[:, 8:15] - state[:, 7:14]
    )
    np.testing.assert_allclose(
        delta_qpos[0, 1, 0:7], actions[1, 0:7] - actions[0, 0:7]
    )
    np.testing.assert_allclose(
        delta_qpos[0, 1, 8:15], actions[1, 8:15] - actions[0, 8:15]
    )
    np.testing.assert_allclose(delta_qpos[1, 1, 0:7], 0.0)
    np.testing.assert_allclose(delta_qpos[1, 1, 8:15], 0.0)
    expected_grippers = np.asarray(
        [
            [actions[0, [7, 15]], actions[1, [7, 15]]],
            [actions[1, [7, 15]], actions[1, [7, 15]]],
        ]
    )
    np.testing.assert_allclose(delta_qpos[..., [7, 15]], expected_grippers)


def test_openpi_delta_qpos_finite_differences_commanded_horizon():
    state = np.arange(STATE_DIM, dtype=np.float32)
    actions = np.arange(3 * ACTION_DIM, dtype=np.float32).reshape(3, ACTION_DIM)

    transformed = OpenPIDeltaQpos()({"state": state, "actions": actions})

    np.testing.assert_allclose(
        transformed["actions"][0, 0:7], actions[0, 0:7] - state[0:7]
    )
    np.testing.assert_allclose(
        transformed["actions"][0, 8:15], actions[0, 8:15] - state[7:14]
    )
    np.testing.assert_allclose(
        transformed["actions"][1:, 0:7], np.diff(actions[:, 0:7], axis=0)
    )
    np.testing.assert_allclose(
        transformed["actions"][1:, 8:15], np.diff(actions[:, 8:15], axis=0)
    )
    np.testing.assert_array_equal(
        transformed["actions"][:, [7, 15]], actions[:, [7, 15]]
    )
    np.testing.assert_array_equal(actions, np.arange(3 * ACTION_DIM).reshape(3, ACTION_DIM))


def test_masked_proprio_actions_are_restored_with_raw_arm_state():
    state = np.arange(STATE_DIM, dtype=np.float64) + 10
    actions = np.tile(np.arange(ACTION_DIM, dtype=np.float64), (4, 1))
    delta = OpenPIActionDeltas()({"state": state, "actions": actions})
    model_output = OpenPIActionDeltas(
        inverse=True,
        masked_arms=("left", "right"),
    )(delta)

    restored = restore_masked_proprio_action_offsets(
        model_output["actions"],
        state,
        ("left", "right"),
    )

    np.testing.assert_allclose(restored, actions)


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


def test_dfc_inputs_and_outputs_accept_fourteen_value_output_spaces():
    inputs = OpenPIInputs(action_dim=14)({
        "observation/state": np.zeros(STATE_DIM),
        "observation/images/static_left": np.zeros((8, 12, 3)),
        "actions": np.zeros((50, 14)),
    })
    outputs = OpenPIOutputs(action_dim=14)({"actions": np.zeros((50, 32))})

    assert inputs["actions"].shape == (50, 14)
    assert outputs["actions"].shape == (50, 14)


def test_output_space_transform_preserves_grippers_and_uses_arm_telemetry():
    recorded = np.arange(16, dtype=np.float32)
    result = DFCOutputSpaceActions(
        output_space="end_effector",
        gripper_indices=(7, 15),
    )({
        "recorded_action": recorded,
        "output/left": np.arange(7, dtype=np.float32) + 100,
        "output/right": np.arange(7, dtype=np.float32) + 200,
    })

    np.testing.assert_array_equal(result["actions"][:7], np.arange(7) + 100)
    assert result["actions"][7] == recorded[7]
    np.testing.assert_array_equal(result["actions"][8:15], np.arange(7) + 200)
    assert result["actions"][15] == recorded[15]


def test_derived_output_space_uses_matching_action_horizons():
    horizon = 50
    recorded = np.arange(horizon * 16, dtype=np.float32).reshape(horizon, 16)
    left = np.arange(horizon * 7, dtype=np.float32).reshape(horizon, 7)
    right = left + 1000

    assert training_action_sequence_keys(action_source_direct=True) == ("action",)
    assert training_action_sequence_keys(
        action_source_direct=False,
        action_primary_keys=("viz.left.eef", "viz.right.eef"),
    ) == ("action", "viz.left.eef", "viz.right.eef")
    result = DFCOutputSpaceActions(
        output_space="end_effector",
        gripper_indices=(7, 15),
    )({
        "recorded_action": recorded,
        "output/left": left,
        "output/right": right,
    })

    assert result["actions"].shape == (horizon, ACTION_DIM)
    np.testing.assert_array_equal(result["actions"][:, :7], left)
    np.testing.assert_array_equal(result["actions"][:, 7], recorded[:, 7])
    np.testing.assert_array_equal(result["actions"][:, 8:15], right)
    np.testing.assert_array_equal(result["actions"][:, 15], recorded[:, 15])


def test_derived_output_space_rejects_mismatched_action_horizons():
    with pytest.raises(ValueError, match="share leading dimensions"):
        DFCOutputSpaceActions(
            output_space="end_effector",
            gripper_indices=(7, 15),
        )({
            "recorded_action": np.zeros((50, ACTION_DIM), dtype=np.float32),
            "output/left": np.zeros(7, dtype=np.float32),
            "output/right": np.zeros(7, dtype=np.float32),
        })


def test_checked_in_norm_stats_match_dfc_dimensions_and_provenance():
    root = Path(__file__).parents[1] / "deploy" / "openpi_dfc"
    stats = json.loads((root / "norm_stats.json").read_text())["norm_stats"]
    metadata = json.loads((root / "norm_stats.metadata.json").read_text())

    for field in ("mean", "std", "q01", "q99"):
        assert len(stats["state"][field]) == STATE_DIM
        assert len(stats["actions"][field]) == ACTION_DIM
    assert metadata["frames"] == 936
    assert metadata["action_horizon"] == 50
    assert metadata["output_space"] == "qpos"
    assert metadata["model_action_representation"] == "delta_from_current_state"
    assert metadata["wire_action_representation"] == "absolute"
