"""Canonical policy-artifact metadata schema tests."""

from __future__ import annotations

from dataclasses import replace
import json

import pytest

from dual_flexiv_control.policy_artifact import POLICY_ARTIFACT_SCHEMA
from dual_flexiv_control.policy_artifact import PolicyArtifactFile
from dual_flexiv_control.policy_artifact import PolicyArtifactMetadata
from dual_flexiv_control.policy_artifact import PolicyArtifactSource
from dual_flexiv_control.policy_artifact import PolicyDatasetSpec
from dual_flexiv_control.policy_artifact import PolicyInputSpec
from dual_flexiv_control.policy_artifact import PolicyModelSpec
from dual_flexiv_control.policy_artifact import canonical_dfc_policy_contract
from dual_flexiv_control.policy_artifact import policy_action_source
from dual_flexiv_control.policy_artifact import policy_output_space


def _metadata() -> PolicyArtifactMetadata:
    return PolicyArtifactMetadata(
        artifact_id="2026-09-01_test",
        artifact_state="available",
        registered_at="2026-09-01T12:00:00-04:00",
        source=PolicyArtifactSource(job_id="job-1", backend="cluster"),
        model=PolicyModelSpec(
            family="openpi",
            model_type="pi05",
            label="OpenPI π0.5 Base",
            base_policy="pi05_base",
            base_checkpoint="gs://openpi-assets/checkpoints/pi05_base",
            finetune_mode="lora",
            freeze_paligemma_backbone=True,
        ),
        dataset=PolicyDatasetSpec(
            repo_id="dfc/replug",
            fingerprint="abc123",
            num_episodes=20,
            num_frames=1000,
            duration_s=60.0,
        ),
        inputs=PolicyInputSpec(
            camera_keys=("static_left", "wrist_left"),
            masked_cameras=("wrist_right",),
            masked_proprio=(),
            camera_mapping={
                "base_0_rgb": "observation.images.static_left",
                "left_wrist_0_rgb": "observation.images.wrist_left",
                "right_wrist_0_rgb": None,
            },
        ),
        policy_contract=canonical_dfc_policy_contract(action_horizon=50),
        checkpoint=PolicyArtifactFile(
            path="/checkpoints/19999", format="orbax", step=19999
        ),
        normalization=PolicyArtifactFile(
            path="/assets/norm_stats.json",
            format="openpi_norm_stats",
            sha256="def456",
        ),
        training_config={"batch_size": 8, "finetune_mode": "lora"},
    )


def test_policy_artifact_metadata_round_trip_preserves_action_contract():
    metadata = _metadata()

    restored = PolicyArtifactMetadata.from_dict(metadata.to_dict())

    assert restored == metadata
    assert restored.to_dict()["schema"] == POLICY_ARTIFACT_SCHEMA
    contract = restored.policy_contract
    assert contract.control_kind == "qpos"
    assert contract.state.shape == (14,)
    assert contract.action.shape == (16,)
    assert contract.model_joint_action_representation == "delta_from_current_state"
    assert contract.wire_joint_action_representation == "absolute"
    assert contract.gripper_action_representation == "absolute"
    assert contract.action.names[7] == "left.gripper"
    assert contract.action.names[15] == "right.gripper"


def test_policy_artifact_metadata_rejects_unknown_schema_version():
    payload = _metadata().to_dict()
    payload["schema_version"] = 999

    with pytest.raises(ValueError, match="unsupported policy artifact schema version"):
        PolicyArtifactMetadata.from_dict(payload)


def test_available_cosmos_artifact_does_not_require_openpi_norm_stats():
    metadata = replace(
        _metadata(),
        model=replace(
            _metadata().model,
            family="cosmos",
            model_type="cosmos",
            label="Cosmos Policy/Predict2",
        ),
        checkpoint=PolicyArtifactFile(
            path="/checkpoints/iter_000050000",
            format="torch_distributed_checkpoint",
            step=50_000,
        ),
        normalization=PolicyArtifactFile(format="cosmos_native"),
    )

    assert PolicyArtifactMetadata.from_dict(metadata.to_dict()) == metadata


def test_available_openpi_artifact_still_requires_norm_stats():
    with pytest.raises(ValueError, match="OpenPI.*normalization"):
        replace(_metadata(), normalization=PolicyArtifactFile())


@pytest.mark.parametrize(
    ("output_space", "action_dim", "action_field", "representation"),
    [
        ("qpos", 16, "q_d", "delta_from_current_state"),
        ("delta_qpos", 16, "delta_q_d", "direct"),
        ("end_effector", 16, "pose_d", "direct"),
        ("eef_vel", 14, "twist_d", "direct"),
        ("force", 14, "wrench_d", "direct"),
    ],
)
def test_policy_contract_supports_each_runtime_output_space(
    output_space, action_dim, action_field, representation
):
    contract = canonical_dfc_policy_contract(output_space=output_space)

    assert contract.control_kind == output_space
    assert contract.action.shape == (action_dim,)
    assert contract.action.names[0] == f"left.{action_field}.0"
    last_index = policy_output_space(output_space).arm_dim - 1
    assert contract.action.names[-2] == f"right.{action_field}.{last_index}"
    assert contract.model_action_representation == representation


def test_joint_velocity_is_not_a_supported_policy_output_space():
    with pytest.raises(ValueError, match="unknown policy output space"):
        policy_output_space("qvel")


def test_recorded_commanded_qpos_dataset_is_source_for_delta_qpos():
    qpos = policy_output_space("qpos")
    features = {
        "action": {"shape": [16], "names": list(qpos.action_names)},
        # Raw measured velocity may exist but must not be selected.
        "viz.left.dq": {"shape": [7]},
        "viz.right.dq": {"shape": [7]},
    }

    assert policy_action_source(features, "qpos").direct is True
    delta = policy_action_source(features, "delta_qpos")
    assert delta.direct is True
    assert delta.primary_keys == ()


def test_delta_qpos_rejects_non_commanded_qpos_action_layout():
    delta = policy_output_space("delta_qpos")
    features = {
        "action": {"shape": [delta.action_dim], "names": list(delta.action_names)},
        "viz.left.dq": {"shape": [7]},
        "viz.right.dq": {"shape": [7]},
    }

    with pytest.raises(ValueError, match="commanded-qpos"):
        policy_action_source(features, "delta_qpos")


def test_policy_vector_names_must_match_shape():
    vector = canonical_dfc_policy_contract().state

    with pytest.raises(ValueError, match="names for shape"):
        replace(vector, names=("only-one",))


def test_policy_shelf_migrates_legacy_record_to_canonical_schema(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    output_root = tmp_path / "outputs"
    policies_root = output_root / "policies"
    policies_root.mkdir(parents=True)
    record = policies_root / "legacy.json"
    record.write_text(
        json.dumps(
            {
                "version": 1,
                "policy_id": "legacy",
                "source_job_id": "old-job",
                "repo_id": "dfc/replug",
                "policy_type": "pi05",
                "policy_label": "OpenPI π0.5 Base",
                "checkpoint": "/missing/checkpoint/29999",
                "norm_stats": "/missing/norm_stats.json",
                "config": {
                    "job_name": "legacy",
                    "masked_cameras": [],
                    "masked_proprio": [],
                },
                "pulled_at": "2026-09-01T12:00:00-04:00",
                "source_backend": "local",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(output_root))

    policies = training.pulled_policies()

    assert len(policies) == 1
    assert policies[0].metadata is not None
    migrated = json.loads(record.read_text(encoding="utf-8"))
    assert migrated["version"] == 2
    assert "config" not in migrated
    assert migrated["artifact"]["schema"] == POLICY_ARTIFACT_SCHEMA
    assert migrated["artifact"]["policy_contract"]["action"]["shape"] == [16]


def test_training_job_record_embeds_same_schema_as_planned_artifact(tmp_path):
    from dual_flexiv_control.dashboard import training

    record = tmp_path / "history" / "job-1.json"
    job = training.PolicyTrainingJob(
        job_id="job-1",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir=str(tmp_path / "job-1"),
        log_path=str(tmp_path / "job-1.log"),
        command=("train", "--steps", "20000"),
        config=training.PolicyTrainingConfig(job_name="schema-test"),
        returncode=None,
        state="queued",
        started_at="2026-09-01T12:00:00-04:00",
        record_path=str(record),
        backend="cluster",
        dataset_num_episodes=24,
        dataset_duration_s=90.0,
    )

    training._write_job(job)

    payload = json.loads(record.read_text(encoding="utf-8"))
    artifact = payload["policy_artifact"]
    assert payload["version"] == 5
    assert artifact["schema"] == POLICY_ARTIFACT_SCHEMA
    assert artifact["artifact_state"] == "planned"
    assert artifact["dataset"]["repo_id"] == "dfc/replug"
    assert artifact["dataset"]["num_episodes"] == 24
    assert artifact["checkpoint"]["path"] == ""
    assert training._job_from_payload(payload, record) == job
