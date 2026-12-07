"""Versioned metadata contract for trained policy artifacts.

OpenPI owns checkpoint serialization.  DFC owns the information needed to use
that checkpoint safely: its model/data provenance, observation and action
semantics, input mapping, and the exact normalization artifact.  This module is
deliberately independent of the dashboard and OpenPI so training, serving, and
future external-policy importers can share one schema.
"""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from typing import ClassVar

from .layout import DFCStateActionLayout


POLICY_ARTIFACT_SCHEMA = "dual-flexiv-control.policy-artifact"
POLICY_ARTIFACT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class PolicyOutputSpaceSpec:
    """Static bimanual action layout for one supported DFC control kind."""

    key: str
    label: str
    action_field: str
    telemetry_signal: str
    arm_dim: int
    space: str
    model_representation: str
    wire_representation: str

    @property
    def action_dim(self) -> int:
        return 2 * (self.arm_dim + 1)

    @property
    def action_names(self) -> tuple[str, ...]:
        names: list[str] = []
        for side in ("left", "right"):
            names.extend(
                f"{side}.{self.action_field}.{index}"
                for index in range(self.arm_dim)
            )
            names.append(f"{side}.gripper")
        return tuple(names)


POLICY_OUTPUT_SPACES = {
    "qpos": PolicyOutputSpaceSpec(
        key="qpos",
        label="Joint position",
        action_field="q_d",
        telemetry_signal="q",
        arm_dim=7,
        space="joint_position_target",
        model_representation="delta_from_current_state",
        wire_representation="absolute",
    ),
    "delta_qpos": PolicyOutputSpaceSpec(
        key="delta_qpos",
        label="Delta joint position",
        action_field="delta_q_d",
        telemetry_signal="q",
        arm_dim=7,
        space="delta_joint_position_target",
        model_representation="direct",
        wire_representation="delta",
    ),
    "end_effector": PolicyOutputSpaceSpec(
        key="end_effector",
        label="End-effector pose",
        action_field="pose_d",
        telemetry_signal="eef",
        arm_dim=7,
        space="end_effector_pose",
        model_representation="direct",
        wire_representation="absolute",
    ),
    "eef_vel": PolicyOutputSpaceSpec(
        key="eef_vel",
        label="End-effector velocity",
        action_field="twist_d",
        telemetry_signal="eef_vel",
        arm_dim=6,
        space="end_effector_twist",
        model_representation="direct",
        wire_representation="velocity",
    ),
    "force": PolicyOutputSpaceSpec(
        key="force",
        label="End-effector wrench",
        action_field="wrench_d",
        telemetry_signal="wrench",
        arm_dim=6,
        space="end_effector_wrench",
        model_representation="direct",
        wire_representation="wrench",
    ),
}


def policy_output_space(value: object) -> PolicyOutputSpaceSpec:
    key = str(value).strip().lower()
    try:
        return POLICY_OUTPUT_SPACES[key]
    except KeyError:
        raise ValueError(
            f"unknown policy output space {value!r}; choose one of: "
            f"{', '.join(POLICY_OUTPUT_SPACES)}"
        ) from None


@dataclass(frozen=True)
class PolicyActionSource:
    """How to derive one selected output space from a recorded dataset row."""

    direct: bool
    gripper_indices: tuple[int, int] = ()
    primary_keys: tuple[str, str] = ()
    validity_keys: tuple[str, str] = ()


def policy_action_source(
    features: object, output_space: object
) -> PolicyActionSource:
    """Resolve a dataset action adapter without changing the source dataset."""
    if not isinstance(features, dict):
        raise ValueError("dataset has no feature metadata")
    output = policy_output_space(output_space)
    action = features.get("action")
    if not isinstance(action, dict):
        raise ValueError("dataset has no action feature")
    shape = tuple(int(size) for size in (action.get("shape") or ()))
    names = tuple(str(name) for name in (action.get("names") or ()))
    if output.key == "delta_qpos":
        qpos = policy_output_space("qpos")
        if names == qpos.action_names and shape == (qpos.action_dim,):
            # The OpenPI data transform finite-differences this commanded q_d
            # horizon. Never substitute measured robot velocity telemetry.
            return PolicyActionSource(direct=True)
        raise ValueError(
            "Delta joint position training requires a canonical commanded-qpos "
            "action with named q_d and gripper columns"
        )
    if (names == output.action_names and shape == (output.action_dim,)) or (
        not names and shape == (output.action_dim,)
    ):
        return PolicyActionSource(direct=True)

    try:
        gripper_indices = (
            names.index("left.gripper"),
            names.index("right.gripper"),
        )
    except ValueError:
        raise ValueError(
            "recorded action needs named left.gripper and right.gripper columns"
        ) from None

    primary_keys = tuple(
        f"viz.{side}.{output.telemetry_signal}" for side in ("left", "right")
    )
    for key in primary_keys:
        feature = features.get(key)
        feature_shape = (
            tuple(int(size) for size in (feature.get("shape") or ()))
            if isinstance(feature, dict) else ()
        )
        if feature_shape != (output.arm_dim,):
            raise ValueError(
                f"dataset cannot derive {output.label}: {key} has shape "
                f"{feature_shape or None}, expected ({output.arm_dim},)"
            )
    validity_keys = tuple(
        key.replace("viz.", "viz_meta.", 1) + ".valid"
        for key in primary_keys
    )
    for key in validity_keys:
        feature = features.get(key)
        feature_shape = (
            tuple(int(size) for size in (feature.get("shape") or ()))
            if isinstance(feature, dict) else ()
        )
        if feature_shape != (1,):
            raise ValueError(
                f"dataset cannot verify derived {output.label}: {key} has "
                f"shape {feature_shape or None}, expected (1,)"
            )
    return PolicyActionSource(
        direct=False,
        gripper_indices=gripper_indices,
        primary_keys=primary_keys,
        validity_keys=validity_keys,
    )


def _mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("policy artifact metadata entries must be objects")
    return value


def _strings(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise ValueError("policy artifact metadata string lists must be arrays")
    return tuple(str(item) for item in value)


@dataclass(frozen=True)
class PolicyVectorSpec:
    """One named numeric vector on the DFC policy boundary."""

    key: str
    dtype: str
    shape: tuple[int, ...]
    names: tuple[str, ...]
    space: str

    def __post_init__(self) -> None:
        if not self.key or not self.dtype or not self.space:
            raise ValueError("policy vector key, dtype, and space are required")
        if not self.shape or any(int(size) < 1 for size in self.shape):
            raise ValueError("policy vector shape must contain positive dimensions")
        size = 1
        for dimension in self.shape:
            size *= int(dimension)
        if self.names and len(self.names) != size:
            raise ValueError(
                f"policy vector {self.key!r} has {len(self.names)} names for "
                f"shape {self.shape}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "names": list(self.names),
            "space": self.space,
        }

    @classmethod
    def from_dict(cls, payload: object) -> "PolicyVectorSpec":
        value = _mapping(payload)
        shape = value.get("shape")
        if not isinstance(shape, (list, tuple)):
            raise ValueError("policy vector shape must be an array")
        return cls(
            key=str(value.get("key") or ""),
            dtype=str(value.get("dtype") or ""),
            shape=tuple(int(size) for size in shape),
            names=_strings(value.get("names")),
            space=str(value.get("space") or ""),
        )


@dataclass(frozen=True)
class PolicyIOContract:
    """Semantic contract at the robot/model boundary.

    The selected control kind determines the action names, width, and physical
    meaning. Qpos is normalized as model-space offsets and converted back to
    absolute targets for serving. Delta qpos is finite-differenced from recorded
    commanded q_d and remains relative on the wire. Grippers remain absolute.
    """

    contract_id: str
    control_kind: str
    state: PolicyVectorSpec
    action: PolicyVectorSpec
    model_action_representation: str
    wire_action_representation: str
    gripper_action_representation: str
    action_horizon: int

    def __post_init__(self) -> None:
        if not self.contract_id or not self.control_kind:
            raise ValueError("policy contract id and control kind are required")
        if int(self.action_horizon) < 1:
            raise ValueError("policy action horizon must be positive")

    def to_dict(self) -> dict[str, object]:
        return {
            "contract_id": self.contract_id,
            "control_kind": self.control_kind,
            "state": self.state.to_dict(),
            "action": self.action.to_dict(),
            "model_action_representation": self.model_action_representation,
            "wire_action_representation": self.wire_action_representation,
            # Compatibility aliases for schema-v1 qpos consumers.
            "model_joint_action_representation": self.model_action_representation,
            "wire_joint_action_representation": self.wire_action_representation,
            "gripper_action_representation": self.gripper_action_representation,
            "action_horizon": int(self.action_horizon),
        }

    @classmethod
    def from_dict(cls, payload: object) -> "PolicyIOContract":
        value = _mapping(payload)
        return cls(
            contract_id=str(value.get("contract_id") or ""),
            control_kind=str(value.get("control_kind") or ""),
            state=PolicyVectorSpec.from_dict(value.get("state")),
            action=PolicyVectorSpec.from_dict(value.get("action")),
            model_action_representation=str(
                value.get("model_action_representation")
                or value.get("model_joint_action_representation")
                or ""
            ),
            wire_action_representation=str(
                value.get("wire_action_representation")
                or value.get("wire_joint_action_representation")
                or ""
            ),
            gripper_action_representation=str(
                value.get("gripper_action_representation") or ""
            ),
            action_horizon=int(value.get("action_horizon") or 0),
        )

    @property
    def model_joint_action_representation(self) -> str:
        """Compatibility name retained for existing qpos metadata readers."""
        return self.model_action_representation

    @property
    def wire_joint_action_representation(self) -> str:
        """Compatibility name retained for existing qpos metadata readers."""
        return self.wire_action_representation


def canonical_dfc_policy_contract(
    *, output_space: str = "qpos", action_horizon: int = 50
) -> PolicyIOContract:
    """Return the deployed bimanual DFC/OpenPI contract for ``output_space``."""
    layout = DFCStateActionLayout.bimanual_qpos()
    output = policy_output_space(output_space)
    return PolicyIOContract(
        contract_id=f"dfc.bimanual_{output.key}.v1",
        control_kind=output.key,
        state=PolicyVectorSpec(
            key="observation.state",
            dtype="float32",
            shape=(layout.state_dim,),
            names=tuple(layout.state_names),
            space="joint_position",
        ),
        action=PolicyVectorSpec(
            key="action",
            dtype="float32",
            shape=(output.action_dim,),
            names=output.action_names,
            space=output.space,
        ),
        model_action_representation=output.model_representation,
        wire_action_representation=output.wire_representation,
        gripper_action_representation="absolute",
        action_horizon=int(action_horizon),
    )


@dataclass(frozen=True)
class PolicyModelSpec:
    family: str
    model_type: str
    label: str
    base_policy: str
    base_checkpoint: str
    finetune_mode: str
    freeze_paligemma_backbone: bool

    @classmethod
    def from_dict(cls, payload: object) -> "PolicyModelSpec":
        value = _mapping(payload)
        return cls(
            family=str(value.get("family") or "openpi"),
            model_type=str(value.get("model_type") or ""),
            label=str(value.get("label") or ""),
            base_policy=str(value.get("base_policy") or ""),
            base_checkpoint=str(value.get("base_checkpoint") or ""),
            finetune_mode=str(value.get("finetune_mode") or ""),
            freeze_paligemma_backbone=bool(
                value.get("freeze_paligemma_backbone", False)
            ),
        )


@dataclass(frozen=True)
class PolicyDatasetSpec:
    repo_id: str
    fingerprint: str = ""
    num_episodes: int = 0
    num_frames: int = 0
    duration_s: float = 0.0
    action_source: dict[str, object] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: object) -> "PolicyDatasetSpec":
        value = _mapping(payload)
        return cls(
            repo_id=str(value.get("repo_id") or "unknown"),
            fingerprint=str(value.get("fingerprint") or ""),
            num_episodes=int(value.get("num_episodes") or 0),
            num_frames=int(value.get("num_frames") or 0),
            duration_s=float(value.get("duration_s") or 0.0),
            action_source=dict(
                value.get("action_source")
                if isinstance(value.get("action_source"), dict) else {}
            ),
        )


@dataclass(frozen=True)
class PolicyInputSpec:
    camera_keys: tuple[str, ...]
    masked_cameras: tuple[str, ...]
    masked_proprio: tuple[str, ...]
    camera_mapping: dict[str, str | None]

    def to_dict(self) -> dict[str, object]:
        return {
            "camera_keys": list(self.camera_keys),
            "masked_cameras": list(self.masked_cameras),
            "masked_proprio": list(self.masked_proprio),
            "camera_mapping": dict(self.camera_mapping),
        }

    @classmethod
    def from_dict(cls, payload: object) -> "PolicyInputSpec":
        value = _mapping(payload)
        mapping = _mapping(value.get("camera_mapping") or {})
        return cls(
            camera_keys=_strings(value.get("camera_keys")),
            masked_cameras=_strings(value.get("masked_cameras")),
            masked_proprio=_strings(value.get("masked_proprio")),
            camera_mapping={
                str(key): None if item is None else str(item)
                for key, item in mapping.items()
            },
        )


@dataclass(frozen=True)
class PolicyArtifactFile:
    path: str = ""
    format: str = ""
    step: int | None = None
    metadata_path: str = ""
    sha256: str = ""

    @classmethod
    def from_dict(cls, payload: object) -> "PolicyArtifactFile":
        value = _mapping(payload)
        step = value.get("step")
        return cls(
            path=str(value.get("path") or ""),
            format=str(value.get("format") or ""),
            step=None if step is None else int(step),
            metadata_path=str(value.get("metadata_path") or ""),
            sha256=str(value.get("sha256") or ""),
        )


@dataclass(frozen=True)
class PolicyArtifactSource:
    job_id: str
    backend: str

    @classmethod
    def from_dict(cls, payload: object) -> "PolicyArtifactSource":
        value = _mapping(payload)
        return cls(
            job_id=str(value.get("job_id") or ""),
            backend=str(value.get("backend") or "unknown"),
        )


@dataclass(frozen=True)
class PolicyArtifactMetadata:
    """Canonical policy plan/artifact shared by training, storage, and serving."""

    schema: ClassVar[str] = POLICY_ARTIFACT_SCHEMA
    schema_version: ClassVar[int] = POLICY_ARTIFACT_SCHEMA_VERSION

    artifact_id: str
    artifact_state: str
    registered_at: str
    source: PolicyArtifactSource
    model: PolicyModelSpec
    dataset: PolicyDatasetSpec
    inputs: PolicyInputSpec
    policy_contract: PolicyIOContract
    checkpoint: PolicyArtifactFile
    normalization: PolicyArtifactFile
    training_config: dict[str, object]

    def __post_init__(self) -> None:
        if self.artifact_state not in {"planned", "available"}:
            raise ValueError(
                "policy artifact state must be 'planned' or 'available'"
            )
        if self.artifact_state == "available" and not self.checkpoint.path:
            raise ValueError(
                "available policy artifacts require a checkpoint path"
            )
        if (
            self.artifact_state == "available"
            and self.model.family == "openpi"
            and not self.normalization.path
        ):
            raise ValueError(
                "available OpenPI artifacts require a normalization path"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "artifact_id": self.artifact_id,
            "artifact_state": self.artifact_state,
            "registered_at": self.registered_at,
            "source": asdict(self.source),
            "model": asdict(self.model),
            "dataset": asdict(self.dataset),
            "inputs": self.inputs.to_dict(),
            "policy_contract": self.policy_contract.to_dict(),
            "checkpoint": asdict(self.checkpoint),
            "normalization": asdict(self.normalization),
            "training_config": dict(self.training_config),
        }

    @classmethod
    def from_dict(cls, payload: object) -> "PolicyArtifactMetadata":
        value = _mapping(payload)
        schema = str(value.get("schema") or "")
        version = int(value.get("schema_version") or 0)
        if schema != POLICY_ARTIFACT_SCHEMA:
            raise ValueError(f"unsupported policy artifact schema {schema!r}")
        if version != POLICY_ARTIFACT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported policy artifact schema version {version}; "
                f"expected {POLICY_ARTIFACT_SCHEMA_VERSION}"
            )
        training_config = _mapping(value.get("training_config") or {})
        return cls(
            artifact_id=str(value.get("artifact_id") or ""),
            artifact_state=str(value.get("artifact_state") or "planned"),
            registered_at=str(value.get("registered_at") or ""),
            source=PolicyArtifactSource.from_dict(value.get("source")),
            model=PolicyModelSpec.from_dict(value.get("model")),
            dataset=PolicyDatasetSpec.from_dict(value.get("dataset")),
            inputs=PolicyInputSpec.from_dict(value.get("inputs")),
            policy_contract=PolicyIOContract.from_dict(
                value.get("policy_contract")
            ),
            checkpoint=PolicyArtifactFile.from_dict(value.get("checkpoint")),
            normalization=PolicyArtifactFile.from_dict(
                value.get("normalization")
            ),
            training_config=dict(training_config),
        )
