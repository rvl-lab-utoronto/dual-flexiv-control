"""Canonical DFC state/action layout and OpenPI-side model transforms.

DFC owns the 14-state / 16-action format. Endpoint projection—including which
policy indices correspond to each arm—belongs to ``conf/policy/*.yaml`` in the
robot client. The transforms here begin *after* that wire layout: they adapt a
DFC-native OpenPI request to the model's internal image/action representation.

This module deliberately has no OpenPI imports. Keeping the transformation
NumPy-only makes the canonical layout independently testable.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from dual_flexiv_control.layout import DFCStateActionLayout
from dual_flexiv_control.policy_artifact import policy_output_space


DFC_STATE_ACTION_LAYOUT = DFCStateActionLayout.bimanual_qpos()
STATE_DIM = DFC_STATE_ACTION_LAYOUT.state_dim
ACTION_DIM = DFC_STATE_ACTION_LAYOUT.action_dim
CAMERA_KEYS = ("static_left", "wrist_left", "wrist_right")
PROPRIO_ARMS = ("left", "right")
WARMUP_IMAGE_SHAPE = (224, 224, 3)


def parse_camera_keys(value: str) -> tuple[str, ...]:
    """Parse a non-empty, canonically ordered set of DFC model cameras."""
    requested = {camera.strip() for camera in value.split(",") if camera.strip()}
    invalid = sorted(requested - set(CAMERA_KEYS))
    if invalid:
        raise ValueError(f"unknown policy camera(s): {', '.join(invalid)}")
    result = tuple(camera for camera in CAMERA_KEYS if camera in requested)
    if not result:
        raise ValueError("at least one policy camera must be enabled")
    return result


def parse_proprio_arms(value: str) -> tuple[str, ...]:
    """Parse a possibly empty, canonically ordered set of masked arms."""
    requested = {arm.strip() for arm in value.split(",") if arm.strip()}
    invalid = sorted(requested - set(PROPRIO_ARMS))
    if invalid:
        raise ValueError(f"unknown proprioception arm(s): {', '.join(invalid)}")
    return tuple(arm for arm in PROPRIO_ARMS if arm in requested)


def policy_warmup_observation(
    camera_keys: tuple[str, ...],
    prompt: str | None = None,
    *,
    force_window_frames: int = 0,
    force_wrench_dim: int = 6,
) -> dict[str, object]:
    """Build a shape-correct synthetic request for server-side JIT warm-up.

    OpenPI resizes every enabled view to its model input size before inference,
    so a small canonical RGB image is sufficient regardless of the live camera's
    native resolution.  Keeping this request in the NumPy-only deployment module
    makes the server readiness contract independently testable.
    """
    enabled = parse_camera_keys(",".join(camera_keys))
    observation: dict[str, object] = {
        "observation/state": np.zeros(STATE_DIM, dtype=np.float32),
        "prompt": prompt or "policy server warm-up",
    }
    for camera in enabled:
        observation[f"observation/images/{camera}"] = np.zeros(
            WARMUP_IMAGE_SHAPE, dtype=np.uint8
        )
    if force_window_frames:
        observation["observation/force_history"] = np.zeros(
            (force_window_frames, force_wrench_dim), dtype=np.float32
        )
        observation["observation/force_history_valid"] = np.ones(
            force_window_frames, dtype=np.bool_
        )
    return observation


def _canonical_proprio_arms(arms: tuple[str, ...]) -> tuple[str, ...]:
    return parse_proprio_arms(",".join(arms))


def training_action_sequence_keys(
    *,
    action_source_direct: bool,
    action_primary_keys: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Fields OpenPI must expand over the model action horizon.

    A directly recorded action needs only the canonical ``action`` sequence.
    Derived output spaces combine that sequence's gripper columns with per-arm
    telemetry, so both telemetry fields must be sampled over the same horizon.
    """
    if action_source_direct:
        return ("action",)
    if len(action_primary_keys) != 2:
        raise ValueError("derived policy actions need exactly two arm sources")
    return ("action", *action_primary_keys)


def _arm_joint_slices(
    layout: DFCStateActionLayout = DFC_STATE_ACTION_LAYOUT,
) -> dict[str, tuple[slice, slice]]:
    return dict(
        zip(PROPRIO_ARMS, layout.state_to_action_joint_slices(), strict=True)
    )


def _parse_image(value: object, key: str) -> np.ndarray:
    image = np.asarray(value)
    if image.ndim != 3:
        raise ValueError(f"{key} must be a 3-D image, got shape {image.shape}")
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = np.moveaxis(image, 0, -1)
    if image.shape[-1] != 3:
        raise ValueError(f"{key} must have 3 color channels, got shape {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        scale = 255.0 if image.size and float(np.nanmax(image)) <= 1.0 else 1.0
        image = np.clip(image * scale, 0, 255).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


@dataclasses.dataclass(frozen=True)
class DFCOutputSpaceActions:
    """Assemble a selected action space from generic recorded telemetry.

    If the dataset's action already has the selected layout, repacking writes it
    directly as ``actions`` and this transform is a no-op. Otherwise the repack
    exposes per-arm telemetry plus the original action used for grippers.
    """

    output_space: str
    gripper_indices: tuple[int, int]

    def __call__(self, data: dict) -> dict:
        if "actions" in data or "recorded_action" not in data:
            return data
        output = policy_output_space(self.output_space)
        recorded = np.asarray(data["recorded_action"], dtype=np.float32)
        left = np.asarray(data["output/left"], dtype=np.float32)
        right = np.asarray(data["output/right"], dtype=np.float32)
        if left.shape[-1:] != (output.arm_dim,) or right.shape[-1:] != (
            output.arm_dim,
        ):
            raise ValueError(
                f"{output.label} telemetry must end in {output.arm_dim} values"
            )
        if recorded.ndim < 1 or max(self.gripper_indices) >= recorded.shape[-1]:
            raise ValueError("recorded action does not contain both gripper columns")
        if (
            left.shape[:-1] != recorded.shape[:-1]
            or right.shape[:-1] != recorded.shape[:-1]
        ):
            raise ValueError(
                f"{output.label} telemetry and recorded action must share leading "
                f"dimensions, got left {left.shape}, action {recorded.shape}, and "
                f"right {right.shape}"
            )
        actions = np.concatenate(
            (
                left,
                recorded[..., self.gripper_indices[0], None],
                right,
                recorded[..., self.gripper_indices[1], None],
            ),
            axis=-1,
        )
        result = dict(data)
        result["actions"] = actions
        result.pop("recorded_action", None)
        result.pop("output/left", None)
        result.pop("output/right", None)
        return result


@dataclasses.dataclass(frozen=True)
class OpenPIInputs:
    """Map a DFC-native request into OpenPI's internal model representation.

    The current checkpoint consumes one base-camera slot and two optional wrist
    slots. ``static_left`` fills the base view. Any camera omitted by the data
    repack (because it is unavailable or explicitly masked) is replaced by a
    black image with its model mask set to false. This is checkpoint/model
    adaptation, not the DFC endpoint schema.
    """

    action_dim: int = ACTION_DIM

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape != (STATE_DIM,):
            raise ValueError(
                f"DFC state must have shape ({STATE_DIM},), got {state.shape}"
            )
        camera_mapping = {
            "base_0_rgb": "observation/images/static_left",
            "left_wrist_0_rgb": "observation/images/wrist_left",
            "right_wrist_0_rgb": "observation/images/wrist_right",
        }
        images = {
            destination: _parse_image(data[source], source)
            for destination, source in camera_mapping.items()
            if source in data
        }
        if not images:
            raise ValueError("at least one DFC training camera must be unmasked")
        padding = np.zeros_like(next(iter(images.values())))
        image_masks = {
            destination: np.bool_(destination in images)
            for destination in camera_mapping
        }
        for destination in camera_mapping:
            images.setdefault(destination, padding.copy())
        result = {
            "state": state,
            "image": images,
            "image_mask": image_masks,
        }
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.ndim < 1 or actions.shape[-1] != self.action_dim:
                raise ValueError(
                    f"DFC actions must end in {self.action_dim} values, "
                    f"got {actions.shape}"
                )
            result["actions"] = actions
        if "prompt" in data:
            prompt = data["prompt"]
            result["prompt"] = (
                prompt.decode("utf-8") if isinstance(prompt, bytes) else prompt
            )
        if "observation/force_history" in data:
            history = np.asarray(data["observation/force_history"], dtype=np.float32)
            if history.ndim != 2:
                raise ValueError(
                    "observation/force_history must have shape (time, axes), "
                    f"got {history.shape}"
                )
            valid = np.asarray(data["observation/force_history_valid"])
            if valid.size != history.shape[0]:
                raise ValueError(
                    "observation/force_history_valid must have one value per frame, "
                    f"got {valid.shape} for history {history.shape}"
                )
            result["force_history"] = history
            result["force_history_valid"] = valid.reshape(history.shape[0]).astype(np.bool_)
        return result


@dataclasses.dataclass(frozen=True)
class OpenPIProprioMask:
    """Zero selected normalized arm-state blocks before they reach the model."""

    masked_arms: tuple[str, ...] = ()
    layout: DFCStateActionLayout = DFC_STATE_ACTION_LAYOUT

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "masked_arms", _canonical_proprio_arms(self.masked_arms)
        )

    def __call__(self, data: dict) -> dict:
        if not self.masked_arms:
            return data
        state = np.asarray(data["state"])
        if state.shape[-1] < self.layout.state_dim:
            raise ValueError(
                f"DFC state must contain {self.layout.state_dim} joints, "
                f"got {state.shape}"
            )
        masked = state.copy()
        slices = _arm_joint_slices(self.layout)
        for arm in self.masked_arms:
            masked[..., slices[arm][0]] = 0
        result = dict(data)
        result["state"] = masked
        return result


@dataclasses.dataclass(frozen=True)
class OpenPIActionDeltas:
    """Convert canonical DFC joint targets between absolute and delta space.

    OpenPI's generic ``DeltaActions`` assumes state and action columns align.
    DFC's canonical action interleaves grippers, so the global layout supplies
    the state/action joint-block pairs. Grippers remain absolute.
    """

    inverse: bool = False
    masked_arms: tuple[str, ...] = ()
    layout: DFCStateActionLayout = DFC_STATE_ACTION_LAYOUT

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "masked_arms", _canonical_proprio_arms(self.masked_arms)
        )

    def __call__(self, data: dict) -> dict:
        if "actions" not in data:
            return data
        state = np.asarray(data["state"])
        actions = np.asarray(data["actions"]).copy()
        if state.shape[-1] < self.layout.state_dim:
            raise ValueError(
                f"DFC state must contain {self.layout.state_dim} joints, got {state.shape}"
            )
        if actions.shape[-1] < self.layout.action_dim:
            raise ValueError(
                f"DFC actions must contain {self.layout.action_dim} values, got {actions.shape}"
            )
        sign = 1.0 if self.inverse else -1.0
        for arm, (state_slice, action_slice) in zip(
            PROPRIO_ARMS,
            self.layout.state_to_action_joint_slices(),
            strict=True,
        ):
            if self.inverse and arm in self.masked_arms:
                continue
            actions[..., action_slice] += sign * state[..., None, state_slice]
        result = dict(data)
        result["actions"] = actions
        return result


@dataclasses.dataclass(frozen=True)
class OpenPIDeltaQpos:
    """Finite-difference commanded q_d into per-policy-step joint deltas.

    The first point in every action horizon is anchored to the observation's
    measured q. Later points are differences between consecutive commanded q_d
    rows. Cumulatively summing the result from the same measured q therefore
    reconstructs the original commanded trajectory exactly. Grippers remain
    absolute.
    """

    layout: DFCStateActionLayout = DFC_STATE_ACTION_LAYOUT

    def __call__(self, data: dict) -> dict:
        if "actions" not in data:
            return data
        state = np.asarray(data["state"])
        actions = np.asarray(data["actions"]).copy()
        if state.shape[-1] < self.layout.state_dim:
            raise ValueError(
                f"DFC state must contain {self.layout.state_dim} joints, "
                f"got {state.shape}"
            )
        if actions.ndim < 2 or actions.shape[-1] < self.layout.action_dim:
            raise ValueError(
                "DFC commanded-qpos actions must contain a horizon of "
                f"{self.layout.action_dim}-value rows, got {actions.shape}"
            )
        for state_slice, action_slice in self.layout.state_to_action_joint_slices():
            commanded_q = actions[..., action_slice].copy()
            actions[..., 0, action_slice] = (
                commanded_q[..., 0, :] - state[..., state_slice]
            )
            actions[..., 1:, action_slice] = (
                commanded_q[..., 1:, :] - commanded_q[..., :-1, :]
            )
        result = dict(data)
        result["actions"] = actions
        return result


def restore_masked_proprio_action_offsets(
    actions: np.ndarray,
    state: np.ndarray,
    masked_arms: tuple[str, ...],
    layout: DFCStateActionLayout = DFC_STATE_ACTION_LAYOUT,
) -> np.ndarray:
    """Restore absolute joint targets omitted by the masked output transform."""
    masked_arms = _canonical_proprio_arms(masked_arms)
    restored = np.asarray(actions).copy()
    state = np.asarray(state)
    if state.shape[-1] < layout.state_dim:
        raise ValueError(
            f"DFC state must contain {layout.state_dim} joints, got {state.shape}"
        )
    if restored.shape[-1] < layout.action_dim:
        raise ValueError(
            f"DFC actions must contain {layout.action_dim} values, "
            f"got {restored.shape}"
        )
    slices = _arm_joint_slices(layout)
    for arm in masked_arms:
        state_slice, action_slice = slices[arm]
        restored[..., action_slice] += state[..., state_slice]
    return restored


@dataclasses.dataclass(frozen=True)
class OpenPIOutputs:
    """Crop OpenPI's padded action head to the canonical DFC action width."""

    action_dim: int = ACTION_DIM

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"])
        if actions.ndim < 2 or actions.shape[-1] < self.action_dim:
            raise ValueError(
                f"π0.5 output must be (horizon, >={self.action_dim}), "
                f"got shape {actions.shape}"
            )
        return {"actions": actions[..., :self.action_dim]}
