"""LeRobot schema and metadata for recorded policy evaluations."""

from __future__ import annotations

import json
from datetime import datetime
from datetime import timezone

import numpy as np

from ..configs import is_continuous_skill
from ..control import setpoint_dim
from ..recording import LiveVisualizationSchema
from ..recording import LiveVisualizationSidecar as LiveVisualizationSidecar


def eval_repo_id(task) -> str:
    """Resolve the task's evaluation dataset without sharing its demo folder."""
    configured = getattr(task.eval, "repo_id", None)
    return str(configured) if configured else f"{task.collection.repo_id}_eval"


class EvalFrameBuilder:
    """Build synchronized eval frames from canonical observations and actions.

    ``action`` is the exact source policy waypoint with continuous normalized
    gripper commands. The raw full-chunk endpoint is retained separately for prediction
    inspection, while per-side controller vectors retain the packed source
    endpoint corresponding to the dataset row. Intermediate 200 Hz interpolation
    samples are live transport commands and are not additional dataset rows.
    """

    def __init__(
        self,
        observer,
        layout,
        control_arms: dict,
        *,
        live_stream_metadata: dict | None = None,
        live_stream_aliases: dict[str, str] | None = None,
        eval_stream_shapes: dict[str, tuple[int, ...]] | None = None,
    ) -> None:
        self.observer = observer
        self.layout = layout
        self.control_arms = dict(control_arms)
        self._live_schema = LiveVisualizationSchema(
            self._base_features(),
            live_stream_metadata=live_stream_metadata,
            live_stream_aliases=live_stream_aliases,
            derived_stream_shapes=eval_stream_shapes,
        )

    def _base_features(self) -> dict:
        features = self.observer.recording_features()
        features["action"] = {
            "dtype": "float32",
            "shape": (self.layout.dim,),
            "names": self.layout.action_names,
        }
        features["reward"] = {
            "dtype": "float32",
            "shape": (1,),
            "names": ["reward"],
        }
        features["eval.raw_prediction"] = {
            "dtype": "float32",
            "shape": (self.layout.dim,),
            "names": self.layout.action_names,
        }
        features["eval.inference_index"] = {
            "dtype": "float32", "shape": (1,), "names": ["inference_index"],
        }
        features["eval.chunk_step"] = {
            "dtype": "float32", "shape": (1,), "names": ["chunk_step"],
        }
        for side, arm in self.control_arms.items():
            dim = setpoint_dim(arm.control)
            features[f"eval.controller_action.{side}"] = {
                "dtype": "float32",
                "shape": (dim,),
                "names": [f"{side}.controller.{i}" for i in range(dim)],
            }
            features[f"eval.commanded.{side}"] = {
                "dtype": "float32", "shape": (1,), "names": [f"{side}.commanded"],
            }
        return features

    def features(self) -> dict:
        return self._live_schema.features()

    def live_stream_manifest(self) -> dict:
        """Dataset-level map from live stream names to recorded feature keys."""
        return self._live_schema.manifest()

    def build(
        self,
        observation: dict,
        action,
        commands: dict[str, np.ndarray],
        raw_prediction,
        inference_index: int,
        chunk_step: int,
        live_snapshot: dict | None = None,
        live_values: dict[str, tuple[np.ndarray, int]] | None = None,
        tick_timestamp_ns: int | None = None,
    ) -> dict:
        frame = dict(observation)
        frame["action"] = np.asarray(action, dtype=np.float32).ravel()
        # Reward semantics are intentionally undefined for now.  Keeping the
        # field in every eval row establishes the RL export contract without
        # inventing task-specific logic.
        frame["reward"] = np.zeros(1, dtype=np.float32)
        frame["eval.raw_prediction"] = np.asarray(
            raw_prediction, dtype=np.float32
        ).ravel()
        frame["eval.inference_index"] = np.array(
            [inference_index], dtype=np.float32
        )
        frame["eval.chunk_step"] = np.array([chunk_step], dtype=np.float32)
        for side, arm in self.control_arms.items():
            command = commands.get(side)
            commanded = command is not None
            if command is None:
                command = np.zeros(setpoint_dim(arm.control), dtype=np.float32)
            frame[f"eval.controller_action.{side}"] = np.asarray(
                command, dtype=np.float32
            ).ravel()
            frame[f"eval.commanded.{side}"] = np.array(
                [float(commanded)], dtype=np.float32
            )
        return self._live_schema.enrich(
            frame,
            live_snapshot=live_snapshot,
            live_values=live_values,
            tick_timestamp_ns=tick_timestamp_ns,
        )


def evaluation_metadata(
    *,
    task,
    policy_cfg,
    policy,
    run_id: str,
    control_sides: list[str],
    timesteps: int,
    inferences: int,
    completed: bool,
    error: BaseException | None,
    success: bool | None = None,
    success_source: str | None = None,
    moved_to_home: bool = False,
    command_frequency_hz: float = 100.0,
    stop_reason: str | None = None,
    failure: str | None = None,
) -> dict:
    """One episode annotation with an explicit extension point for SR metrics.

    ``failure`` marks the episode of a failed rollout (e.g. a skill that ended
    with an error): ``rollout.failed`` and ``rollout.failure`` say so and why.
    Such an episode is kept for the record, but is not a trial of the task, so
    nothing labels its outcome unless a person does (``success`` stays None).
    """
    server_metadata = getattr(policy, "server_metadata", {}) if policy is not None else {}
    continuous = is_continuous_skill(policy_cfg)
    rtc_cfg = getattr(policy_cfg, "rtc", None)
    metrics = {}
    if success is not None:
        metrics["success"] = bool(success)
        if success_source is not None:
            metrics["success_source"] = success_source
    return {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "task": {
            "instruction": task.language_instruction,
            "collection_repo_id": task.collection.repo_id,
        },
        "policy": {
            "name": policy_cfg.name,
            "kind": policy_cfg.kind,
            "adapter": policy_cfg.adapter,
            "transport": policy_cfg.transport,
            "endpoint": f"{policy_cfg.host}:{policy_cfg.port}",
            "control_kind": policy_cfg.control.kind,
            "replan_steps": int(policy_cfg.replan_steps),
            "rtc": {
                "enabled": bool(getattr(rtc_cfg, "enabled", False)),
                "execution_horizon": int(
                    getattr(rtc_cfg, "execution_horizon", 0)
                ),
                "max_guidance_weight": float(
                    getattr(rtc_cfg, "max_guidance_weight", 0.0)
                ),
                "prefix_attention_schedule": str(
                    getattr(rtc_cfg, "prefix_attention_schedule", "")
                ),
                "queue_threshold": int(getattr(rtc_cfg, "queue_threshold", 0)),
                "latency_margin_steps": int(
                    getattr(rtc_cfg, "latency_margin_steps", 0)
                ),
                "latency_window": int(getattr(rtc_cfg, "latency_window", 0)),
            },
            "command_frequency_hz": float(command_frequency_hz),
            "joint_interpolation": (
                # A streaming program's targets are followed as sent (latest wins).
                "linear"
                if policy_cfg.control.kind == "qpos" and policy_cfg.kind not in ("stream", "skills")
                else None
            ),
            "gripper_mode": "continuous",
            "gripper_closed_threshold": None,
            "server": _json_value(server_metadata),
        },
        "rollout": {
            "frequency_hz": float(task.eval.frequency_hz),
            "target_timesteps": None if continuous else int(task.eval.num_timesteps),
            "recorded_timesteps": int(timesteps),
            "inferences": int(inferences),
            "control_sides": list(control_sides),
            "dry_run": not bool(control_sides),
            "initial_pose": {
                "enabled": bool(moved_to_home),
                "source": "task.collection.start_qpos" if moved_to_home else None,
                "tolerance_rad": float(task.eval.home_tolerance),
                "timeout_s": float(task.eval.home_timeout_s),
                "settle_s": float(task.eval.home_settle_s),
            },
            "completed": not continuous and bool(completed),
            "stop_reason": stop_reason,
            "failed": bool(failure),
            "failure": failure or None,
            "ignore_policy_gripper": bool(
                getattr(task.eval, "ignore_policy_gripper", False)
            ),
            "error": None if error is None else f"{type(error).__name__}: {error}",
        },
        "metrics": metrics,
    }


def _json_value(value):
    """Make server-supplied metadata safe for the JSON sidecar."""
    return json.loads(json.dumps(value, default=_json_default))


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return repr(value)
