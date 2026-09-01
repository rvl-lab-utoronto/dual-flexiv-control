"""LeRobot schema and metadata for recorded policy evaluations."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from pathlib import Path

import numpy as np

from ..control import setpoint_dim
from ..recording import LiveVisualizationSchema
from ..recording import LiveVisualizationSidecar as LiveVisualizationSidecar


@dataclass(frozen=True)
class DemoInitialPose:
    """One randomly selected demonstration's first measured joint pose."""

    episode_index: int
    frame_index: int
    q: dict[str, np.ndarray]


def _joint_positions_from_state(names, state) -> dict[str, np.ndarray]:
    """Extract named ``<side>.q.<joint>`` blocks from one recorded state row."""
    vector = np.asarray(state, dtype=np.float64).ravel()
    names = [str(name) for name in names]
    if len(names) != vector.size:
        raise ValueError(
            f"observation.state has {vector.size} values but {len(names)} names"
        )
    indexed: dict[str, list[tuple[int, int]]] = {}
    for column, name in enumerate(names):
        parts = name.split(".")
        if len(parts) >= 3 and parts[1] == "q":
            try:
                joint = int(parts[2])
            except ValueError:
                continue
            indexed.setdefault(parts[0], []).append((joint, column))
    result = {}
    for side, columns in indexed.items():
        ordered = sorted(columns)
        joints = [joint for joint, _column in ordered]
        if joints != list(range(len(joints))):
            raise ValueError(
                f"observation.state joint names for {side} are not contiguous "
                f"from q.0: {joints}"
            )
        result[side] = np.asarray(
            [vector[column] for _joint, column in ordered], dtype=np.float64
        )
    for side, q in result.items():
        if not np.all(np.isfinite(q)):
            raise ValueError(
                f"selected demonstration frame has non-finite {side} joints"
            )
    return result


def load_demo_initial_joint_positions(
    recording_root: str, repo_id: str, *, rng=None
) -> DemoInitialPose:
    """Measured arm joints from frame 0 of one random demonstration episode.

    Reads the v3 episode metadata and one local parquet row directly: camera
    videos are never decoded, and Hugging Face cache/network state is irrelevant.
    A missing, empty, or incompatible dataset is a startup error for a controlled
    eval.
    """
    dataset_dir = Path(recording_root).absolute().joinpath(*str(repo_id).split("/"))
    if not (dataset_dir / "meta" / "info.json").is_file():
        raise ValueError(
            f"demonstration dataset {repo_id!r} was not found at {dataset_dir}"
        )
    try:
        import pyarrow.parquet as pq

        info = json.loads((dataset_dir / "meta" / "info.json").read_text())
        state_feature = (info.get("features") or {}).get("observation.state") or {}
        names = state_feature.get("names") or []
        if not names:
            raise ValueError(
                "observation.state has no named columns; cannot identify arm joints"
            )

        episodes = []
        for path in sorted((dataset_dir / "meta" / "episodes").rglob("*.parquet")):
            episodes.extend(pq.read_table(path).to_pylist())
        if not episodes:
            raise ValueError("dataset has no committed demonstration episodes")
        episode = (rng or random.SystemRandom()).choice(episodes)
        episode_index = int(episode["episode_index"])
        template = str(info["data_path"])
        relative = template.format(
            chunk_index=int(episode["data/chunk_index"]),
            file_index=int(episode["data/file_index"]),
            episode_index=episode_index,
            episode_chunk=int(episode["data/chunk_index"]),
        )
        table = pq.read_table(
            dataset_dir / relative,
            columns=["observation.state", "episode_index", "frame_index"],
        )
        frames = [
            row for row in table.to_pylist()
            if int(row["episode_index"]) == episode_index
        ]
        if not frames:
            raise ValueError(f"episode {episode_index} has no recorded frames")
        first = min(frames, key=lambda row: int(row["frame_index"]))
        frame_index = int(first["frame_index"])
        state = first["observation.state"]
    except (KeyError, ValueError):
        raise
    except Exception as exc:  # noqa: BLE001 - present one actionable startup error
        raise ValueError(
            f"could not read a random episode's first frame from demonstration dataset "
            f"{repo_id!r} at {dataset_dir}: {type(exc).__name__}: {exc}"
        ) from exc

    joints = _joint_positions_from_state(names, state)
    if not joints:
        raise ValueError(
            f"demonstration dataset {repo_id!r} has no named per-arm q columns "
            "in observation.state"
        )
    return DemoInitialPose(
        episode_index=episode_index,
        frame_index=frame_index,
        q=joints,
    )


def eval_repo_id(task) -> str:
    """Resolve the task's evaluation dataset without sharing its demo folder."""
    configured = getattr(task.eval, "repo_id", None)
    return str(configured) if configured else f"{task.collection.repo_id}_eval"


class EvalFrameBuilder:
    """Build synchronized eval frames from canonical observations and actions.

    ``action`` is the canonical row actually executed: EMA-smoothed primary fields
    and repeat-ground-truth binary grippers. The raw full-chunk endpoint is retained
    separately for prediction inspection, while per-side controller vectors record
    exactly what was posted after semantic packing.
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
    moved_to_home: bool = False,
    gripper_closed_threshold: float = 0.65,
) -> dict:
    """One episode annotation with an explicit extension point for SR metrics."""
    server_metadata = getattr(policy, "server_metadata", {}) if policy is not None else {}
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
            "action_ema_beta": float(policy_cfg.action_ema_beta),
            "gripper_closed_threshold": float(gripper_closed_threshold),
            "server": _json_value(server_metadata),
        },
        "rollout": {
            "frequency_hz": float(task.eval.frequency_hz),
            "target_timesteps": int(task.eval.num_timesteps),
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
            "completed": bool(completed),
            "error": None if error is None else f"{type(error).__name__}: {error}",
        },
        # Future result annotations belong here (success, reward, failure mode,
        # aggregate-SR inputs) without changing the LeRobot frame schema.
        "metrics": {},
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
