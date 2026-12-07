"""OopsieData HDF5 sink built on the official conversion helpers."""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..model import EpisodeData
from ..oopsie_annotation import oopsie_annotation_attrs

_VIDEO_PREFIX = "observation.images."
_SAFE_COMPONENT = re.compile(r"[^A-Za-z0-9._-]+")


def _oopsie_imports():
    """Load the optional official toolkit only when this sink is selected."""
    try:
        import h5py
        from oopsie_data_tools.annotation_tool.annotation_schema import (
            validate_annotation_vocabulary,
        )
        from oopsie_data_tools.annotation_tool.annotation_schema import (
            read_annotation_attrs,
        )
        from oopsie_data_tools.utils.conversion_utils import write_actions
        from oopsie_data_tools.utils.conversion_utils import write_robot_states
        from oopsie_data_tools.utils.conversion_utils import write_root_attrs
        from oopsie_data_tools.utils.conversion_utils import write_video_paths
        from oopsie_data_tools.utils.robot_profile.robot_profile import RobotProfile
        from oopsie_data_tools.utils.validation.validation_utils import validate_h5_file
    except ImportError as exc:
        raise RuntimeError(
            "OopsieData export requires the dashboard's oopsie-data-tools dependency; "
            "install dual-flexiv-control[dashboard]"
        ) from exc
    return {
        "h5py": h5py,
        "RobotProfile": RobotProfile,
        "validate_annotation_vocabulary": validate_annotation_vocabulary,
        "write_actions": write_actions,
        "read_annotation_attrs": read_annotation_attrs,
        "write_robot_states": write_robot_states,
        "write_root_attrs": write_root_attrs,
        "write_video_paths": write_video_paths,
        "validate_h5_file": validate_h5_file,
    }


@dataclass(frozen=True, slots=True)
class OopsieIdentity:
    """Contributor identity required in every OopsieData episode."""

    lab_id: str
    operator_name: str

    def __post_init__(self) -> None:
        lab_id = str(self.lab_id).strip()
        operator_name = str(self.operator_name).strip()
        if not lab_id or lab_id == "your_lab_id":
            raise ValueError("a registered OopsieData lab_id is required")
        if not operator_name:
            raise ValueError("an OopsieData operator name is required")
        object.__setattr__(self, "lab_id", lab_id)
        object.__setattr__(self, "operator_name", operator_name)

    @classmethod
    def from_contributor_config(cls, operator_name: str) -> "OopsieIdentity":
        try:
            from oopsie_data_tools.utils.contributor_config import read_contributor_config
        except ImportError as exc:
            raise RuntimeError(
                "OopsieData export requires oopsie-data-tools; install "
                "dual-flexiv-control[dashboard]"
            ) from exc
        lab_id, _token = read_contributor_config()
        return cls(lab_id=lab_id, operator_name=operator_name)


def _component(value: str) -> str:
    return _SAFE_COMPONENT.sub("-", str(value)).strip(".-") or "episode"


def _human_annotations(metadata: Mapping[str, Any]) -> list[tuple[str, dict]]:
    """Return native Oopsie attrs, including first-pass DFC compatibility."""
    raw = metadata.get("episode_annotations") or {}
    if not isinstance(raw, Mapping):
        raise ValueError("episode metadata episode_annotations must be a mapping")

    legacy_root = metadata.get("annotations") or {}
    if not isinstance(legacy_root, Mapping):
        raise ValueError("episode metadata annotations must be a mapping")
    legacy = legacy_root.get("oopsie") or {}
    if not isinstance(legacy, Mapping):
        raise ValueError("episode metadata annotations.oopsie must be a mapping")
    combined = dict(legacy)
    combined.update(raw)

    result = []
    source_names: dict[str, str] = {}
    for annotator, payload in combined.items():
        source_name = str(annotator).strip()
        if not source_name:
            raise ValueError("OopsieData annotator name must not be empty")
        if not isinstance(payload, Mapping):
            raise ValueError(
                f"OopsieData annotation for {source_name!r} must be a mapping"
            )
        portable_name = _component(source_name)
        previous = source_names.get(portable_name)
        if previous is not None and previous != source_name:
            raise ValueError(
                "OopsieData annotator names collide after portable-name conversion: "
                f"{previous!r} and {source_name!r}"
            )
        source_names[portable_name] = source_name
        attrs = (
            dict(payload)
            if annotator in raw
            else oopsie_annotation_attrs(
                payload,
                annotated_at=str(
                    payload.get("annotated_at") or payload.get("timestamp") or ""
                ) or None,
            )
        )
        result.append((portable_name, attrs))
    return result


def _named_feature(episode: EpisodeData, key: str) -> tuple[str, ...]:
    try:
        names = episode.features[key].get("names")
    except KeyError as exc:
        raise ValueError(f"episode {episode.ref.label} has no {key!r} feature") from exc
    if not isinstance(names, (list, tuple)):
        raise ValueError(f"episode {episode.ref.label} feature {key!r} has no names")
    return tuple(str(name) for name in names)


def _matrix(episode: EpisodeData, key: str) -> np.ndarray:
    rows = []
    for frame_index, frame in enumerate(episode.frames):
        try:
            row = np.asarray(frame[key], dtype=np.float64).ravel()
        except KeyError as exc:
            raise ValueError(f"frame {frame_index} has no {key!r} value") from exc
        if not np.all(np.isfinite(row)):
            raise ValueError(f"frame {frame_index} {key!r} contains non-finite values")
        rows.append(row)
    if not rows:
        raise ValueError(f"episode {episode.ref.label} has no frames")
    widths = {row.size for row in rows}
    if len(widths) != 1:
        raise ValueError(f"episode {episode.ref.label} has ragged {key!r} rows")
    return np.stack(rows)


def _joint_columns(names: tuple[str, ...], *, state: bool) -> list[tuple[str, int, int]]:
    fields = {"q"} if state else {"q_d", "dq_d"}
    result = []
    for column, name in enumerate(names):
        parts = name.split(".")
        if len(parts) != 3 or parts[1] not in fields:
            continue
        try:
            joint = int(parts[2])
        except ValueError:
            continue
        result.append((parts[0], joint, column))
    return result


def _ordered_joint_columns(
    columns: list[tuple[str, int, int]], label: str
) -> list[tuple[str, int, int]]:
    if not columns:
        raise ValueError(f"{label} has no named joint columns")
    sides = []
    for side, _joint, _column in columns:
        if side not in sides:
            sides.append(side)
    ordered = []
    for side in sides:
        side_columns = sorted(item for item in columns if item[0] == side)
        joints = [joint for _side, joint, _column in side_columns]
        if joints != list(range(len(joints))):
            raise ValueError(f"{label} {side!r} joints are not contiguous from 0: {joints}")
        ordered.extend(side_columns)
    return ordered


def _measured_gripper_positions(
    episode: EpisodeData,
    sides: list[str],
) -> np.ndarray:
    direct_key = "observation.gripper_position"
    if direct_key in episode.features:
        names = _named_feature(episode, direct_key)
        values = _matrix(episode, direct_key)
        indices = {}
        for index, name in enumerate(names):
            side = name.split(".", 1)[0]
            indices[side] = index
        missing = [side for side in sides if side not in indices]
        if missing:
            raise ValueError(
                f"{direct_key!r} is missing measured side(s) {missing}"
            )
        return values[:, [indices[side] for side in sides]]

    state_names = _named_feature(episode, "observation.state")
    state = _matrix(episode, "observation.state")
    indices = {}
    for index, name in enumerate(state_names):
        parts = name.split(".")
        if len(parts) == 3 and parts[1] == "gripper" and parts[2] == "0":
            indices[parts[0]] = index
    missing = [side for side in sides if side not in indices]
    if not missing:
        return state[:, [indices[side] for side in sides]]

    # Current DFC recordings preserve the Flexiv source's measured
    # [opening_width_m, force_N, is_moving] signal in the visualization schema.
    # It deliberately stays outside observation.state so policy proprio remains
    # the configured joint-only vector. Promote only its first channel here;
    # unlike action.gripper_position this is physical feedback, not a command.
    viz_keys = {side: f"viz.{side}.gripper" for side in sides}
    if all(key in episode.features for key in viz_keys.values()):
        widths = []
        for side in sides:
            key = viz_keys[side]
            values = _matrix(episode, key)
            if values.shape[1] < 1:
                raise ValueError(f"episode {episode.ref.label} {key!r} is empty")
            valid_key = f"viz_meta.{side}.gripper.valid"
            if valid_key not in episode.features:
                raise ValueError(
                    f"episode {episode.ref.label} has measured {key!r} but no "
                    f"{valid_key!r} mask"
                )
            valid = _matrix(episode, valid_key)
            if valid.shape[1] != 1:
                raise ValueError(
                    f"episode {episode.ref.label} {valid_key!r} must be scalar"
                )
            invalid = np.flatnonzero(valid[:, 0] < 0.5)
            if invalid.size:
                raise ValueError(
                    f"episode {episode.ref.label} has invalid measured {side!r} "
                    f"gripper telemetry in {invalid.size} frame(s), first at frame "
                    f"{int(invalid[0])}"
                )
            widths.append(values[:, 0])
        return np.stack(widths, axis=1)

    raise ValueError(
        f"episode {episode.ref.label} has no measured gripper opening width for "
        f"{missing}. OopsieData requires observations/robot_states/gripper_position; "
        "the normalized action can reconstruct a command, not a measurement. "
        "Download this legacy episode as LeRobot instead."
    )


def _timestamp(metadata: dict[str, Any]) -> float | None:
    raw = metadata.get("recorded_at")
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.timestamp() if parsed.tzinfo is not None else None


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


class OopsieSink:
    """Write validated ``oopsiedata_format_v1`` episodes into one directory."""

    format_name = "oopsie"

    def __init__(
        self,
        output_path: str | os.PathLike[str],
        *,
        identity: OopsieIdentity,
    ) -> None:
        if not isinstance(identity, OopsieIdentity):
            raise TypeError("identity must be OopsieIdentity")
        output = Path(output_path).absolute()
        if output.exists():
            raise FileExistsError(f"OopsieData output already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        self.output_path = output
        self.identity = identity
        self._temporary = output.with_name(
            f".{output.name}.building-{uuid.uuid4().hex}"
        )
        self._temporary.mkdir()
        self._records: list[dict[str, Any]] = []
        self._h5_paths: list[Path] = []
        self._finalized = False

    def write_episode(self, episode: EpisodeData) -> None:
        api = _oopsie_imports()
        state_names = _named_feature(episode, "observation.state")
        action_names = _named_feature(episode, "action")
        state = _matrix(episode, "observation.state")
        action = _matrix(episode, "action")

        state_columns = _ordered_joint_columns(
            _joint_columns(state_names, state=True), "observation.state"
        )
        action_columns = _ordered_joint_columns(
            _joint_columns(action_names, state=False), "action"
        )
        action_fields = {
            action_names[column].split(".")[1]
            for _side, _joint, column in action_columns
        }
        if len(action_fields) != 1:
            raise ValueError(
                "OopsieData export currently requires one common DFC joint action "
                f"kind across arms, got {sorted(action_fields)}"
            )
        action_field = action_fields.pop()
        action_key = {"q_d": "joint_position", "dq_d": "joint_velocity"}[action_field]
        sides = []
        for side, _joint, _column in action_columns:
            if side not in sides:
                sides.append(side)
        if len(sides) not in (1, 2):
            raise ValueError(f"OopsieData supports one or two grippers, got sides {sides}")
        state_sides = {side for side, _joint, _column in state_columns}
        missing_state_sides = [side for side in sides if side not in state_sides]
        if missing_state_sides:
            raise ValueError(
                f"observation.state is missing joint positions for {missing_state_sides}"
            )
        # A one-arm policy can be recorded alongside passive observations of the
        # other arm. The Oopsie profile describes acted-on embodiment members, so
        # do not claim those passive joints belong to a single-arm action profile.
        state_columns = [
            item for item in state_columns if item[0] in set(sides)
        ]

        gripper_action = _matrix(episode, "action.gripper_position")
        gripper_names = _named_feature(episode, "action.gripper_position")
        gripper_indices = {
            name.split(".", 1)[0]: index for index, name in enumerate(gripper_names)
        }
        missing_action_grippers = [side for side in sides if side not in gripper_indices]
        if missing_action_grippers:
            raise ValueError(
                "physical gripper action is missing side(s) "
                f"{missing_action_grippers}"
            )
        gripper_action = gripper_action[
            :, [gripper_indices[side] for side in sides]
        ]
        gripper_state = _measured_gripper_positions(episode, sides)

        fps = float(episode.fps)
        if not math.isfinite(fps) or not fps.is_integer():
            raise ValueError(
                f"OopsieData robot profiles require integer control frequency, got {fps}"
            )
        instruction = next((task.strip() for task in episode.tasks if task.strip()), "")
        if not instruction:
            instruction = str(
                ((episode.metadata.get("task") or {}).get("instruction") or "")
            ).strip()
        if not instruction:
            raise ValueError(f"episode {episode.ref.label} has no language instruction")

        camera_assets = {
            _component(key.removeprefix(_VIDEO_PREFIX)): asset
            for key, asset in episode.assets.items()
            if key.startswith(_VIDEO_PREFIX)
        }
        if len(camera_assets) != sum(
            key.startswith(_VIDEO_PREFIX) for key in episode.assets
        ):
            raise ValueError("camera names collide after portable-name conversion")
        policy = episode.metadata.get("policy") or {}
        profile = api["RobotProfile"](
            policy_name=str(policy.get("name") or "teleoperation"),
            robot_name="flexiv_rizon_4s",
            gripper_name="flexiv_grav_gn01",
            is_biarm=len(sides) == 2,
            uses_mobile_base=False,
            control_freq=int(fps),
            camera_names=list(camera_assets),
            robot_state_keys=["joint_position", "gripper_position"],
            robot_state_joint_names=[
                state_names[column] for _side, _joint, column in state_columns
            ],
            action_space=[action_key, "gripper_position"],
            action_joint_names=[
                action_names[column] for _side, _joint, column in action_columns
            ],
            controller=("joint_position" if action_key == "joint_position" else "joint_velocity"),
        )

        episode_id = _component(
            f"{episode.ref.repo_id}-episode-{episode.ref.episode_index:04d}"
        )
        h5_path = self._temporary / f"{episode_id}.h5"
        if h5_path.exists():
            raise ValueError(f"duplicate OopsieData episode_id {episode_id!r}")
        video_paths = {}
        for camera, asset in camera_assets.items():
            destination = self._temporary / "videos" / f"{episode_id}-{camera}.mp4"
            _link_or_copy(asset.path, destination)
            video_paths[camera] = str(destination)

        with api["h5py"].File(h5_path, "w") as handle:
            api["write_root_attrs"](
                handle,
                episode_id=episode_id,
                language_instruction=instruction,
                lab_id=self.identity.lab_id,
                operator_name=self.identity.operator_name,
                robot_profile=profile,
                timestamp=_timestamp(dict(episode.metadata)),
            )
            api["write_video_paths"](handle, video_paths, h5_path)
            api["write_robot_states"](
                handle,
                {
                    "joint_position": state[:, [column for _s, _j, column in state_columns]],
                    "gripper_position": gripper_state,
                },
                profile.robot_state_keys,
            )
            api["write_actions"](
                handle,
                {
                    action_key: action[:, [column for _s, _j, column in action_columns]],
                    "gripper_position": gripper_action,
                },
                profile.action_space,
            )
            human_annotations = _human_annotations(episode.metadata)
            for annotator_name, annotation_attrs in human_annotations:
                annotation = api["read_annotation_attrs"](annotation_attrs)
                error = api["validate_annotation_vocabulary"](annotation)
                if error:
                    raise ValueError(
                        f"invalid OopsieData annotation for {annotator_name!r}: {error}"
                    )
                group = handle.require_group("episode_annotations").require_group(
                    annotator_name
                )
                for key, value in annotation_attrs.items():
                    group.attrs[str(key)] = value

            handle.attrs["dfc_source_ref"] = json.dumps(episode.ref.to_dict())

        used = {
            "observation.state",
            "action",
            "action.gripper_position",
            *episode.assets,
        }
        self._records.append(
            {
                "source": episode.ref.to_dict(),
                "output": h5_path.name,
                "transforms": list(episode.transform_history),
                "omitted_features": sorted(set(episode.features) - used),
                "annotation_carried": bool(human_annotations),
                "annotation_annotators": [
                    annotator for annotator, _annotation in human_annotations
                ],
            }
        )
        self._h5_paths.append(h5_path)

    def finalize(self) -> Path:
        api = _oopsie_imports()
        if not self._h5_paths:
            raise ValueError("OopsieData sink has no episodes")
        for h5_path in self._h5_paths:
            api["validate_h5_file"](
                str(h5_path),
                strict_annotation_check=False,
                allowed_root=self._temporary,
            )
        manifest = {
            "conversion_format": "dual-flexiv-control-to-oopsiedata-v1",
            "episodes": self._records,
            "validation": "passed (annotations optional)",
        }
        (self._temporary / "conversion-manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        os.replace(self._temporary, self.output_path)
        self._finalized = True
        return self.output_path

    def abort(self) -> None:
        if not self._finalized:
            shutil.rmtree(self._temporary, ignore_errors=True)
