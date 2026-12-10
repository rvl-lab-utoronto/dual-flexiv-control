"""The stream gateway's collision check: where a streamed target may put the arm.

A streaming policy proposes joint targets; it is not trusted to have checked
them. This gate belongs to the control service and is asked about every target
before the rollout may follow it. A target is refused when it would bring the
arm's links, or the gripper and wrist camera on its flange, within
``clearance_m`` of

* another of the arm's own links,
* the rig's mount: the pedestal and the static camera (``tools/rig_model``),
* the table, or
* a keep-out volume,

or when it lies outside the joint limits. Table, keep-out volumes and the
gripper's boxes come from the rig's calibration file (``table``, ``obstacles``,
``tool_boxes``, in the base frame of the arm named by ``side``): the same file
the 3D viewer draws them from. What a program was told about keep-out volumes
has no bearing here; to change what the gate enforces, a person edits that file.

Every rigid body and swept tool envelope uses the same calibrated table and clearance.

On hardware the same check covers the one move no program sends: the arm
controller's own joint-space move from where the arm is to the task home at
the start of a run (``stream._home_move_is_clear``).

The gate knows nothing about the task (a tower, a box to place into): contact
with the things being handled is the program's business.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from ..configs import StreamPolicyCfg
from ..workspace_scene import parse_boxes, revision

#: The straight joint-space line from the previous accepted target is checked
#: at steps no longer than this [rad], so sparse targets cannot hop an obstacle.
_SEGMENT_STEP_RAD = 0.01


class WorkspaceGateError(RuntimeError):
    """The gate cannot be built: the run must not command an arm without it."""


def load_scene(path: str | Path) -> dict:
    """Load a stable revision of the rig scene. Required fields cannot silently disappear."""
    path = Path(path).absolute()
    try:
        with path.open("rb") as handle:
            version = revision(os.fstat(handle.fileno()))
            raw = handle.read()
        if revision(path.stat()) != version:
            raise ValueError("calibration changed while it was being read")
        data = json.loads(raw)
        boxes = parse_boxes(data)
        for key in ("table", "obstacles", "tool_boxes", "T_base_camera"):
            if data.get(key) is None:
                raise ValueError(f"missing {key}")
        return {
            **boxes, "T_base_camera": data["T_base_camera"], "other_arms": data.get("other_arms", []),
            "path": path, "revision": version, "sha256": hashlib.sha256(raw).hexdigest(),
        }
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise WorkspaceGateError(f"workspace calibration {path} is unusable: {exc}") from exc


class WorkspaceGate:
    """Collision check of joint targets for the arms a stream run commands."""

    def __init__(self, sides, scene: dict, *, clearance_m: float = StreamPolicyCfg.workspace_clearance_m,
                 urdf=None, joint_limits=None) -> None:
        from ..tools import rig_model
        from ..tools.kinematics import DEFAULT_URDF, ArmKinematics
        from ..tools.planning import CollisionWorld

        self.clearance_m = float(clearance_m)
        self._worlds: dict = {}
        self._clear: dict = {}
        self.joint_limit_source = "controller and URDF soft bounds" if joint_limits is not None else "URDF"
        self.scene_path = scene["path"]
        self.scene_sha256 = scene["sha256"]
        try:
            self._sources = {self.scene_path: scene["revision"],
                             rig_model.MOUNT_MODEL: revision(rig_model.MOUNT_MODEL.stat())}
            model = ArmKinematics(urdf or DEFAULT_URDF)
            side = scene["side"]
            if list(sides) != [side]:
                raise WorkspaceGateError(f"workspace calibration covers only the {side} arm")
            if joint_limits is not None:
                limits = np.asarray(joint_limits[side], dtype=float)
                if (limits.shape != (2 * model.dof,) or not np.isfinite(limits).all()
                        or np.any(limits[:model.dof] >= limits[model.dof:])):
                    raise ValueError(f"invalid controller joint limits for {side}")
                lower, upper = np.split(limits, 2)
                # The follower supplies its bounds. Retain any tighter model soft stops.
                model.lower = np.maximum(model.lower, lower)
                model.upper = np.minimum(model.upper, upper)
                if np.any(model.lower >= model.upper):
                    raise ValueError(f"controller and URDF joint limits do not overlap for {side}")
            mount = rig_model.calibrated_mount_boxes((side, scene["T_base_camera"]))
            obstacles = [{"name": f"keep-out volume {i}", "pose": pose, "size": size}
                         for i, (pose, size) in enumerate(scene["obstacles"], 1)]
            obstacles.extend({"name": "table", "pose": pose, "size": size} for pose, size in scene["table"])
            tools = [{"pose": pose, "size": size} for pose, size in scene["tool_boxes"]]
            self._worlds[side] = CollisionWorld(
                model, obstacles=obstacles + rig_model.mount_obstacles(side, boxes=mount),
                tool_boxes=tools, other_arms=scene["other_arms"], clearance_m=self.clearance_m,
            )
            if reason := self.source_error():
                raise WorkspaceGateError(reason)
        except WorkspaceGateError:
            self.close()
            raise
        except Exception as exc:  # noqa: BLE001 - any failure here means no gate
            self.close()
            raise WorkspaceGateError(f"the workspace gate could not be built: {exc}") from exc
        self.coverage = {
            side: {**world.coverage, "joint_limit_source": self.joint_limit_source,
                   "lower_rad": world.model.lower.tolist(), "upper_rad": world.model.upper.tolist()}
            for side, world in self._worlds.items()
        }

    def source_error(self):
        for path, loaded in self._sources.items():
            try:
                if revision(path.stat()) == loaded:
                    continue
            except OSError:
                pass
            return f"workspace geometry changed at {path}; reload the run before streaming"
        return None

    def check(self, q: dict, previous: dict | None = None) -> str | None:
        """Why ``{side: q}`` is refused, or None. ``previous`` is the last accepted
        ``{side: q}``: the line from it to ``q`` is checked too."""
        if reason := self.source_error():
            return reason
        for side, target in q.items():
            world = self._worlds.get(side)
            if world is None:
                return f"{side}: no calibrated workspace gate"
            target = np.asarray(target, dtype=float)
            start = None if previous is None else previous.get(side)
            # Validate endpoints before computing the subdivision count, including very large inputs.
            if (target.shape != (world.model.dof,) or not np.isfinite(target).all()
                    or np.any(target < world.model.lower) or np.any(target > world.model.upper)):
                return f"{side}: outside the joint limits at the target ({self.joint_limit_source})"
            held = self._clear.get(side)
            if np.array_equal(target, held) and (start is None or np.array_equal(start, held)):
                continue
            steps = 1
            if start is not None:
                start = np.asarray(start, dtype=float)
                steps = max(1, math.ceil(float(np.max(np.abs(target - start))) / _SEGMENT_STEP_RAD))
            for i in range(1, steps + 1):
                point = target if i == steps else start + (target - start) * (i / steps)
                if not world.valid(point):
                    return self._reason(side, world, on_the_way=i < steps)
            self._clear[side] = target.copy()
        return None

    def _reason(self, side, world, *, on_the_way: bool) -> str:
        what = world.last_collision or "collision"
        where = "on the way to the target" if on_the_way else "at the target"
        if what == "joint limits":
            return f"{side}: outside the joint limits {where}"
        a, _, b = what.partition(" / ")
        names = " and ".join(_plain(name) for name in (a, b) if name)
        details = world.last_collision_details or {}
        gap = details.get("distance_m")
        how = "would touch" if gap is None or gap <= 0 else f"would come within {gap * 1e3:.0f} mm:"
        return (f"{side}: workspace gate: {names} {how} {where}"
                if how == "would touch" else
                f"{side}: workspace gate: {how} {names}, {where} "
                f"(at least {self.clearance_m * 1e3:.0f} mm is kept)")

    def close(self) -> None:
        for world in self._worlds.values():
            world.close()
        self._worlds.clear()


def _plain(name: str) -> str:
    """A collision body's name as a person would say it."""
    if name.startswith("active."):
        return "the arm's " + name[len("active."):]
    if name.startswith("tool["):
        return "the gripper or wrist camera"
    if name.startswith(("pedestal", "static_camera")):
        return "the mount (" + name.replace("_", " ") + ")"
    return "the " + name if name == "table" else name
