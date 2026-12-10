"""The stream gateway's collision check: where a streamed target may put the arm.

A streaming policy proposes joint targets; it is not trusted to have checked
them. This gate belongs to the control service and is asked about every target
before the rollout may follow it. A target is refused when it would bring the
commanded arm's links, or the gripper and wrist camera on its flange, within
``clearance_m`` of

* another of its own links,
* the other arm, where that arm was last measured (its live joint positions),
* the rig's mount: the pedestal and the static camera, or
* the table,

or when it lies outside the joint limits. The straight joint-space motion
from the previous accepted target is certified clear too, not sampled.

Everything is the real geometry: convex hulls of the meshes of the arms, the
GN01 gripper, the wrist camera and its bracket, the pedestal CAD and the ZED
(``tools/mesh_collision``, hulls from ``scripts/build_collision_hulls.py``).
Boxes only for the table and the static camera's bracket, which have no mesh.
There are no keep-out volumes: the calibration file's ``obstacles`` and
``tool_boxes`` are not used here. Where the static camera and the table are
comes from the rig's calibration file (``T_base_camera``, ``table``), the same
file the 3D viewer draws them from.

On hardware the same check covers the one move no program sends: the arm
controller's own joint-space move from where the arm is to the task home at
the start of a run (``stream._home_move_is_clear``).

The gate knows nothing about the task (a tower, a box to place into): contact
with the things being handled is the program's business.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ..configs import StreamPolicyCfg
from ..workspace_scene import parse_boxes, revision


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
        for key in ("table", "T_base_camera"):
            if data.get(key) is None:
                raise ValueError(f"missing {key}")
        wrist = [str(name)[len("wrist_"):] for name in (data.get("wrist_cameras") or {})
                 if str(name).startswith("wrist_")]
        return {
            **boxes, "T_base_camera": data["T_base_camera"], "wrist_camera_sides": wrist,
            "path": path, "revision": version, "sha256": hashlib.sha256(raw).hexdigest(),
        }
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise WorkspaceGateError(f"workspace calibration {path} is unusable: {exc}") from exc


class WorkspaceGate:
    """Collision check of joint targets for the arms a stream run commands.

    ``sides``: the arms the run commands. ``rig_sides``: every arm on the rig
    (default: ``sides``); the ones not commanded are placed where they are
    measured, through ``observe(side) -> q | None``, which the rollout sets.
    ``gripper_sides``: arms carrying the GN01 (default: all).
    """

    def __init__(self, sides, scene: dict, *, clearance_m: float = StreamPolicyCfg.workspace_clearance_m,
                 urdf=None, joint_limits=None, rig_sides=None, gripper_sides=None) -> None:
        from ..tools import mesh_collision, rig_model
        from ..tools.kinematics import DEFAULT_URDF, ArmKinematics

        self.clearance_m = float(clearance_m)
        self.sides = [str(s) for s in sides]
        self.rig_sides = list(dict.fromkeys([*(rig_sides or []), *self.sides]))
        self.observe = None
        self.rig = None
        self.joint_limit_source = "controller and URDF soft bounds" if joint_limits is not None else "URDF"
        self.scene_path = scene["path"]
        self.scene_sha256 = scene["sha256"]
        try:
            self._sources = {self.scene_path: scene["revision"],
                             mesh_collision.HULLS: revision(mesh_collision.HULLS.stat()),
                             rig_model.MOUNT_MODEL: revision(rig_model.MOUNT_MODEL.stat())}
            model = ArmKinematics(urdf or DEFAULT_URDF)
            unknown = set(self.rig_sides) - set(rig_model.geometry.MOUNTS)
            if unknown:
                raise WorkspaceGateError(f"no mount for arm(s) {sorted(unknown)}")
            self._limits = {}
            for side in self.sides:
                lower, upper = model.lower.copy(), model.upper.copy()
                if joint_limits is not None:
                    limits = np.asarray(joint_limits[side], dtype=float)
                    if (limits.shape != (2 * model.dof,) or not np.isfinite(limits).all()
                            or np.any(limits[:model.dof] >= limits[model.dof:])):
                        raise ValueError(f"invalid controller joint limits for {side}")
                    # The follower supplies its bounds. Retain any tighter model soft stops.
                    lower = np.maximum(lower, limits[:model.dof])
                    upper = np.minimum(upper, limits[model.dof:])
                    if np.any(lower >= upper):
                        raise ValueError(f"controller and URDF joint limits do not overlap for {side}")
                self._limits[side] = (lower, upper)
            side = scene["side"]                       # the frame the calibration is written in
            to_mount = rig_model.base_in_mount(side)
            boxes = [("table", to_mount @ np.asarray(pose), size) for pose, size in scene["table"]]
            pedestal = [b for b in rig_model.mount_boxes() if b[1] == "pedestal"]
            top = max(p[2, 3] + np.abs(p[2, :3]) @ s / 2 for _, _, p, s in pedestal)
            boxes += [(name, pose, size) for name, _part, pose, size
                      in rig_model.camera_boxes(side, scene["T_base_camera"], top)
                      if name == "static_camera_stand"]           # its bracket: in no CAD
            grippers = set(self.rig_sides if gripper_sides is None else gripper_sides)
            tools = {s: mesh_collision.Tool(gripper=s in grippers,
                                            wrist_camera=s in scene["wrist_camera_sides"])
                     for s in self.rig_sides}
            self.rig = mesh_collision.RigCollision(
                model, tools=tools, static_camera=(side, scene["T_base_camera"]), boxes=boxes,
                clearance_m=self.clearance_m, sides=self.rig_sides,
                # The static camera's calibrated pose is known to a few centimetres.
                static_margins={"static camera": rig_model.CAMERA_PAD_M})
            self.model = model
            if reason := self.source_error():
                raise WorkspaceGateError(reason)
        except WorkspaceGateError:
            self.close()
            raise
        except Exception as exc:  # noqa: BLE001 - any failure here means no gate
            self.close()
            raise WorkspaceGateError(f"the workspace gate could not be built: {exc}") from exc
        self.coverage = {
            side: {**self.rig.coverage, "self_collision": True, "side": side,
                   "other_arms": [s for s in self.rig_sides if s != side],
                   "joint_limit_source": self.joint_limit_source,
                   "lower_rad": self._limits[side][0].tolist(), "upper_rad": self._limits[side][1].tolist()}
            for side in self.sides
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
        ``{side: q}``: the motion from it to ``q`` is checked too."""
        if reason := self.source_error():
            return reason
        targets = {}
        for side, target in q.items():
            if side not in self._limits:
                return f"{side}: no workspace gate for this arm"
            lower, upper = self._limits[side]
            target = np.asarray(target, dtype=float)
            if target.shape != lower.shape or not np.isfinite(target).all():
                return f"{side}: malformed joint target"
            if np.any(target < lower) or np.any(target > upper):
                return f"{side}: outside the joint limits at the target ({self.joint_limit_source})"
            targets[side] = target
        for side in self.rig_sides:
            if side in targets:
                continue
            measured = self.observe(side) if self.observe is not None else None
            if measured is None:
                return f"workspace gate: no live joint positions for the {side} arm"
            self.rig.set_q(side, measured)
        commanded = ", ".join(targets)
        if not self.rig.check(targets):
            return self._reason(commanded, on_the_way=False)
        start = {side: np.asarray(previous[side], dtype=float)
                 for side in targets if previous is not None and side in previous}
        if start and not self.rig.motion_clear(start, {side: targets[side] for side in start}):
            return self._reason(commanded, on_the_way=True)
        return None

    def _reason(self, commanded: str, *, on_the_way: bool) -> str:
        details = self.rig.last_collision_details or {}
        names = " and ".join(_plain(name) for name in details.get("bodies", ["something"]))
        where = "on the way to the target" if on_the_way else "at the target"
        gap = details.get("distance_m")
        if gap is None or gap <= 0:
            return f"{commanded}: workspace gate: {names} would touch {where}"
        return (f"{commanded}: workspace gate: would come within {gap * 1e3:.0f} mm: {names}, {where} "
                f"(at least {details.get('clearance_m', self.clearance_m) * 1e3:.0f} mm is kept)")

    def close(self) -> None:
        self.rig = None


def _plain(name: str) -> str:
    """A collision body's name as a person would say it."""
    side, dot, part = name.partition(".")
    if dot and side in ("left", "right"):
        part = part.replace("_", " ")
        what = part if part.startswith(("gripper", "wrist")) else part
        return f"the {side} arm's {what}"
    if name in ("pedestal", "static camera", "static_camera_stand"):
        return "the mount (" + name.replace("_", " ") + ")"
    return "the " + name
