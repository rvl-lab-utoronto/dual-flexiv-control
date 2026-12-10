"""The rig's fixed structure as collision boxes: the pedestal and the static camera.

``assets/robot/mount_collision.json`` (built by ``scripts/build_mount_model.py``
from the pedestal CAD and the static camera's calibrated pose) holds the boxes
in the mount frame. ``mount_obstacles(side)`` gives them in that arm's base
frame, in the planner's obstacle format. ``RobotPlanning`` adds them to every
collision-checked plan, so a program does not choose whether the mount exists.

The arm's own ``base_link`` is bolted to the mount, so each box carries
``ignore_links: ["base_link"]``: every other link is checked against it.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..visualization import geometry
from .kinematics import transform

MOUNT_MODEL = geometry.ASSETS / "mount_collision.json"
#: Links never checked against the mount: fixed to it by construction.
FIXED_TO_MOUNT = ("base_link",)


class RigModelError(RuntimeError):
    pass


def base_in_mount(side: str) -> np.ndarray:
    """4x4 pose of ``side``'s arm base in the mount frame."""
    if side not in geometry.MOUNTS:
        raise RigModelError(f"unknown arm side {side!r}; expected one of {sorted(geometry.MOUNTS)}")
    mount = geometry.MOUNTS[side]
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = np.asarray(mount["rot"], dtype=float), mount["translation"]
    return pose


@lru_cache(maxsize=4)
def _load(path: str, revision: tuple) -> tuple:
    try:
        model = json.loads(Path(path).read_text(encoding="utf-8"))
        boxes = []
        for box in model["boxes"]:
            pose = np.asarray(box["pose"], dtype=float)
            size = np.asarray(box["size"], dtype=float)
            if pose.shape != (4, 4) or size.shape != (3,) or not np.isfinite(pose).all() \
                    or not np.isfinite(size).all() or np.any(size <= 0):
                raise ValueError(f"box {box.get('name')!r} needs a 4x4 pose and three positive sizes")
            boxes.append((str(box["name"]), str(box.get("part", "")), pose, size))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise RigModelError(f"mount collision model {path} is unusable: {exc}") from exc
    if not boxes:
        raise RigModelError(f"mount collision model {path} has no boxes")
    return tuple(boxes)


def mount_boxes(path: str | Path = MOUNT_MODEL) -> tuple:
    """``(name, part, pose, size)`` of every box, poses in the mount frame.

    Raises ``RigModelError`` when the model is missing or malformed: a plan must
    not silently go ahead without the mount.
    """
    path = Path(path)
    try:
        stat = path.stat()
    except OSError as exc:
        raise RigModelError(
            f"no mount collision model at {path}; build it with scripts/build_mount_model.py"
        ) from exc
    return _load(str(path), (stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_size))


# Padding around the static camera body, and the width of its unmeasured support.
# The camera's calibrated position is only known to a few centimetres (the two
# candidate poses of 2026-12-09 are 33 mm apart), so the padding covers that.
CAMERA_PAD_M = 0.05
STAND_FOOT_M = 0.14


def camera_boxes(side: str, optical_pose, pedestal_top: float) -> tuple:
    """Bound the same URDF mesh the viewer draws, at the current calibrated pose."""
    import trimesh

    (visual, in_optical), = geometry.fixed_visuals(geometry.STATIC_CAMERA_URDF)
    mesh = trimesh.load(str(visual.mesh), force="mesh", process=False)
    lo, hi = np.asarray(mesh.bounds) * visual.scale
    centre = np.eye(4)
    centre[:3, 3] = (lo + hi) / 2
    body = base_in_mount(side) @ transform(optical_pose, "T_base_camera") @ in_optical @ centre
    boxes = [("static_camera", "static_camera", body, hi - lo + 2 * CAMERA_PAD_M)]
    height = body[2, 3] - pedestal_top
    if height > 0:
        stand = np.eye(4)
        stand[:3, 3] = body[:3, 3]
        stand[2, 3] -= height / 2
        boxes.append(("static_camera_stand", "static_camera", stand,
                      np.array([STAND_FOOT_M, STAND_FOOT_M, height])))
    return tuple(boxes)


def calibrated_mount_boxes(static_camera, path: str | Path = MOUNT_MODEL) -> tuple:
    """Use the CAD pedestal and place camera bodies from the rig calibration."""
    pedestal = tuple(box for box in mount_boxes(path) if box[1] == "pedestal")
    if not pedestal:
        raise RigModelError(f"mount collision model {path} contains no pedestal")
    if static_camera is None:
        return pedestal
    top = max(pose[2, 3] + np.abs(pose[2, :3]) @ size / 2 for _, _, pose, size in pedestal)
    return pedestal + camera_boxes(*static_camera, top)


def mount_obstacles(side: str, path: str | Path = MOUNT_MODEL, *, boxes=None) -> list[dict]:
    """The mount's boxes as planner obstacles in ``side``'s arm base frame."""
    to_base = np.linalg.inv(base_in_mount(side))
    return [
        {"name": name, "pose": (to_base @ pose).tolist(), "size": size.tolist(),
         "ignore_links": list(FIXED_TO_MOUNT)}
        for name, _part, pose, size in (mount_boxes(path) if boxes is None else boxes)
    ]
