"""Draw the rig's fixed bodies: the cameras, the wrist camera mount, the mount's collision boxes.

Three things, none of them in the arm's URDF:

* the static camera, from ``urdf/static_camera.urdf``, placed at the left eye
  pose the calibration file gives (``T_base_camera``, in that file's arm base
  frame);
* each wrist camera and its mount, from ``urdf/wrist_camera.urdf``, on the
  flange of the arm that carries it: one per ``wrist_cameras.wrist_<side>``
  entry of the calibration file;
* the mount collision boxes the planner checks every plan against
  (``tools/rig_model.py``), in the world frame.

Display only: the viewer checks nothing against any of them.
"""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..tools import rig_model
from ..visualization import geometry
from ..workspace_scene import revision
from .scene_geometry import boxes_mesh

log = logging.getLogger(__name__)

CAMERA_COLOR = (58, 60, 66)
MOUNT_COLOR = (150, 155, 165)
BOX_STYLE = ((70, 130, 235), 0.10, 1.5)   # colour, fill opacity, edge width
WRIST_PREFIX = "wrist_"


@lru_cache(maxsize=8)
def _mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    mesh = trimesh.load(path, force="mesh", process=False)
    return (np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.uint32))


def read_calibration(path: str) -> dict:
    """``{"static": (side, T_base_camera) | None, "wrist_sides": [...]}`` from a calibration file.

    Anything missing or malformed is left out rather than raised: a camera
    without a calibrated pose is simply not drawn.
    """
    out = {"static": None, "wrist_sides": []}
    try:
        with open(path, encoding="utf-8") as handle:
            calibration = json.load(handle)
    except (OSError, ValueError):
        return out
    if not isinstance(calibration, dict):
        return out
    side = calibration.get("side")
    try:
        pose = np.asarray(calibration["T_base_camera"], dtype=float)
    except (KeyError, TypeError, ValueError):
        pose = None
    if side in geometry.MOUNTS and pose is not None and pose.shape == (4, 4) and np.isfinite(pose).all():
        out["static"] = (side, pose)
    wrist = calibration.get("wrist_cameras")
    for name in (wrist if isinstance(wrist, dict) else {}):
        side = str(name)[len(WRIST_PREFIX):] if str(name).startswith(WRIST_PREFIX) else None
        if side in geometry.MOUNTS and side not in out["wrist_sides"]:
            out["wrist_sides"].append(side)
    return out


class RigBodies:
    """Camera bodies under the measured arm models, and the mount's collision boxes."""

    def __init__(self, server, models: dict) -> None:
        self.server, self.models = server, models
        self.show = {"camera_models": True, "mount_boxes": True}
        self._handles: dict[str, list] = {"camera_models": [], "mount_boxes": []}
        self._loaded: tuple | None = None
        self.drawn: list[str] = []
        self.box_count = 0
        self._draw_boxes(None)

    # -- mount collision boxes -------------------------------------------------

    def _draw_boxes(self, static_camera) -> None:
        for handle in self._handles["mount_boxes"]:
            handle.remove()
        self._handles["mount_boxes"] = []
        self.box_count = 0
        try:
            boxes = [(pose, size) for _name, _part, pose, size in rig_model.calibrated_mount_boxes(static_camera)]
        except (RuntimeError, ValueError, OSError) as exc:
            log.warning("mount collision boxes not drawn: %s", exc)
            return
        color, opacity, width = BOX_STYLE
        vertices, faces, edges = boxes_mesh(boxes)
        self._handles["mount_boxes"] = [
            self.server.scene.add_mesh_simple(
                "/robot/mount_boxes/fill", vertices, faces, color=color, opacity=opacity,
                side="double", visible=self.show["mount_boxes"],
            ),
            self.server.scene.add_line_segments(
                "/robot/mount_boxes/edges", edges, color, line_width=width,
                visible=self.show["mount_boxes"],
            ),
        ]
        self.box_count = len(boxes)

    # -- camera bodies ---------------------------------------------------------

    def follow(self, path: str) -> bool:
        """Redraw the camera bodies if the calibration file is new or has changed."""
        try:
            stat = os.stat(path)
            key = (path, revision(stat), revision(rig_model.MOUNT_MODEL.stat()))
        except OSError:
            key = (path, None, None)
        if key == self._loaded:
            return False
        self._loaded = key
        self.draw(read_calibration(path))
        return True

    def _flange(self, side: str) -> str | None:
        model = self.models[side]
        return next(
            (frame.name for link, frame in zip(model.chain, model.frames) if link.name == "flange"),
            None,
        )

    def _add_urdf(self, parent: str, urdf: Path, colors: dict) -> None:
        for visual, pose in geometry.fixed_visuals(urdf):
            vertices, faces = _mesh(visual.mesh)
            self._handles["camera_models"].append(self.server.scene.add_mesh_simple(
                f"{parent}/{visual.name}", vertices, faces,
                color=colors.get(visual.name, CAMERA_COLOR), scale=visual.scale,
                position=pose[:3, 3], wxyz=geometry.wxyz_from_rot(pose[:3, :3]),
                visible=self.show["camera_models"],
            ))

    def draw(self, calibration: dict) -> None:
        self._draw_boxes(calibration["static"])
        for handle in self._handles["camera_models"]:
            handle.remove()
        self._handles["camera_models"], self.drawn = [], []
        try:
            if calibration["static"] is not None:
                side, in_base = calibration["static"]
                world = rig_model.base_in_mount(side) @ in_base
                self._handles["camera_models"].append(self.server.scene.add_frame(
                    "/robot/camera_models/static", show_axes=False, position=world[:3, 3],
                    wxyz=geometry.wxyz_from_rot(world[:3, :3]), visible=self.show["camera_models"],
                ))
                self._add_urdf("/robot/camera_models/static", geometry.STATIC_CAMERA_URDF, {})
                self.drawn.append("static")
            for side in calibration["wrist_sides"]:
                flange = self._flange(side)
                if flange is None:
                    continue
                self._add_urdf(f"{flange}/camera_models", geometry.wrist_camera_urdf(side),
                               {"wrist_mount": MOUNT_COLOR})
                self.drawn.append(f"{WRIST_PREFIX}{side}")
        except (OSError, ValueError) as exc:
            log.warning("camera bodies not drawn: %s", exc)

    def set_visible(self, kind: str, visible: bool) -> None:
        if kind not in self.show:
            raise ValueError(f"unknown rig body kind {kind!r}")
        self.show[kind] = bool(visible)
        for handle in self._handles[kind]:
            handle.visible = bool(visible)

    def summary(self) -> str:
        cameras = ", ".join(self.drawn) if self.drawn else "none"
        return f"camera bodies: {cameras} · {self.box_count} mount collision boxes"
