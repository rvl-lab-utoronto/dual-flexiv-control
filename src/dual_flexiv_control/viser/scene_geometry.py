"""Draw the calibrated workspace collision boxes under the measured arm and flange."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from ..visualization import geometry
from ..workspace_scene import load_boxes as load, parse_boxes as parse, revision

log = logging.getLogger(__name__)

KINDS = ("table", "obstacles", "tool_boxes")
STYLE = {
    # kind: (colour, fill opacity, edge width)
    "table": ((150, 158, 170), 0.18, 1.5),
    "obstacles": ((235, 80, 70), 0.07, 2.5),
    "tool_boxes": ((245, 200, 60), 0.30, 1.0),
}

_CORNERS = np.array(
    [[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]
)
_FACES = np.array([
    [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
    [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
])
_EDGES = np.array([
    [0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3],
    [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7],
])


def boxes_mesh(boxes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices, triangles and edge segments [N, 2, 3] of boxes given as (pose, size)."""
    vertices, faces, edges = [], [], []
    for index, (pose, size) in enumerate(boxes):
        corners = (_CORNERS * size) @ pose[:3, :3].T + pose[:3, 3]
        vertices.append(corners)
        faces.append(_FACES + 8 * index)
        edges.append(corners[_EDGES])
    return (
        np.concatenate(vertices).astype(np.float32),
        np.concatenate(faces).astype(np.uint32),
        np.concatenate(edges).astype(np.float32),
    )


class SceneGeometryOverlay:
    """The planner's boxes for one calibration file, under the measured arm models."""

    def __init__(self, server, models: dict) -> None:
        self.server = server
        self.models = models
        self.show = {kind: True for kind in KINDS}
        self.counts = {kind: 0 for kind in KINDS}
        self.side: str | None = None
        self.error: str | None = None
        self._handles: dict[str, list] = {kind: [] for kind in KINDS}
        self._loaded: tuple | None = None
        self._frame = None

    def follow(self, path: str) -> bool:
        """Draw ``path`` if it is new or has changed. Returns True when redrawn."""
        try:
            stat = os.stat(path)
        except OSError:
            if self._loaded is not None or self.error is None:
                self.clear()
                self.error = f"no calibration file at {path}"
                return True
            return False
        key = (path, revision(stat))
        if key == self._loaded:
            return False
        self._loaded = key
        try:
            self.draw(load(path))
        except (OSError, ValueError) as exc:
            self.clear(keep_loaded=True)
            self.error = f"{Path(path).name}: {exc}"
            log.warning("scene geometry not drawn: %s", self.error)
        return True

    def draw(self, parsed: dict) -> None:
        self.clear(keep_loaded=True)
        side = parsed["side"]
        model = self.models[side]
        flange = next(
            (frame.name for link, frame in zip(model.chain, model.frames) if link.name == "flange"),
            None,
        )
        # The table and keep-out boxes get their own frame at the arm's base, so
        # hiding the arm does not hide them. The gripper boxes ride on the flange.
        mount = geometry.MOUNTS[side]
        base = f"/scene_geometry/{side}"
        self._frame = self.server.scene.add_frame(
            base, show_axes=False, position=mount["translation"],
            wxyz=geometry.xyzw_to_wxyz(mount["quat_xyzw"]),
        )
        parents = {"table": base, "obstacles": base, "tool_boxes": flange}
        for kind in KINDS:
            boxes, parent = parsed[kind], parents[kind]
            if not boxes or parent is None:
                continue
            color, opacity, width = STYLE[kind]
            vertices, faces, edges = boxes_mesh(boxes)
            name = f"{parent}/{kind}" if parent == base else f"{parent}/scene_geometry/{kind}"
            self._handles[kind] = [
                self.server.scene.add_mesh_simple(
                    f"{name}/fill", vertices, faces, color=color, opacity=opacity,
                    side="double", visible=self.show[kind],
                ),
                self.server.scene.add_line_segments(
                    f"{name}/edges", edges, color, line_width=width, visible=self.show[kind],
                ),
            ]
            self.counts[kind] = len(boxes)
        self.side = side

    def set_visible(self, kind: str, visible: bool) -> None:
        if kind not in KINDS:
            raise ValueError(f"unknown scene geometry kind {kind!r}")
        self.show[kind] = bool(visible)
        for handle in self._handles[kind]:
            handle.visible = bool(visible)

    def clear(self, *, keep_loaded: bool = False) -> None:
        for kind in KINDS:
            for handle in self._handles[kind]:
                handle.remove()
            self._handles[kind] = []
            self.counts[kind] = 0
        if self._frame is not None:
            self._frame.remove()
            self._frame = None
        self.side = self.error = None
        if not keep_loaded:
            self._loaded = None

    def summary(self) -> str:
        if self.error:
            return self.error
        if self.side is None:
            return "none loaded"
        parts = [
            f"{self.counts[kind]} {kind.replace('_', ' ')}" + ("" if self.show[kind] else " (hidden)")
            for kind in KINDS
        ]
        return f"{self.side} arm · " + ", ".join(parts)
