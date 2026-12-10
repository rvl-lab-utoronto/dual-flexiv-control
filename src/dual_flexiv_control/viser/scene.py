"""Viser adapter for the backend-neutral robot geometry."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..visualization import geometry
from ..visualization import theme
from .layers import GEOMETRY_LAYERS
from .layers import LAYERS
from .layers import RIG_BODY_LAYERS
from .layers import defaults as layer_defaults
from .. import last_seen
from .rig_bodies import RigBodies
from .scene_geometry import SceneGeometryOverlay
from .wrist_cloud import WristClouds

log = logging.getLogger(__name__)

ARM_COLOR = getattr(
    theme,
    "ARM_COLORS",
    {"left": (80, 160, 255), "right": (255, 140, 80)},
)
STALE_COLOR = (200, 90, 85)
GHOST_COLOR = {"left": (130, 190, 255), "right": (255, 190, 140)}
FACTR_COLOR = (70, 235, 155)
GRIPPER_COLOR = (45, 47, 52)
TARGET_COLOR = (168, 110, 255)
TRACE_COLOR = (190, 130, 255)

# Live leaders deliberately use the original FACTR CAD, matching the first
# high-fidelity Viser implementation. The optional simplifier remains here for
# explicitly low-bandwidth uses, but convex-hulling its many CAD shells removes
# recognizable fasteners and servo details even at the less aggressive setting.
FACTR_LIVE_MESH_DECIMATION_FACTOR = 1

# The external FACTR CAD is roughly 1.18 million triangles per arm. This factor
# produces an approximately 50k-face optional display mesh when callers opt in.
FACTR_MESH_DECIMATION_FACTOR = 24
_MESH_CACHE_VERSION = 4
_MIN_COMPONENT_VOLUME_FRACTION = 0.000005


def _mesh_cache_path(path: Path, decimation_factor: int) -> Path:
    """Content-versioned cache path for one display-only simplified mesh."""
    override = os.environ.get("DFC_VISER_MESH_CACHE", "").strip()
    if override:
        root = Path(override).expanduser()
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        root = (
            Path(xdg).expanduser()
            if xdg else Path.home() / ".cache"
        ) / "dual-flexiv-control" / "viser-meshes"
    stat = path.stat()
    identity = "\0".join((
        str(path.resolve()), str(stat.st_size), str(stat.st_mtime_ns),
        str(decimation_factor), str(_MESH_CACHE_VERSION),
    ))
    digest = hashlib.sha256(identity.encode()).hexdigest()[:20]
    return root / f"{path.stem}-{digest}.npz"


def _read_simplified_cache(path: Path, decimation_factor: int):
    import trimesh

    cache_path = _mesh_cache_path(path, decimation_factor)
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as payload:
            vertices = np.asarray(payload["vertices"], dtype=np.float32)
            faces = np.asarray(payload["faces"], dtype=np.uint32)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(f"invalid cached vertex shape {vertices.shape}")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(f"invalid cached face shape {faces.shape}")
        return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    except Exception as exc:  # noqa: BLE001 - regenerate a damaged local cache
        log.warning("ignoring invalid simplified mesh cache %s: %s", cache_path, exc)
        return None


def _write_simplified_cache(path: Path, decimation_factor: int, mesh) -> None:
    cache_path = _mesh_cache_path(path, decimation_factor)
    temporary: Path | None = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=cache_path.parent, prefix=".mesh-", suffix=".npz", delete=False
        ) as handle:
            temporary = Path(handle.name)
        np.savez_compressed(
            temporary,
            vertices=np.asarray(mesh.vertices, dtype=np.float32),
            faces=np.asarray(mesh.faces, dtype=np.uint32),
        )
        os.replace(temporary, cache_path)
        temporary = None
    except Exception as exc:  # noqa: BLE001 - cache failure must not kill viewer
        log.warning("could not cache simplified viewer mesh %s: %s", path, exc)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _repair_for_viewer(mesh):
    """Turn multi-shell CAD tessellation into a bounded low-poly display mesh."""
    import trimesh

    parts = list(mesh.split(only_watertight=False))
    total_volume = sum(abs(float(part.volume)) for part in parts)
    volume_floor = max(total_volume * _MIN_COMPONENT_VOLUME_FRACTION, 1e-15)
    meaningful = [part for part in parts if abs(float(part.volume)) >= volume_floor]
    if not meaningful:
        meaningful = [max(parts, key=lambda part: len(part.faces))]
    hulls = [part.convex_hull for part in meaningful]

    # Hull construction is the topology-safe reduction step. Further support-
    # point resampling was visually too aggressive and could erase recognizable
    # leader-arm detail even though its bounds remained valid.
    simplified = trimesh.util.concatenate(hulls)

    if not len(simplified.faces) or not np.isfinite(simplified.vertices).all():
        raise ValueError("topology repair produced empty or non-finite geometry")
    if not np.allclose(simplified.extents, mesh.extents, rtol=0.03, atol=1e-6):
        raise ValueError(
            f"topology repair changed bounds {mesh.extents} -> {simplified.extents}"
        )
    return simplified


@lru_cache(maxsize=64)
def _load_mesh(path: Path, decimation_factor: int = 1):
    import trimesh

    path = Path(path)
    decimation_factor = max(1, int(decimation_factor))
    if decimation_factor > 1:
        cached = _read_simplified_cache(path, decimation_factor)
        if cached is not None:
            return cached
    # Processing welds each STL's three-vertices-per-triangle export into the
    # closed shells needed by the topology repair. Normal follower meshes keep
    # their original material-friendly, unprocessed representation.
    loaded = trimesh.load(
        path, force="mesh", process=decimation_factor > 1
    )
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"{path} did not load as a triangle mesh")
    if decimation_factor > 1 and len(loaded.faces) > 4:
        original_faces = len(loaded.faces)
        try:
            loaded = _repair_for_viewer(loaded)
        except Exception as exc:  # noqa: BLE001 - never make the arm disappear
            log.warning(
                "could not repair/simplify viewer mesh %s; using full CAD: %s",
                path, exc,
            )
            return loaded
        log.info(
            "repaired viewer mesh %s: %d -> %d triangles (%.1fx)",
            path.name, original_faces, len(loaded.faces),
            original_faces / max(1, len(loaded.faces)),
        )
        _write_simplified_cache(path, decimation_factor, loaded)
    return loaded


class RobotModel:
    """One independently poseable URDF chain under a Viser parent frame."""

    def __init__(
        self,
        server,
        root: str,
        chain: tuple[geometry.Link, ...],
        mount: dict,
        *,
        color: tuple[int, int, int] | None = None,
        opacity: float | None = None,
        scale: float = 1.0,
        mesh_decimation: int = 1,
        follower_gripper: bool = False,
        visible: bool = True,
    ) -> None:
        self.server = server
        self.root = root
        self.chain = chain
        # Viser's Frame ``scale`` changes only the displayed coordinate axes;
        # unlike a normal scene-graph transform it is deliberately not inherited
        # by children.  Keep the model scale here and apply it explicitly to link
        # offsets, visual origins, and mesh nodes.
        self.model_scale = float(scale)
        self.mesh_decimation = max(1, int(mesh_decimation))
        self.root_handle = server.scene.add_frame(
            root,
            show_axes=False,
            position=mount["translation"],
            wxyz=geometry.xyzw_to_wxyz(mount["quat_xyzw"]),
            visible=visible,
        )
        self.frames = []
        path = root
        for link in chain:
            path = f"{path}/{link.name}"
            frame = server.scene.add_frame(path, show_axes=False)
            self.frames.append(frame)
            for visual in link.visuals:
                self._add_visual(path, visual, color=color, opacity=opacity)
        if follower_gripper:
            self._add_gripper(color=color, opacity=opacity)
        self.update(np.zeros(7))

    @property
    def visible(self) -> bool:
        return bool(self.root_handle.visible)

    @visible.setter
    def visible(self, value: bool) -> None:
        self.root_handle.visible = bool(value)

    def _add_visual(self, parent: str, visual: geometry.Visual, *, color, opacity) -> None:
        if not visual.mesh.is_file():
            return
        visual_path = f"{parent}/visual/{visual.name}"
        mesh_scale = tuple(
            self.model_scale * float(component) for component in visual.scale
        )
        self.server.scene.add_frame(
            visual_path,
            show_axes=False,
            position=self.model_scale * np.asarray(visual.xyz, dtype=float),
            wxyz=geometry.xyzw_to_wxyz(geometry.quat_from_rpy(*visual.rpy)),
        )
        try:
            mesh = _load_mesh(visual.mesh, self.mesh_decimation).copy()
            if color is None:
                self.server.scene.add_mesh_trimesh(
                    f"{visual_path}/mesh", mesh, scale=mesh_scale
                )
            else:
                self.server.scene.add_mesh_simple(
                    f"{visual_path}/mesh",
                    np.asarray(mesh.vertices, dtype=np.float32),
                    np.asarray(mesh.faces, dtype=np.uint32),
                    color=color,
                    opacity=opacity,
                    side="double",
                    scale=mesh_scale,
                )
        except Exception as exc:  # noqa: BLE001 - one visual cannot kill the viewer
            log.warning("could not load viewer mesh %s: %s", visual.mesh, exc)

    def _add_gripper(self, *, color, opacity) -> None:
        """The follower gripper: Flexiv's articulated model, or the frozen STL without it."""
        self._gripper_links: list = []
        self.gripper_width: float | None = None
        try:
            self._add_articulated_gripper(color=color, opacity=opacity)
        except Exception as exc:  # noqa: BLE001 - a missing model cannot kill the viewer
            log.warning("articulated gripper not drawn (%s); using the fixed mesh", exc)
            self._gripper_links = []
            self._add_fixed_gripper(color=color, opacity=opacity)

    def _add_articulated_gripper(self, *, color, opacity) -> None:
        flange_index = next(i for i, link in enumerate(self.chain) if link.name == "flange")
        tree = geometry.driven_tree()
        paths = {"flange": f"{self.frames[flange_index].name}/gripper"}
        self.server.scene.add_frame(paths["flange"], show_axes=False)
        for link in tree:
            path = paths[link.name] = f"{paths[link.parent]}/{link.name}"
            frame = self.server.scene.add_frame(path, show_axes=False)
            self._gripper_links.append((link, frame))
            for visual in link.visuals:
                self._add_visual(path, visual, color=GRIPPER_COLOR if color is None else color,
                                 opacity=opacity)
        self._gripper_tree = tree
        self.set_gripper_width(geometry.GRIPPER_OPEN_M)
        self.gripper_width = None            # drawn open, but not measured

    def set_gripper_width(self, width_m: float) -> None:
        """Pose the fingers so their pads are ``width_m`` apart (the measured width)."""
        if not getattr(self, "_gripper_links", None):
            return
        width = float(width_m)
        if not np.isfinite(width):
            return
        if self.gripper_width is not None and abs(width - self.gripper_width) < 2e-4:
            return
        self.gripper_width = width
        value = geometry.gripper_driver_value(self._gripper_tree, width)
        for link, frame in self._gripper_links:
            quat = geometry.quat_from_rpy(*link.rpy)
            if link.gain:
                quat = geometry.quat_mul(
                    quat, geometry.quat_from_axis_angle(link.axis, link.angle(value)))
            frame.position = self.model_scale * np.asarray(link.xyz, dtype=float)
            frame.wxyz = geometry.xyzw_to_wxyz(quat)

    def _add_fixed_gripper(self, *, color, opacity) -> None:
        if not geometry.GRAV_GRIPPER_STL.is_file():
            return
        try:
            flange_index = next(i for i, link in enumerate(self.chain) if link.name == "flange")
        except StopIteration:
            return
        parent = self.frames[flange_index].name
        path = f"{parent}/visual/grav_gripper"
        self.server.scene.add_frame(
            path,
            show_axes=False,
            position=self.model_scale * np.asarray((0.0, 0.0, 0.075038)),
            wxyz=geometry.xyzw_to_wxyz(
                geometry.quat_from_rpy(np.pi / 2, 0.0, np.pi / 2)
            ),
        )
        mesh = _load_mesh(
            geometry.GRAV_GRIPPER_STL, self.mesh_decimation
        ).copy()
        mesh_scale = (0.001 * self.model_scale,) * 3
        if color is None:
            self.server.scene.add_mesh_trimesh(
                f"{path}/mesh", mesh, scale=mesh_scale
            )
        else:
            self.server.scene.add_mesh_simple(
                f"{path}/mesh",
                np.asarray(mesh.vertices, dtype=np.float32),
                np.asarray(mesh.faces, dtype=np.uint32),
                color=color,
                opacity=opacity,
                side="double",
                scale=mesh_scale,
            )

    def update(self, q) -> None:
        q = np.asarray(q, dtype=float).reshape(-1)
        joint_index = 0
        for index, (link, frame) in enumerate(zip(self.chain, self.frames)):
            quat = geometry.quat_from_rpy(*link.rpy)
            if index > 0 and joint_index < q.size:
                quat = geometry.quat_mul(
                    quat,
                    geometry.quat_from_axis_angle(link.axis, float(q[joint_index])),
                )
                joint_index += 1
            frame.position = self.model_scale * np.asarray(link.xyz, dtype=float)
            frame.wxyz = geometry.xyzw_to_wxyz(quat)


# layer -> (wrench components, metres per unit, unit, colour)
WRENCH_LAYERS = {
    "tcp_force": (slice(0, 3), 0.01, "N", (255, 140, 0)),
    "tcp_torque": (slice(3, 6), 0.1, "Nm", (190, 80, 255)),
}


def arrow_segments(origin, vector) -> np.ndarray:
    """Line segments ``(3, 2, 3)`` of an arrow from ``origin`` along ``vector``: shaft and two barbs."""
    origin, vector = np.asarray(origin, float), np.asarray(vector, float)
    tip, length = origin + vector, float(np.linalg.norm(vector))
    if length < 1e-9:
        return np.broadcast_to(origin, (3, 2, 3)).astype(np.float32)
    along = vector / length
    side = np.cross(along, (0.0, 0.0, 1.0) if abs(along[2]) < 0.9 else (1.0, 0.0, 0.0))
    side /= np.linalg.norm(side)
    head = min(0.02, 0.3 * length)
    barbs = [tip - head * along + 0.5 * head * sign * side for sign in (1.0, -1.0)]
    return np.asarray([(origin, tip), (tip, barbs[0]), (tip, barbs[1])], dtype=np.float32)


# The torque is drawn on a sphere of this radius around the TCP: wide enough to
# clear the fingers and pads, which reach 6.5 cm sideways and 1 cm ahead of it.
TORQUE_SPHERE_RADIUS_M = 0.09
TORQUE_ARC_MAX_RAD = np.deg2rad(300.0)
TORQUE_ARC_STEPS = 24


def _rot_from_wxyz(quat) -> np.ndarray:
    w, x, y, z = np.asarray(quat, float) / np.linalg.norm(quat)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def torque_arc_segments(origin, torque, tool_rot, scale) -> np.ndarray:
    """A torque about ``origin`` (the TCP) as a curved arrow on a sphere around it.

    The arrow is an arc of the great circle at right angles to the torque axis,
    on the sphere of ``TORQUE_SPHERE_RADIUS_M`` about the TCP, turning the way
    the torque does (right-hand rule). Its length along the arc is ``scale``
    metres per newton-metre, and stops growing at ``TORQUE_ARC_MAX_RAD`` so a
    large torque never closes the circle. The arc is centred ahead of the
    fingertips where it can be, and to the side when the torque is about the
    tool axis itself, so a small torque is not hidden by the gripper.
    ``tool_rot`` is the TCP orientation in the frame of ``origin`` and
    ``torque``. Returns ``(TORQUE_ARC_STEPS + 2, 2, 3)``: the arc, then the two
    barbs, each of which starts at the arrow's tip.
    """
    origin, torque = np.asarray(origin, float), np.asarray(torque, float)
    size = float(np.linalg.norm(torque))
    if size < 1e-9:
        return np.broadcast_to(origin, (TORQUE_ARC_STEPS + 2, 2, 3)).astype(np.float32)
    axis = torque / size
    tool_rot = np.asarray(tool_rot, float)
    reference = tool_rot[:, 2] if abs(axis @ tool_rot[:, 2]) < 0.9 else tool_rot[:, 0]
    u = reference - (reference @ axis) * axis
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    radius = TORQUE_SPHERE_RADIUS_M
    sweep = min(size * scale / radius, TORQUE_ARC_MAX_RAD)
    angles = np.linspace(-0.5 * sweep, 0.5 * sweep, TORQUE_ARC_STEPS + 1)
    points = origin + radius * (np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v))
    tip, end = points[-1], angles[-1]
    radial = np.cos(end) * u + np.sin(end) * v
    tangent = -np.sin(end) * u + np.cos(end) * v
    head = min(0.02, 0.3 * radius * sweep)
    barbs = [(tip, tip - head * tangent + 0.5 * head * sign * radial) for sign in (1.0, -1.0)]
    arc = np.stack([points[:-1], points[1:]], axis=1)
    return np.concatenate([arc, np.asarray(barbs)]).astype(np.float32)


class RobotScene:
    """The complete dual-arm scene shared by live view and episode replay."""

    def __init__(self, server, factr_urdfs: dict[str, Path] | None = None) -> None:
        self.server = server
        self.chain = geometry.parse_chain()
        self.real: dict[str, RobotModel] = {}
        self.stale_labels = {}
        # {side: {"q", "t"}} from the session's last-seen file: where to draw an
        # arm that publishes nothing, and what its warning label says.
        self.last_seen: dict[str, dict] = {}
        self._stale_text: dict[str, str] = {}
        self.ghost: dict[str, RobotModel] = {}
        self.factr: dict[str, RobotModel] = {}
        self.target: dict[str, RobotModel] = {}
        # Calibration targets are deliberately separate from eval/skill targets.
        # The live consumer clears policy targets on every non-eval tick; sharing
        # those handles made a calibration pose disappear almost immediately after
        # the dashboard selected it.  Build these models lazily because calibration
        # is infrequent and each model carries a complete follower mesh tree.
        self.calibration: dict[str, RobotModel] = {}
        self._traces = {}
        self._tips = {}
        self._depth = None
        self._scene_cloud = None
        self._frustums = {}

        self.layers = layer_defaults()
        self._wrench: dict[tuple[str, str], tuple] = {}
        self._pedestal = None
        server.scene.set_up_direction("+z")
        self._grid = server.scene.add_grid(
            "/world/grid", width=4.0, height=4.0, cell_size=0.1,
            section_size=0.5, cell_color=(55, 62, 75),
            section_color=(88, 98, 116), plane="xy",
            position=(0.0, 0.0, -1.36),
        )
        if geometry.PEDESTAL_GLB.is_file():
            self._pedestal = server.scene.add_glb(
                "/robot/pedestal",
                geometry.PEDESTAL_GLB.read_bytes(),
                position=geometry.PED_TRANSLATION,
                wxyz=geometry.xyzw_to_wxyz(geometry.PED_QUAT_XYZW),
            )
        for side in geometry.MOUNTS:
            mount = geometry.MOUNTS[side]
            self.real[side] = RobotModel(
                server, f"/robot/{side}/measured", self.chain, mount,
                color=ARM_COLOR[side], follower_gripper=True, visible=True,
            )
            self.stale_labels[side] = server.scene.add_label(
                f"/robot/{side}/stale_warning",
                f"{side.upper()} · NO LIVE q",
                position=np.asarray(mount["translation"]) + np.asarray((0.0, 0.0, 0.18)),
                visible=True,
            )
            self.ghost[side] = RobotModel(
                server, f"/robot/{side}/command", self.chain, mount,
                color=GHOST_COLOR[side], opacity=0.2,
                follower_gripper=True, visible=False,
            )
            self.target[side] = RobotModel(
                server, f"/robot/{side}/target", self.chain, mount,
                color=TARGET_COLOR, opacity=0.34, visible=False,
            )
            factr_chain = self.chain
            factr_mesh_decimation = FACTR_LIVE_MESH_DECIMATION_FACTOR
            factr_path = (factr_urdfs or {}).get(side)
            if factr_path is not None:
                try:
                    factr_chain = geometry.localize_factr_base_meshes(
                        geometry.parse_chain(factr_path, "base_link")
                    )
                except Exception as exc:  # noqa: BLE001
                    log.warning("could not load FACTR %s URDF: %s", side, exc)
            self.factr[side] = RobotModel(
                server, f"/robot/{side}/factr", factr_chain,
                geometry.factr_mount(side), color=FACTR_COLOR, opacity=0.45,
                scale=geometry.FACTR_LIVE_DISPLAY_SCALE, visible=False,
                mesh_decimation=factr_mesh_decimation,
            )
        # The planner's table, keep-out and gripper boxes, from the calibration file.
        self.geometry = SceneGeometryOverlay(server, self.real)
        for name, kind in GEOMETRY_LAYERS.items():
            self.geometry.set_visible(kind, self.layers[name])
        self.wrist_clouds = WristClouds(server, self.real)
        # The cameras, the wrist camera mount and the mount's collision boxes.
        self.rig_bodies = RigBodies(server, self.real)
        for name in RIG_BODY_LAYERS:
            self.rig_bodies.set_visible(name, self.layers[name])

    def _on(self, layer: str) -> bool:
        return bool(getattr(self, "layers", {}).get(layer, True))

    def set_layer(self, name: str, visible: bool) -> None:
        """Show or hide one layer of the view (see ``layers.LAYERS``)."""
        if name not in LAYERS:
            raise ValueError(f"unknown viewer layer {name!r}")
        visible = bool(visible)
        self.layers[name] = visible
        if name in ("left_arm", "right_arm"):
            side = name.split("_")[0]
            self.real[side].visible = visible
            if not visible:
                self.stale_labels[side].visible = False
        elif name == "leaders":
            if not visible:
                for model in (*self.ghost.values(), *self.factr.values()):
                    model.visible = False
        elif name == "targets":
            if not visible:
                self.clear_targets()
        elif name in GEOMETRY_LAYERS:
            self.geometry.set_visible(GEOMETRY_LAYERS[name], visible)
        elif name in RIG_BODY_LAYERS:
            self.rig_bodies.set_visible(name, visible)
        elif name in WRENCH_LAYERS:
            if not visible:
                for (_side, layer), handles in self._wrench.items():
                    if layer == name:
                        for handle in handles:
                            handle.visible = False
        elif name == "point_cloud":
            for handle in (self._depth, self._scene_cloud):
                if handle is not None and not visible:
                    handle.visible = False
            if not visible:
                self.wrist_clouds.hide()
        elif name == "cameras":
            for handle in self._frustums.values():
                handle.visible = visible
        else:
            handle = self._pedestal if name == "pedestal" else self._grid
            if handle is not None:
                handle.visible = visible
        # Layers fed by streams (arms, leaders, targets, clouds) come back on
        # the consumer's next tick, which redraws them from the newest samples.

    def update_followers(self, configs: dict[str, np.ndarray]) -> None:
        for side in geometry.MOUNTS:
            q = configs.get(side)
            live = q is not None and np.asarray(q).size >= 7
            shown = self._on(f"{side}_arm")
            self.real[side].visible = shown
            self.stale_labels[side].visible = shown and not live
            if live:
                self.real[side].update(np.asarray(q)[:7])
                continue
            seen = self.last_seen.get(side)
            text = f"{side.upper()} · NO LIVE q"
            if seen is not None:
                text += f" · last seen {last_seen.age_text(seen['t'])}"
                self.real[side].update(np.asarray(seen["q"], dtype=float)[:7])
            if self._stale_text.get(side) != text:
                self._stale_text[side] = text
                self.stale_labels[side].text = text

    def update_gripper_widths(self, widths: dict[str, float]) -> None:
        """Set each measured arm's fingers to its gripper's measured width [m]."""
        for side, width in widths.items():
            if side in self.real:
                self.real[side].set_gripper_width(width)

    def gripper_summary(self) -> str:
        parts = []
        for side, model in self.real.items():
            width = getattr(model, "gripper_width", None)
            if getattr(model, "_gripper_links", None):
                parts.append(f"{side} {width * 1e3:.1f} mm" if width is not None
                             else f"{side} no reading (drawn open)")
        return " · ".join(parts)

    def update_wrench(self, eef: dict[str, np.ndarray], wrench: dict[str, np.ndarray]) -> None:
        """Draw each arm's external TCP force and torque as arrows from its TCP.

        ``eef[side]`` is the TCP position and ``wrench[side]`` the wrench
        ``(fx, fy, fz, tx, ty, tz)``, both as the arm controller reports them
        in its world frame (``geometry.arm_world_rot``). The force arrow starts
        at the TCP and points the way the force does, 1 cm per newton. The
        torque is a curved arrow on a sphere around the TCP, turning the way
        the torque does, 10 cm of arc per newton-metre
        (:func:`torque_arc_segments`). The number is at each arrow's tip.
        """
        for side in geometry.MOUNTS:
            for layer, (part, scale, unit, color) in WRENCH_LAYERS.items():
                handles = self._wrench.get((side, layer))
                value = wrench.get(side)
                if not self._on(layer) or side not in eef or value is None or np.size(value) < 6:
                    for handle in handles or ():
                        handle.visible = False
                    continue
                vector = geometry.arm_world_rot(side) @ np.asarray(value, float)[part]
                origin = geometry.arm_world_point(side, eef[side])
                if layer == "tcp_torque":
                    pose = np.asarray(eef[side], float)
                    tool = (_rot_from_wxyz(pose[3:7])
                            if pose.size >= 7 and np.linalg.norm(pose[3:7]) > 1e-6 else np.eye(3))
                    segments = torque_arc_segments(
                        origin, vector, geometry.arm_world_rot(side) @ tool, scale)
                else:
                    segments = arrow_segments(origin, vector * scale)
                text = f"{float(np.linalg.norm(vector)):.1f} {unit}"
                if handles is None:
                    line = self.server.scene.add_line_segments(
                        f"/robot/{side}/{layer}", segments, color, line_width=5.0)
                    label = self.server.scene.add_label(
                        f"/robot/{side}/{layer}_label", text, position=segments[-1, 0])
                    self._wrench[(side, layer)] = (line, label)
                else:
                    line, label = handles
                    line.points, line.visible = segments, True
                    label.text, label.position, label.visible = text, segments[-1, 0], True

    def update_commands(self, configs: dict[str, np.ndarray]) -> None:
        for side, model in self.ghost.items():
            q = configs.get(side)
            model.visible = self._on("leaders") and q is not None and np.asarray(q).size >= 7
            if model.visible:
                model.update(np.asarray(q)[:7])

    def update_factr(self, configs: dict[str, np.ndarray]) -> None:
        for side, model in self.factr.items():
            q = configs.get(side)
            model.visible = self._on("leaders") and q is not None and np.asarray(q).size >= 7
            if model.visible:
                model.update(np.asarray(q)[:7])

    def update_targets(
        self,
        target_q: dict[str, np.ndarray],
        real_q: dict[str, np.ndarray],
        *,
        q_paths: dict[str, np.ndarray] | None = None,
        target_eef: dict[str, np.ndarray] | None = None,
        real_eef: dict[str, np.ndarray] | None = None,
    ) -> None:
        if not self._on("targets"):
            self.clear_targets()
            return
        q_paths, target_eef, real_eef = q_paths or {}, target_eef or {}, real_eef or {}
        active = set(target_q) | set(target_eef)
        for side, model in self.target.items():
            q = target_q.get(side)
            model.visible = q is not None and np.asarray(q).size >= 7
            if model.visible:
                model.update(np.asarray(q)[:7])
            if side not in active:
                self._hide_trace(side)
                continue
            p_now = None
            if side in real_eef:
                p_now = geometry.mount_world_point(side, real_eef[side])
            elif side in real_q:
                p_now = geometry.fk_world_eef(side, real_q[side])
            points = [] if p_now is None else [p_now]
            if side in q_paths:
                path = np.asarray(q_paths[side])
                points.extend(geometry.fk_world_eef(side, row[:7]) for row in path)
                p_end = points[-1]
            elif q is not None:
                p_end = geometry.fk_world_eef(side, np.asarray(q)[:7])
                points.append(p_end)
            else:
                p_end = geometry.mount_world_point(side, target_eef[side])
                points.append(p_end)
            self._show_trace(side, np.asarray(points), np.asarray(p_end))

    def clear_targets(self) -> None:
        for side, model in self.target.items():
            model.visible = False
            self._hide_trace(side)

    def _show_trace(self, side: str, points: np.ndarray, tip: np.ndarray) -> None:
        tip_points = np.asarray(tip, dtype=np.float32).reshape(1, 3)
        handle = self._tips.get(side)
        if handle is None:
            handle = self.server.scene.add_point_cloud(
                f"/robot/{side}/target_tip", tip_points, TRACE_COLOR,
                point_size=0.035, point_shape="circle", precision="float32",
            )
            self._tips[side] = handle
        else:
            handle.points, handle.visible = tip_points, True
        if len(points) < 2:
            return
        segments = np.stack((points[:-1], points[1:]), axis=1).astype(np.float32)
        line = self._traces.get(side)
        if line is None:
            line = self.server.scene.add_line_segments(
                f"/robot/{side}/target_trace", segments, TRACE_COLOR, line_width=4.0
            )
            self._traces[side] = line
        else:
            line.points, line.visible = segments, True

    def _hide_trace(self, side: str) -> None:
        for handles in (self._tips, self._traces):
            if side in handles:
                handles[side].visible = False

    def show_calibration(self, side: str, q) -> None:
        if side not in geometry.MOUNTS:
            raise ValueError(f"unknown calibration target side {side!r}")
        if side not in self.calibration:
            self.calibration[side] = RobotModel(
                self.server,
                f"/robot/{side}/calibration_target",
                self.chain,
                geometry.MOUNTS[side],
                color=TARGET_COLOR,
                opacity=0.5,
                visible=False,
            )
        for candidate, model in self.calibration.items():
            model.visible = candidate == side
        self.calibration[side].update(np.asarray(q, dtype=float)[:7])

    def clear_calibration(self) -> None:
        for model in self.calibration.values():
            model.visible = False

    def add_camera_frustum(self, name: str, cam) -> None:
        rotation, translation = geometry.camera_world_pose(cam)
        # Viser/OpenGL cameras look down -Z with +Y up; rig optical frames are
        # +Z forward, +Y down.
        rotation = rotation @ np.diag((1.0, -1.0, -1.0))
        handle = self.server.scene.add_camera_frustum(
            f"/robot/camera/{name}",
            fov=np.deg2rad(float(cam.hfov_deg)),
            aspect=float(cam.width) / float(cam.height),
            scale=0.04,
            color=(160, 190, 220),
            position=translation,
            wxyz=geometry.wxyz_from_rot(rotation),
        )
        handle.visible = self._on("cameras")
        self._frustums[name] = handle

    def update_depth(self, points: np.ndarray | None, colors: np.ndarray | None) -> None:
        if not self._on("point_cloud") or points is None or colors is None or not len(points):
            if self._depth is not None:
                self._depth.visible = False
            return
        points = np.asarray(points, dtype=np.float32)[::2]
        colors = np.asarray(colors, dtype=np.uint8)[::2]
        if self._depth is None:
            self._depth = self.server.scene.add_point_cloud(
                "/robot/depth_cloud", points, colors,
                point_size=0.004, precision="float32",
            )
        else:
            self._depth.points = points
            self._depth.colors = colors
            self._depth.visible = True

    def update_scene_cloud(self, points: np.ndarray | None, colors: np.ndarray | None) -> None:
        """Calibrated stereo cloud of the workspace, already in world coordinates."""
        if not self._on("point_cloud") or points is None or colors is None or not len(points):
            if self._scene_cloud is not None:
                self._scene_cloud.visible = False
            return
        if self._scene_cloud is None:
            self._scene_cloud = self.server.scene.add_point_cloud(
                "/scene/cloud", points, colors, point_size=0.003, precision="float32",
            )
        else:
            self._scene_cloud.points = points
            self._scene_cloud.colors = colors
            self._scene_cloud.visible = True
