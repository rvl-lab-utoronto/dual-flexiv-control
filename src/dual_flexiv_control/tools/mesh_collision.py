"""Mesh collision checking of the rig, on Pinocchio + coal.

Both arms, the gripper and wrist camera on each flange, the pedestal and the
static camera are convex hulls of their real meshes (``assets/robot/
collision_hulls.json``, built offline by ``scripts/build_collision_hulls.py``
with CoACD). Each hull contains its piece of mesh, so a clear answer means the
meshes are clear. The table and the static camera's bracket (in no CAD) are
boxes. There are no keep-out volumes: what is checked is what is there.

The libraries do the work:

* Pinocchio holds one model of the whole rig in the mount frame: two Rizon 4s
  chains at their mounts, every hull attached to its link, the static scene
  attached to the world. It places everything for a joint vector (forward
  kinematics in C++).
* Pairs that can never meet (a link and its neighbours, parts bolted together,
  an arm base and the pedestal) are simply not registered; pairs that are not
  ours to check (the other arm against itself or the mount) are deactivated.
* Pinocchio's broad phase (coal's dynamic AABB tree, inflated by each pair's
  safety margin) finds the pairs that might be close; coal's GJK decides them.

What is ours is small:

* The other arm is placed where it was last measured (``set_q``), so a target
  is refused if it would hit that arm where it actually is.
* Motions are certified, not sampled (conservative advancement, Schwarzer,
  Saha and Latombe 2004): a configuration-independent bound on how far any
  point of a part moves per radian of each joint becomes a swept-sphere
  inflation of that part's hulls, so one broad-phase query clears a whole
  stretch of the motion. Only stretches the bound cannot cover are split.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..visualization import geometry

HULLS = geometry.ASSETS / "collision_hulls.json"

#: Links bolted to the mount: never checked against it.
FIXED_TO_MOUNT = ("base_link",)
#: A motion is certified once the remaining motion bound is below this [m]:
#: the clearance then holds along it to within this much.
CERTIFY_TOLERANCE_M = 1e-4
#: Thickness given to a flat part (a CAD plate exported as a sheet) [m].
FLAT_THICKNESS_M = 0.002
#: Gripper widths sampled for the finger envelope when the width is unknown [m].
_ENVELOPE_WIDTHS = np.linspace(0.0, geometry.GRIPPER_OPEN_M, 11)
#: Exact GN01 tool parts eligible for the controller's table clearance.
_FINGERTIPS = frozenset(("gripper left finger tip", "gripper right finger tip"))


class MeshCollisionError(RuntimeError):
    pass


# --------------------------------------------------------------------------- hull file

@lru_cache(maxsize=2)
def _library(path: str, revision: tuple) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["bodies"]


def load_library(path: str | Path = HULLS) -> dict:
    """The hull file's bodies; raises when it is missing or malformed."""
    path = Path(path)
    try:
        stat = path.stat()
        return _library(str(path), (stat.st_ino, stat.st_mtime_ns, stat.st_size))
    except (OSError, KeyError, ValueError) as exc:
        raise MeshCollisionError(
            f"collision hulls {path} are unusable ({exc}); build them with scripts/build_collision_hulls.py"
        ) from exc


def _vertices(body: dict) -> list[np.ndarray]:
    return [np.asarray(h["vertices"], dtype=float) for h in body["hulls"]]


def _apply(pose: np.ndarray, v: np.ndarray) -> np.ndarray:
    return v @ pose[:3, :3].T + pose[:3, 3]


def _hull(v: np.ndarray):
    """SciPy's convex hull of ``v``; a flat part (CAD plates come as zero-thickness sheets)
    is given FLAT_THICKNESS_M across its plane, as the mount model did."""
    from scipy.spatial import ConvexHull, QhullError

    v = np.asarray(v, dtype=float)
    try:
        return ConvexHull(v)
    except QhullError:
        normal = np.linalg.svd(v - v.mean(axis=0))[2][-1]
        return ConvexHull(np.vstack([v + normal * FLAT_THICKNESS_M / 2, v - normal * FLAT_THICKNESS_M / 2]))


def _convex(v: np.ndarray):
    """A coal convex from the hull of ``v``.

    The hull is taken with SciPy, not coal's own qhull: in one process with
    SciPy the two qhull builds clash and coal's crashes.
    """
    import coal

    hull = _hull(v)
    used = np.unique(hull.simplices)
    remap = np.full(len(hull.points), -1)
    remap[used] = np.arange(len(used))
    points, triangles = coal.StdVec_Vec3s(), coal.StdVec_Triangle()
    for p in hull.points[used]:
        points.append(p)
    for simplex, normal in zip(hull.simplices, hull.equations[:, :3]):
        a, b, c = remap[simplex]
        # outward winding
        pa, pb, pc = hull.points[simplex]
        if np.dot(np.cross(pb - pa, pc - pa), normal) < 0:
            b, c = c, b
        triangles.append(coal.Triangle(int(a), int(b), int(c)))
    return coal.Convex(points, triangles)


# --------------------------------------------------------------------------- tools

@dataclass(frozen=True)
class Tool:
    """What is bolted to an arm's flange.

    ``gripper_width_m``: the GN01's finger gap, or None for the envelope its
    fingers sweep over their whole travel (when the width is not known).
    ``wrist_camera``: the wrist camera and its bracket.
    """
    gripper: bool = True
    gripper_width_m: float | None = None
    wrist_camera: bool = False


def tool_parts(library: dict, tool: Tool, side: str = "right") -> list[tuple[str, list[np.ndarray]]]:
    """``(name, hull vertex arrays in the flange frame)`` for each part of ``tool`` on ``side``'s
    flange. The wrist camera hulls are the right arm's; another arm's mount is placed by its
    URDF (``geometry.wrist_camera_turn``)."""
    parts = []
    if tool.gripper:
        tree = geometry.driven_tree()
        widths = _ENVELOPE_WIDTHS if tool.gripper_width_m is None else [float(tool.gripper_width_m)]
        poses = [geometry.driven_poses(tree, geometry.gripper_driver_value(tree, w)) for w in widths]
        # The base as the URDF mounts it (turned 180 degrees on this rig), not assumed unturned.
        base = poses[0]["grav_base_link"]
        parts.append(("gripper", [_apply(base, v) for v in _vertices(library["gn01/grav_base_link"])]))
        for name, body in library.items():
            if not name.startswith("gn01/") or name == "gn01/grav_base_link":
                continue
            link = name.split("/", 1)[1]
            # The rigid cable stubs ("gripper cable stub", "flange cable stub") keep their own names.
            label = link.replace("_", " ") if link.endswith("cable_stub") else f"gripper {link.replace('_', ' ')}"
            # One hull over every sampled pose covers the sweep between samples
            # to within the arc's sagitta (< 0.1 mm at these steps).
            parts.append((label, [np.concatenate([_apply(p[link], v) for p in poses]) for v in _vertices(body)]))
    if tool.wrist_camera:
        turn = geometry.wrist_camera_turn(side)
        parts.append(("wrist camera bracket", [_apply(turn, v) for v in _vertices(library["wrist_mount"])]))
        parts.append(("wrist camera", [_apply(turn, v) for v in _vertices(library["wrist_camera"])]))
    return parts


@lru_cache(maxsize=64)
def _tool_halfspaces(path: str, revision: tuple, side: str, tool: Tool) -> tuple:
    """``(name, lower corner, upper corner, plane equations)`` of each hull of ``tool``, flange frame."""
    out = []
    for name, hulls in tool_parts(_library(path, revision), tool, side):
        for v in hulls:
            hull = _hull(v)
            out.append((name, hull.points.min(axis=0), hull.points.max(axis=0), hull.equations))
    return tuple(out)


@lru_cache(maxsize=64)
def _tool_vertices(path: str, revision: tuple, side: str, tool: Tool) -> np.ndarray:
    vertices = np.vstack([v for _, hulls in tool_parts(_library(path, revision), tool, side) for v in hulls])
    vertices.setflags(write=False)
    return vertices


def _hull_file(path: str | Path) -> tuple[str, tuple]:
    path = Path(path)
    try:
        stat = path.stat()
    except OSError as exc:
        raise MeshCollisionError(
            f"collision hulls {path} are unusable ({exc}); build them with scripts/build_collision_hulls.py"
        ) from exc
    return str(path), (stat.st_ino, stat.st_mtime_ns, stat.st_size)


def tool_vertices(tool: Tool, side: str, flange: np.ndarray, *, hulls_path: str | Path = HULLS) -> np.ndarray:
    """Every hull vertex of ``tool`` with the flange at ``flange``, in the frame ``flange`` is in
    ((N, 3)): the lowest of them is how low the tool reaches."""
    try:
        vertices = _tool_vertices(*_hull_file(hulls_path), side, tool)
    except (KeyError, ValueError) as exc:
        raise MeshCollisionError(f"collision hulls {hulls_path} are unusable ({exc})") from exc
    flange = np.asarray(flange, dtype=float)
    return vertices @ flange[:3, :3].T + flange[:3, 3]


def tool_points(tool: Tool, side: str, flange: np.ndarray, points, *, margin_m: float,
                hulls_path: str | Path = HULLS) -> dict:
    """``{part name: count}`` of ``points`` ((N, 3), the frame ``flange`` is in) within about
    ``margin_m`` of ``tool``'s hulls with the flange at ``flange``. Parts no point comes near
    are left out.

    "Within" is each hull grown by ``margin_m`` along every face normal: exact on the faces,
    up to about 0.7 ``margin_m`` further out at its corners (never less than ``margin_m``).
    """
    try:
        parts = _tool_halfspaces(*_hull_file(hulls_path), side, tool)
    except (KeyError, ValueError) as exc:
        raise MeshCollisionError(f"collision hulls {hulls_path} are unusable ({exc})") from exc
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    flange = np.asarray(flange, dtype=float)
    local = (points - flange[:3, 3]) @ flange[:3, :3]
    margin = float(margin_m)
    counts: dict = {}
    for name, low, high, planes in parts:
        near = local[np.all((local > low - margin) & (local < high + margin), axis=1)]
        if not len(near):
            continue
        inside = int(np.all(near @ planes[:, :3].T + planes[:, 3] <= margin, axis=1).sum())
        if inside:
            counts[name] = counts.get(name, 0) + inside
    return counts


_PARKED = np.array([1.0e3, 1.0e3, 1.0e3])         # where an unused task box waits


def _prefixed(model, prefix: str):
    """A copy of a Pinocchio model with every joint and frame name prefixed (so two arms can share one model)."""
    model = model.copy()
    for i in range(1, model.njoints):
        model.names[i] = prefix + model.names[i]
    for i in range(model.nframes):
        frame = model.frames[i]
        if frame.name != "universe":
            frame.name = prefix + frame.name
            model.frames[i] = frame
    return model


def _box_vertices(size) -> np.ndarray:
    half = np.asarray(size, dtype=float) / 2
    return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half


# --------------------------------------------------------------------------- the rig

class RigCollision:
    """Both arms and the static scene as one Pinocchio model with hull geometry.

    ``arm``: the arm kinematics (``tools.kinematics.ArmKinematics``), the same
    for both arms. ``tools``: ``{side: Tool}``. ``static_camera``: ``(side,
    T_base_camera)`` from the rig calibration, or None. ``boxes``: other real
    objects as ``(name, pose in the mount frame, size)``: the table, the camera
    bracket. ``static_margins``: extra clearance by static object name (the
    static camera's calibrated pose is known only to a few centimetres).
    ``pedestal=False`` leaves the pedestal out (a simulated world without one).
    ``floor_m``: the least clearance kept by every pair except those with a
    ``floor_exempt`` static object (default: the table) and the task boxes,
    whatever ``clearance_m`` is; the static margins still go on top.
    ``fingertip_table_clearance_m`` overrides the base clearance only for
    GN01 fingertip hulls paired with the fixed table. By default it is unset.

    Task objects a program names per call (a tower, a box to place into) go in
    with :meth:`set_boxes`: up to ``task_box_slots`` boxes per arm, held in a
    pool built once, so changing them costs no rebuild. Not thread-safe: one
    rig per thread.
    """

    def __init__(self, arm, *, tools: dict, static_camera=None, boxes=(), clearance_m=0.005,
                 static_margins=None, hulls_path: str | Path = HULLS, sides=("left", "right"),
                 task_box_slots: int = 16, pedestal: bool = True, floor_m: float = 0.0,
                 floor_exempt=("table",), fingertip_table_clearance_m: float | None = None):
        import pinocchio as pin

        from . import rig_model

        self.pin, self.arm = pin, arm
        self.clearance = float(clearance_m)
        if not math.isfinite(self.clearance) or self.clearance <= 0:
            raise MeshCollisionError("clearance_m must be finite and positive")
        if fingertip_table_clearance_m is not None:
            fingertip_table_clearance_m = float(fingertip_table_clearance_m)
            if not math.isfinite(fingertip_table_clearance_m) or fingertip_table_clearance_m <= 0:
                raise MeshCollisionError("fingertip_table_clearance_m must be finite and positive")
        self.fingertip_table_clearance_m = fingertip_table_clearance_m
        self.hulls_path = Path(hulls_path)
        library = load_library(self.hulls_path)
        static_margins = dict(static_margins or {})
        floor = float(floor_m)
        if not math.isfinite(floor) or floor < 0:
            raise MeshCollisionError("floor_m must be finite and not negative")
        floor_exempt = frozenset(map(str, floor_exempt))
        self.last_collision = self.last_collision_details = None

        # ---- kinematics: two copies of the arm's Pinocchio model at their mounts
        self.sides = tuple(sides)
        self.base = {side: rig_model.base_in_mount(side) for side in self.sides}
        self.q_index: dict[str, slice] = {}
        self._link_at: dict[tuple, tuple] = {}     # (side, link) -> (joint id, 4x4 in joint frame)
        movable = [j for j in arm.joints if j.axis is not None]
        model = pin.Model()
        for side in self.sides:
            model = pin.appendModel(model, _prefixed(arm.pin_model, f"{side}."), 0,
                                    pin.SE3(self.base[side][:3, :3], self.base[side][:3, 3]))
        for side in self.sides:
            ids = [model.getJointId(f"{side}.{name}") for name in arm.names]
            starts = [model.idx_qs[j] for j in ids]
            if starts != list(range(starts[0], starts[0] + arm.dof)):
                raise MeshCollisionError(f"the {side} arm's joints are not contiguous in the rig model")
            self.q_index[side] = slice(starts[0], starts[0] + arm.dof)
            for link in (arm.base_link, *(j.child for j in arm.joints)):
                frame = model.frames[model.getFrameId(f"{side}.{link}", pin.FrameType.BODY)]
                self._link_at[(side, link)] = (int(frame.parentJoint), frame.placement.homogeneous.copy())
        self.model, self.data = model, model.createData()
        self.q = np.zeros(model.nq)
        self.measured = {side: False for side in self.sides}

        # ---- geometry
        gm = pin.GeometryModel()
        fingertips = set()
        self._owner, self._link, self._static_name, self._reach_vec = [], [], [], []
        links = [arm.base_link, *(j.child for j in arm.joints)]

        def add(name, side, link, local, vertices, static_name=None):
            if side is None:
                jid, pose = 0, local
            else:
                jid, at = self._link_at[(side, link)]
                pose = at @ local
            index = gm.addGeometryObject(pin.GeometryObject(
                name, jid, pin.SE3(pose[:3, :3], pose[:3, 3]), _convex(vertices)))
            self._owner.append(side)
            self._link.append(link)
            self._static_name.append(static_name)
            # farthest vertex from the link frame origin (for the motion bound)
            self._reach_vec.append(0.0 if side is None else
                                   float(np.linalg.norm(_apply(local, vertices), axis=1).max()))
            return index

        for side in self.sides:
            for link in links:
                for k, v in enumerate(_vertices(library[link]) if link in library else ()):
                    add(f"{side}.{link}#{k}", side, link, np.eye(4), v)
            missing = {j.child for j in movable} - {l for s, l in zip(self._owner, self._link) if s == side}
            if missing:
                raise MeshCollisionError(f"no collision hulls for {sorted(missing)}")
            for name, verts in tool_parts(library, tools.get(side, Tool(gripper=False)), side):
                for k, v in enumerate(verts):
                    index = add(f"{side}.{name}#{k}", side, arm.tip_link, np.eye(4), v)
                    if name in _FINGERTIPS:
                        fingertips.add(index)
        for k, v in enumerate(_vertices(library["pedestal"]) if pedestal else ()):
            add(f"pedestal#{k}", None, None, np.eye(4), v, "pedestal")
        if static_camera is not None:
            side, optical = static_camera
            pose = rig_model.base_in_mount(side) @ np.asarray(optical, dtype=float)
            for k, v in enumerate(_vertices(library["static_camera"])):
                add(f"static camera#{k}", None, None, pose, v, "static camera")
        for name, pose, size in boxes:
            add(f"{name}#0", None, None, np.asarray(pose, dtype=float), _box_vertices(size), str(name))
        # task boxes: a pool per arm, parked far away until set_boxes places them
        import coal

        self._slots: dict[str, list[int]] = {}
        self._slot_spec: dict[int, tuple] = {}             # g -> (name, ignored links) while in use
        for side in self.sides:
            self._slots[side] = []
            for k in range(int(task_box_slots)):
                g = gm.addGeometryObject(pin.GeometryObject(
                    f"{side} task box {k}", 0, pin.SE3(np.eye(3), _PARKED.copy()), coal.Box(0.01, 0.01, 0.01)))
                self._owner.append(None)
                self._link.append(None)
                self._static_name.append(None)
                self._reach_vec.append(0.0)
                self._slots[side].append(g)
        self._slot_side = {g: side for side, gs in self._slots.items() for g in gs}
        self.geom_model = gm

        # ---- pairs: never register what cannot meet
        adjacent = {frozenset((j.parent, j.child)) for j in arm.joints}
        rigid = {}
        for j in arm.joints:
            if j.axis is None:
                rigid[j.child] = rigid.get(j.parent, j.parent)
        flange_links = {arm.tip_link, movable[-1].child, rigid.get(arm.tip_link, arm.tip_link)}

        def never(a, b) -> bool:
            slot = self._slot_side.get(a, self._slot_side.get(b))
            if slot is not None:                    # a task box meets only its own arm's hulls
                other = b if a in self._slot_side else a
                return self._owner[other] != slot
            sa, sb = self._owner[a], self._owner[b]
            if sa is None and sb is None:
                return True
            if (sa is None) != (sb is None):
                link = self._link[b if sa is None else a]
                fixed = self._static_name[a if sa is None else b] == "pedestal"
                return fixed and link in FIXED_TO_MOUNT
            if sa != sb:
                return False
            la, lb = self._link[a], self._link[b]
            ra, rb = rigid.get(la, la), rigid.get(lb, lb)
            if ra == rb or frozenset((ra, rb)) in adjacent or frozenset((la, lb)) in adjacent:
                return True
            on_tool = (la == arm.tip_link, lb == arm.tip_link)
            if all(on_tool):
                return True                         # tool parts bolted together
            if any(on_tool):
                other = lb if on_tool[0] else la
                return other in flange_links        # the tool sits on the last link
            return False

        n = len(gm.geometryObjects)
        for a in range(n):
            for b in range(a + 1, n):
                if not never(a, b):
                    gm.addCollisionPair(pin.CollisionPair(a, b))
        self.geom_data = pin.GeometryData(gm)
        self._pairs = np.array([(p.first, p.second) for p in gm.collisionPairs], dtype=int)
        self._margin = np.full(len(self._pairs), self.clearance)
        for k, (a, b) in enumerate(self._pairs):
            # Task boxes have no static name, even if a caller labels one "table".
            if fingertip_table_clearance_m is not None and (
                (a in fingertips and self._static_name[b] == "table")
                or (b in fingertips and self._static_name[a] == "table")
            ):
                self._margin[k] = fingertip_table_clearance_m
            exempt = any(g in self._slot_side or self._static_name[g] in floor_exempt for g in (a, b))
            if not exempt:
                self._margin[k] = max(self._margin[k], floor)
            for g in (a, b):
                if self._static_name[g] is not None:
                    self._margin[k] += static_margins.get(self._static_name[g], 0.0)
            self.geom_data.collisionRequests[k].security_margin = float(self._margin[k])
        # GeometryData's placements are uninitialised until computed once; the
        # broad phase reads them on every update.
        pin.updateGeometryPlacements(self.model, self.data, gm, self.geom_data, self.q)
        self.manager =pin.BroadPhaseManager_DynamicAABBTreeCollisionManager(
            self.model, self.geom_model, self.geom_data)
        self._pair_owner = np.array([[self._owner[a] if self._owner[a] is not None else "",
                                      self._owner[b] if self._owner[b] is not None else ""]
                                     for a, b in self._pairs], dtype=object)
        self._pair_slot = np.array([a if a in self._slot_side else b if b in self._slot_side else -1
                                    for a, b in self._pairs], dtype=int)
        self._pair_hull_link = np.array([self._link[b if a in self._slot_side else a] or ""
                                         for a, b in self._pairs], dtype=object)
        self._box_mask = self._pair_slot < 0                # task-box pairs start inactive
        self._active = np.ones(len(self._pairs), dtype=bool)
        self._active_for = None
        self._reach = self._reach_table(movable)

    # ------------------------------------------------------------------ build-time tables

    def _reach_table(self, movable) -> np.ndarray:
        """``reach[g, i]``: bound on the distance from joint i of g's arm to any point of hull g.

        Configuration-independent: the joint-to-joint offsets from joint i down
        to the hull's link, plus the hull's farthest vertex from that link's origin.
        """
        chain, offsets = [self.arm.base_link], [0.0]
        for j in self.arm.joints:
            chain.append(j.child)
            offsets.append(float(np.linalg.norm(j.origin[:3, 3])))
        at = {link: k for k, link in enumerate(chain)}
        joints = [at[j.child] for j in movable]
        reach = np.zeros((len(self._owner), len(movable)))
        for g, (side, link) in enumerate(zip(self._owner, self._link)):
            if side is None:
                continue
            k = at[link]
            for i, ji in enumerate(joints):
                if ji <= k:
                    reach[g, i] = sum(offsets[ji + 1:k + 1]) + self._reach_vec[g]
        return reach

    def _activate(self, sides) -> None:
        """Check only pairs involving an arm in ``sides`` (and task boxes in use)."""
        key = frozenset(sides)
        if key == self._active_for:
            return
        names = list(key)
        want = (np.isin(self._pair_owner[:, 0], names) | np.isin(self._pair_owner[:, 1], names)) & self._box_mask
        for k in np.flatnonzero(want != self._active):
            self.geom_data.activateCollisionPair(int(k)) if want[k] else self.geom_data.deactivateCollisionPair(int(k))
        self._active = want
        self._active_for = key
        self.manager.update(self.geom_data)

    def set_boxes(self, side: str, boxes, clearance_m: float | None = None) -> None:
        """Replace ``side``'s task boxes. Each: ``{"pose": 4x4 box centre in that arm's
        base frame, "size": [x, y, z] full extents, "name": optional, "ignore_links":
        optional links never checked against it}``. Checked against ``side``'s
        hulls only, keeping ``clearance_m`` (default: the rig's clearance)."""
        pin = self.pin
        boxes = list(boxes or ())
        slots = self._slots[side]
        if len(boxes) > len(slots):
            raise MeshCollisionError(f"{len(boxes)} task boxes for the {side} arm; at most {len(slots)}")
        clearance = self.clearance if clearance_m is None else float(clearance_m)
        if not math.isfinite(clearance) or clearance <= 0:
            raise MeshCollisionError("clearance_m must be finite and positive")
        objects = self.geom_model.geometryObjects
        for k, g in enumerate(slots):
            if k < len(boxes):
                spec = boxes[k]
                pose = self.base[side] @ np.asarray(spec["pose"], dtype=float).reshape(4, 4)
                size = np.asarray(spec["size"], dtype=float).reshape(3)
                if not (np.isfinite(pose).all() and np.isfinite(size).all() and np.all(size > 0)):
                    raise MeshCollisionError(f"task box {k} for the {side} arm is malformed")
                objects[g].placement = pin.SE3(pose[:3, :3], pose[:3, 3])
                objects[g].geometry.halfSide = size / 2
                self._slot_spec[g] = (str(spec.get("name") or f"task box {k}"),
                                      frozenset(map(str, spec.get("ignore_links") or ())))
            else:
                objects[g].placement = pin.SE3(np.eye(3), _PARKED.copy())
                objects[g].geometry.halfSide = np.full(3, 0.005)
                self._slot_spec.pop(g, None)
            objects[g].geometry.computeLocalAABB()
        for k in np.flatnonzero(np.isin(self._pair_slot, slots)):
            g = int(self._pair_slot[k])
            spec = self._slot_spec.get(g)
            self._box_mask[k] = spec is not None and self._pair_hull_link[k] not in spec[1]
            self._margin[k] = clearance
            self.geom_data.collisionRequests[int(k)].security_margin = clearance
        self._active_for = None
        self.manager.update(True)

    # ------------------------------------------------------------------ state

    def set_q(self, side: str, q) -> None:
        """Where ``side`` is (its measured joint positions); None if unknown."""
        if q is None:
            self.measured[side] = False
            return
        self.q[self.q_index[side]] = np.asarray(q, dtype=float)
        self.measured[side] = True

    def _vector(self, qs: dict) -> np.ndarray:
        q = self.q.copy()
        for side in self.sides:
            if side in qs:
                q[self.q_index[side]] = np.asarray(qs[side], dtype=float)
            elif not self.measured[side]:
                raise MeshCollisionError(f"no measured joint positions for the {side} arm")
        return q

    # ------------------------------------------------------------------ queries

    def _collide(self, q) -> int | None:
        """Index of a pair within its margin at ``q`` (None if clear)."""
        pin = self.pin
        pin.updateGeometryPlacements(self.model, self.data, self.geom_model, self.geom_data, q)
        self.manager.update(False)
        callback = pin.CollisionCallBackDefault(self.geom_model, self.geom_data, True)
        if not pin.computeCollisions(self.manager, callback):
            return None
        return int(callback.collisionPairIndex)

    def _report(self, k: int, qs: dict, **extra) -> bool:
        a, b = (int(g) for g in self._pairs[k])
        dist = self.pin.computeDistance(self.geom_model, self.geom_data, int(k))
        names = [self._slot_spec[g][0] if g in self._slot_spec
                 else self.geom_model.geometryObjects[g].name.split("#")[0] for g in (a, b)]
        self.last_collision = " / ".join(names)
        self.last_collision_details = {
            "bodies": names, "distance_m": float(dist.min_distance), "clearance_m": float(self._margin[k]),
            "point_a_mount": np.asarray(dist.getNearestPoint1()).tolist(),
            "point_b_mount": np.asarray(dist.getNearestPoint2()).tolist(),
            "q": {s: np.asarray(v).tolist() for s, v in qs.items()}, **extra,
        }
        return False

    def check(self, qs: dict) -> bool:
        """Whether the arms in ``qs`` (``{side: q}``) are clear; the rest stay where measured."""
        self.last_collision = self.last_collision_details = None
        self._activate(qs.keys())
        q = self._vector(qs)
        k = self._collide(q)
        return True if k is None else self._report(k, qs)

    def motion_clear(self, start: dict, goal: dict) -> bool:
        """Whether the straight joint-space motion ``start -> goal`` keeps the clearance.

        The arms in ``goal`` move; the others stay where measured. The whole
        motion is certified by conservative advancement, end points included.
        """
        self.last_collision = self.last_collision_details = None
        sides = list(goal)
        self._activate(sides)
        q0 = self._vector(start)
        dq = self._vector(goal) - q0
        # bound[g]: how far any point of hull g can move over the whole motion
        bound = np.zeros(len(self._owner))
        for g, side in enumerate(self._owner):
            if side in goal:
                bound[g] = float(self._reach[g] @ np.abs(dq[self.q_index[side]]))
        moving = [int(g) for g in np.flatnonzero(bound > 0)]
        objects = self.geom_model.geometryObjects
        stack = [(0.0, 1.0)]
        try:
            while stack:
                a, b = stack.pop()
                m, h = (a + b) / 2, (b - a) / 2
                q = q0 + m * dq
                slack = bound * h
                coarse = slack.max(initial=0.0) > CERTIFY_TOLERANCE_M
                if coarse:
                    for g in moving:
                        objects[g].geometry.setSweptSphereRadius(float(slack[g]))
                        objects[g].geometry.computeLocalAABB()
                    self.manager.update(True)
                if self._collide(q) is None:
                    continue
                if coarse:
                    self._inflate(moving, 0.0)
                    self.manager.update(True)
                    if self._collide(q) is None:
                        stack.extend(((m, b), (a, m)))
                        continue
                k = self._collide(q)
                qs = {s: q[self.q_index[s]] for s in sides}
                return self._report(k, qs, path_fraction=m)
            return True
        finally:
            self._inflate(moving, 0.0)
            self.manager.update(True)

    def _inflate(self, indices, radius) -> None:
        objects = self.geom_model.geometryObjects
        for g in indices:
            objects[g].geometry.setSweptSphereRadius(radius)
            objects[g].geometry.computeLocalAABB()

    @property
    def coverage(self) -> dict:
        names = {n for n in self._static_name if n}
        names |= {spec[0] for spec in self._slot_spec.values()}
        result = {
            "geometry": "convex hulls of the meshes (Pinocchio + coal)", "hull_file": str(self.hulls_path),
            "hulls": len(self._owner) - len(self._slot_side), "pairs": int(self._active.sum()),
            "static": sorted(names), "task_boxes": len(self._slot_spec),
            "arms": list(self.sides), "clearance_m": self.clearance,
            "motions": "certified (conservative advancement)", "keep_out_volumes": 0,
        }
        if self.fingertip_table_clearance_m is not None:
            result["fingertip_table_clearance_m"] = self.fingertip_table_clearance_m
        return result


class ArmCollisionWorld:
    """One arm's view of a :class:`RigCollision`, with ``CollisionWorld``'s interface.

    ``valid(q)`` checks ``side`` at ``q`` against itself, the other arm where it
    was last measured, and the static scene. Points in the details are in
    ``side``'s base frame, as ``CollisionWorld`` gives them.
    """

    def __init__(self, rig: RigCollision, side: str, *, boxes=None, clearance_m: float | None = None):
        """``boxes``: task boxes in ``side``'s base frame (see :meth:`RigCollision.set_boxes`);
        they replace that arm's previous set on the shared rig."""
        self.rig, self.side, self.model = rig, side, rig.arm
        if boxes is not None:
            rig.set_boxes(side, boxes, clearance_m)
        self.clearance = rig.clearance
        self.last_collision = self.last_collision_details = None
        self._to_base = np.linalg.inv(rig.base[side])

    def _result(self, ok: bool) -> bool:
        self.last_collision = None if ok else self.rig.last_collision
        details = None
        if not ok and self.rig.last_collision_details is not None:
            details = dict(self.rig.last_collision_details)
            for key in ("point_a", "point_b"):
                p = details.pop(f"{key}_mount", None)
                if p is not None:
                    details[f"{key}_base"] = _apply(self._to_base, np.asarray(p)).tolist()
            details["q"] = details.get("q", {}).get(self.side)
        self.last_collision_details = details
        return ok

    def valid(self, q) -> bool:
        from .kinematics import KinematicsError

        try:
            q = self.model.validate_q(q, bounded=True)
        except KinematicsError:
            self.last_collision, self.last_collision_details = "joint limits", None
            return False
        return self._result(self.rig.check({self.side: q}))

    def motion_clear(self, start, goal) -> bool:
        return self._result(self.rig.motion_clear({self.side: start}, {self.side: goal}))

    @property
    def coverage(self):
        return {**self.rig.coverage, "self_collision": True, "side": self.side}

    def close(self):
        pass


# --------------------------------------------------------------------------- the rig from its calibration

def rig_for_scene(arm, scene: dict, *, sides, clearance_m: float, gripper_sides=None,
                  mount: bool = True, task_box_slots: int = 16, floor_m: float = 0.0,
                  fingertip_table_clearance_m: float | None = None) -> RigCollision:
    """The rig's collision scene from its calibration: the one builder for every user
    (the control service's workspace gate, and programs' planning).

    ``scene``: ``{"side": the frame the calibration is written in, "table": [(pose,
    size)], "T_base_camera": the static camera's optical pose, "wrist_camera_sides":
    [side]}``, as ``workspace_gate.load_scene`` gives it. ``gripper_sides``: arms
    carrying the GN01 (default: all of ``sides``). ``mount=False`` leaves out the
    pedestal, the static camera and its bracket: for a simulated world that has
    none of them. ``floor_m``: the least clearance from everything but the table
    and task boxes (see :class:`RigCollision`); the planner keeps one, the gate none.
    """
    from . import rig_model

    side = scene["side"]
    to_mount = rig_model.base_in_mount(side)
    boxes = [("table", to_mount @ np.asarray(pose, dtype=float), size) for pose, size in scene["table"]]
    static_camera = None
    if mount:
        pedestal = [b for b in rig_model.mount_boxes() if b[1] == "pedestal"]
        top = max(p[2, 3] + np.abs(p[2, :3]) @ s / 2 for _, _, p, s in pedestal)
        boxes += [(name, pose, size) for name, _part, pose, size
                  in rig_model.camera_boxes(side, scene["T_base_camera"], top)
                  if name == "static_camera_stand"]           # its bracket: in no CAD
        static_camera = (side, scene["T_base_camera"])
    grippers = set(sides if gripper_sides is None else gripper_sides)
    wrist = set(scene.get("wrist_camera_sides") or ())
    tools = {s: Tool(gripper=s in grippers, wrist_camera=s in wrist) for s in sides}
    return RigCollision(
        arm, tools=tools, static_camera=static_camera, boxes=boxes, clearance_m=clearance_m,
        sides=tuple(sides), task_box_slots=task_box_slots, pedestal=mount, floor_m=floor_m,
        fingertip_table_clearance_m=fingertip_table_clearance_m,
        # The static camera's calibrated pose is known to a few centimetres.
        static_margins={"static camera": rig_model.CAMERA_PAD_M})
