"""Backend-neutral Rizon/FACTR kinematics and rig placement.

The constants and FK match the established Rerun scene, but this module imports
no viewer SDK.  A backend receives link-local meshes and relative transforms and
owns only their presentation.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "dashboard" / "assets" / "robot"
URDF_PATH = ASSETS / "urdf" / "Rizon4s.urdf"
PEDESTAL_GLB = ASSETS / "pedestal.glb"
GRAV_GRIPPER_STL = ASSETS / "meshes" / "GRAV" / "Grav-PVT-50mm.stl"
# The follower gripper with its finger linkage, driven by one joint: the gap
# between the finger pads in metres.
GRIPPER_URDF = ASSETS / "urdf" / "grav_gn01.urdf"
GRIPPER_WIDTH_JOINT = "finger_width_joint"
GRIPPER_OPEN_M = 0.100
# Fixed bodies drawn from their own URDFs: the static camera, hung from its left
# eye's optical frame, and the wrist camera with its mount, hung from a flange.
STATIC_CAMERA_URDF = ASSETS / "urdf" / "static_camera.urdf"
WRIST_CAMERA_URDF = ASSETS / "urdf" / "wrist_camera.urdf"
#: Each arm's wrist camera and mount. The left arm carries the same mount turned half a turn.
WRIST_CAMERA_URDFS = {"right": WRIST_CAMERA_URDF, "left": ASSETS / "urdf" / "wrist_camera_left.urdf"}

PED_QUAT_XYZW = (math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4))
PED_TRANSLATION = (0.8881, -0.3835, -0.6457)
MOUNT_SEP_M = 0.4447
MOUNT_TILT_RAD = math.pi / 4
MOUNT_YAW_RAD = math.pi / 2
FACTR_BASE_YAW_RAD = math.pi
FACTR_LIVE_DISPLAY_SCALE = 2.0


def quat_from_rpy(roll: float, pitch: float, yaw: float):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def rot_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def rpy_from_rot(rot: np.ndarray):
    pitch = math.atan2(-float(rot[2, 0]), math.hypot(rot[0, 0], rot[1, 0]))
    if abs(math.cos(pitch)) > 1e-9:
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        roll, yaw = math.atan2(-float(rot[1, 2]), float(rot[1, 1])), 0.0
    return roll, pitch, yaw


def quat_from_axis_angle(axis, angle: float):
    a = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(a)
    if norm < 1e-9 or abs(angle) < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    a /= norm
    s = math.sin(angle / 2)
    return (a[0] * s, a[1] * s, a[2] * s, math.cos(angle / 2))


def quat_mul(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def rot_from_axis_angle(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(a)
    if norm < 1e-9 or abs(angle) < 1e-12:
        return np.eye(3)
    a /= norm
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def xyzw_to_wxyz(q):
    return (float(q[3]), float(q[0]), float(q[1]), float(q[2]))


def wxyz_from_rot(rot: np.ndarray):
    """Stable rotation-matrix to Viser ``(w,x,y,z)`` quaternion."""
    m = np.asarray(rot, dtype=float)
    tr = float(np.trace(m))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return (0.25 * s, (m[2, 1] - m[1, 2]) / s,
                (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    i = int(np.argmax(np.diag(m)))
    if i == 0:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return ((m[2, 1] - m[1, 2]) / s, 0.25 * s,
                (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    if i == 1:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        return ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s,
                0.25 * s, (m[1, 2] + m[2, 1]) / s)
    s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    return ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s,
            (m[1, 2] + m[2, 1]) / s, 0.25 * s)


def _mount(sep_sign: float, tilt: float) -> dict:
    tilt_q = quat_from_axis_angle((0.0, 1.0, 0.0), tilt)
    yaw_q = quat_from_axis_angle((0.0, 0.0, 1.0), MOUNT_YAW_RAD)
    return {
        "translation": (sep_sign * MOUNT_SEP_M / 2, 0.0, 0.0),
        "quat_xyzw": quat_mul(tilt_q, yaw_q),
        "rot": rot_from_axis_angle((0.0, 1.0, 0.0), tilt)
        @ rot_from_axis_angle((0.0, 0.0, 1.0), MOUNT_YAW_RAD),
    }


MOUNTS = {
    "left": _mount(-1.0, -MOUNT_TILT_RAD),
    "right": _mount(1.0, MOUNT_TILT_RAD),
}


def factr_mount(side: str) -> dict:
    mount = MOUNTS[side]
    correction_q = quat_from_axis_angle((0.0, 0.0, 1.0), FACTR_BASE_YAW_RAD)
    correction_r = rot_from_axis_angle((0.0, 0.0, 1.0), FACTR_BASE_YAW_RAD)
    return {
        "translation": mount["translation"],
        "quat_xyzw": quat_mul(mount["quat_xyzw"], correction_q),
        "rot": np.asarray(mount["rot"]) @ correction_r,
    }


@dataclass(frozen=True)
class Visual:
    name: str
    mesh: Path
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    scale: tuple[float, float, float]


@dataclass(frozen=True)
class Link:
    name: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    child_offset: tuple[float, float, float] | None
    visuals: tuple[Visual, ...] = ()


def _parse_visuals(root: ET.Element, urdf_path: Path):
    out = {}
    for link_el in root.findall("link"):
        visuals = []
        for i, visual in enumerate(link_el.findall("visual")):
            mesh = visual.find("geometry/mesh")
            if mesh is None or not mesh.get("filename"):
                continue
            origin = visual.find("origin")
            xyz = (
                tuple(float(x) for x in origin.get("xyz", "0 0 0").split())
                if origin is not None else (0.0, 0.0, 0.0)
            )
            rpy = (
                tuple(float(x) for x in origin.get("rpy", "0 0 0").split())
                if origin is not None else (0.0, 0.0, 0.0)
            )
            scale = tuple(float(x) for x in mesh.get("scale", "1 1 1").split())
            visuals.append(Visual(
                visual.get("name") or f"visual_{i}",
                (urdf_path.parent / mesh.get("filename")).resolve(),
                xyz, rpy, scale,
            ))
        out[link_el.get("name")] = tuple(visuals)
    return out


@lru_cache(maxsize=8)
def parse_chain(urdf_path: Path = URDF_PATH, root_link: str = "base_link") -> tuple[Link, ...]:
    root = ET.parse(urdf_path).getroot()
    by_parent = {}
    for joint in root.findall("joint"):
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        origin = joint.find("origin")
        xyz = (
            tuple(float(v) for v in origin.get("xyz", "0 0 0").split())
            if origin is not None else (0.0, 0.0, 0.0)
        )
        rpy = (
            tuple(float(v) for v in origin.get("rpy", "0 0 0").split())
            if origin is not None else (0.0, 0.0, 0.0)
        )
        axis_el = joint.find("axis")
        axis = (
            tuple(float(v) for v in axis_el.get("xyz").split())
            if axis_el is not None else (0.0, 0.0, 1.0)
        )
        by_parent[parent] = (child, xyz, rpy, axis)
    sequence = []
    current = root_link
    while current in by_parent:
        child, xyz, rpy, axis = by_parent[current]
        sequence.append(Link(child, xyz, rpy, axis, None))
        current = child
    visuals = _parse_visuals(root, urdf_path)
    links = [Link(root_link, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), None), *sequence]
    return tuple(
        replace(
            link,
            child_offset=links[i + 1].xyz if i + 1 < len(links) else None,
            visuals=visuals.get(link.name, ()),
        )
        for i, link in enumerate(links)
    )


@lru_cache(maxsize=8)
def fixed_visuals(urdf_path: Path) -> tuple[tuple[Visual, np.ndarray], ...]:
    """Every mesh of a URDF with only fixed joints, as ``(visual, pose in the root link)``.

    The pose is 4x4 and already includes the visual's own origin. Raises
    ``ValueError`` for a joint that moves or a tree without a single root.
    """
    root = ET.parse(urdf_path).getroot()

    def origin(element) -> np.ndarray:
        found = element.find("origin")
        pose = np.eye(4)
        if found is not None:
            pose[:3, :3] = rot_from_rpy(*(float(v) for v in found.get("rpy", "0 0 0").split()))
            pose[:3, 3] = [float(v) for v in found.get("xyz", "0 0 0").split()]
        return pose

    children: dict[str, list[tuple[str, np.ndarray]]] = {}
    has_parent = set()
    for joint in root.findall("joint"):
        if joint.get("type") != "fixed":
            raise ValueError(f"{urdf_path.name}: joint {joint.get('name')!r} is not fixed")
        parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
        children.setdefault(parent, []).append((child, origin(joint)))
        has_parent.add(child)
    roots = [link.get("name") for link in root.findall("link") if link.get("name") not in has_parent]
    if len(roots) != 1:
        raise ValueError(f"{urdf_path.name}: expected one root link, found {roots}")
    visuals = _parse_visuals(root, urdf_path)
    out, queue = [], [(roots[0], np.eye(4))]
    while queue:
        name, pose = queue.pop()
        for visual in visuals.get(name, ()):
            local = np.eye(4)
            local[:3, :3], local[:3, 3] = rot_from_rpy(*visual.rpy), visual.xyz
            out.append((visual, pose @ local))
        queue.extend((child, pose @ joint_pose) for child, joint_pose in children.get(name, ()))
    return tuple(out)


@dataclass(frozen=True)
class DrivenLink:
    """One link of a mechanism driven by a single joint value ``w``.

    Its joint turns ``clip(gain * w + offset, lower, upper)`` about ``axis``
    (``gain`` 0 for a fixed joint), after the fixed ``xyz``/``rpy`` from ``parent``.
    """

    name: str
    parent: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    gain: float
    offset: float
    lower: float
    upper: float
    visuals: tuple[Visual, ...] = ()

    def angle(self, value: float) -> float:
        return float(min(max(self.gain * float(value) + self.offset, self.lower), self.upper))


@lru_cache(maxsize=8)
def driven_tree(urdf_path: Path = GRIPPER_URDF, driver: str = GRIPPER_WIDTH_JOINT) -> tuple[DrivenLink, ...]:
    """A URDF whose moving joints all mimic ``driver``, as links in parent-first order.

    The root link is left out (its frame is the caller's), and so is the
    driver's own child, which is a placeholder. Raises ``ValueError`` for a
    moving joint that does not lead back to ``driver`` through ``<mimic>``.
    """
    root = ET.parse(urdf_path).getroot()
    joints = {joint.get("name"): joint for joint in root.findall("joint")}
    if driver not in joints:
        raise ValueError(f"{urdf_path.name}: no joint {driver!r}")

    def law(name: str, seen=()) -> tuple[float, float]:
        """``(gain, offset)`` of joint ``name`` in terms of the driver's value."""
        if name == driver:
            return 1.0, 0.0
        mimic = joints[name].find("mimic")
        if mimic is None or mimic.get("joint") not in joints or name in seen:
            raise ValueError(f"{urdf_path.name}: joint {name!r} does not mimic {driver!r}")
        gain, offset = law(mimic.get("joint"), (*seen, name))
        multiplier = float(mimic.get("multiplier", "1"))
        return multiplier * gain, multiplier * offset + float(mimic.get("offset", "0"))

    visuals = _parse_visuals(root, urdf_path)
    children: dict[str, list[DrivenLink]] = {}
    has_parent = set()
    for name, joint in joints.items():
        parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
        has_parent.add(child)
        if name == driver:
            continue
        origin = joint.find("origin")
        xyz = tuple(float(v) for v in origin.get("xyz", "0 0 0").split()) if origin is not None else (0.0,) * 3
        rpy = tuple(float(v) for v in origin.get("rpy", "0 0 0").split()) if origin is not None else (0.0,) * 3
        axis_el = joint.find("axis")
        axis = tuple(float(v) for v in axis_el.get("xyz").split()) if axis_el is not None else (0.0, 0.0, 1.0)
        if joint.get("type") == "fixed":
            gain = offset = lower = upper = 0.0
        else:
            gain, offset = law(name)
            limit = joint.find("limit")
            lower = float(limit.get("lower")) if limit is not None else -math.inf
            upper = float(limit.get("upper")) if limit is not None else math.inf
        children.setdefault(parent, []).append(DrivenLink(
            child, parent, xyz, rpy, axis, gain, offset, lower, upper, visuals.get(child, ())))
    roots = [link.get("name") for link in root.findall("link") if link.get("name") not in has_parent]
    if len(roots) != 1:
        raise ValueError(f"{urdf_path.name}: expected one root link, found {roots}")
    out, queue = [], list(children.get(roots[0], ()))
    while queue:
        link = queue.pop(0)
        out.append(link)
        queue.extend(children.get(link.name, ()))
    return tuple(out)


def driven_poses(tree: tuple[DrivenLink, ...], value: float) -> dict[str, np.ndarray]:
    """4x4 pose of every link of ``tree`` in the root link's frame at driver value ``value``."""
    poses: dict[str, np.ndarray] = {}
    for link in tree:
        local = np.eye(4)
        local[:3, :3] = rot_from_rpy(*link.rpy) @ rot_from_axis_angle(link.axis, link.angle(value))
        local[:3, 3] = link.xyz
        poses[link.name] = poses.get(link.parent, np.eye(4)) @ local
    return poses


def gripper_driver_value(tree: tuple[DrivenLink, ...], width_m: float,
                         pads=("left_finger_tcp", "right_finger_tcp")) -> float:
    """The driver value at which the model's finger pads are ``width_m`` apart.

    The vendor's mimic law is a straight line through a linkage that is not:
    fed the measured width directly, the pads are up to 4 mm too far apart in
    mid-travel. Solving for the pad gap keeps the drawn fingers at the measured
    width over the whole range. The width is clamped to what the model can do.
    """
    def gap(value: float) -> float:
        poses = driven_poses(tree, value)
        return float(np.linalg.norm(poses[pads[1]][:3, 3] - poses[pads[0]][:3, 3]))

    lo, hi = 0.0, GRIPPER_OPEN_M
    target = min(max(float(width_m), gap(lo)), gap(hi))
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if gap(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def localize_factr_base_meshes(chain: tuple[Link, ...]) -> tuple[Link, ...]:
    out = []
    translation, rotation = np.zeros(3), np.eye(3)
    for index, link in enumerate(chain):
        if index:
            translation = translation + rotation @ np.asarray(link.xyz)
            rotation = rotation @ rot_from_rpy(*link.rpy)
        localized = []
        for visual in link.visuals:
            explicitly_placed = (
                not np.allclose(visual.xyz, (0.0, 0.0, 0.0))
                or not np.allclose(visual.rpy, (0.0, 0.0, 0.0))
                or not np.allclose(visual.scale, (1.0, 1.0, 1.0))
            )
            if "ros_zup_local" in str(visual.mesh) or explicitly_placed:
                localized.append(visual)
            else:
                inv = rotation.T
                localized.append(replace(
                    visual,
                    xyz=tuple(float(v) for v in (-inv @ translation)),
                    rpy=rpy_from_rot(inv),
                ))
        out.append(replace(link, visuals=tuple(localized)))
    return tuple(out)


def fk_world_eef(side: str, q: np.ndarray, chain: tuple[Link, ...] | None = None) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    mount = MOUNTS[side]
    translation = np.asarray(mount["translation"], dtype=float)
    rotation = np.asarray(mount["rot"], dtype=float)
    joint_index = 0
    for index, link in enumerate(chain or parse_chain()):
        translation = translation + rotation @ np.asarray(link.xyz)
        rotation = rotation @ rot_from_rpy(*link.rpy)
        if index > 0 and joint_index < len(q):
            rotation = rotation @ rot_from_axis_angle(link.axis, float(q[joint_index]))
            joint_index += 1
    return translation


def chain_link_pose(chain: tuple[Link, ...], q, link_name: str) -> np.ndarray:
    """4x4 pose of ``link_name`` in the chain's root frame at joints ``q``.

    The same composition the viewer's arm models draw with (``RobotModel.update``).
    """
    q = np.asarray(q, dtype=float).reshape(-1)
    pose = np.eye(4)
    joint_index = 0
    for index, link in enumerate(chain):
        step = np.eye(4)
        step[:3, 3] = np.asarray(link.xyz, dtype=float)
        step[:3, :3] = rot_from_rpy(*link.rpy)
        if index > 0 and joint_index < q.size:
            step[:3, :3] = step[:3, :3] @ rot_from_axis_angle(link.axis, float(q[joint_index]))
            joint_index += 1
        pose = pose @ step
        if link.name == link_name:
            return pose
    raise KeyError(f"{link_name!r} is not in the chain")


def wrist_camera_urdf(side: str) -> Path:
    """The URDF of the wrist camera and mount on ``side``'s flange."""
    try:
        return WRIST_CAMERA_URDFS[side]
    except KeyError:
        raise ValueError(f"no wrist camera URDF for arm {side!r}") from None


def wrist_camera_turn(side: str) -> np.ndarray:
    """4x4 that takes the right arm's wrist camera and mount (``wrist_camera.urdf``) to
    ``side``'s, both in the flange frame. Identity for the right arm."""
    reference = {v.name: pose for v, pose in fixed_visuals(WRIST_CAMERA_URDF)}
    turns = [pose @ np.linalg.inv(reference[v.name]) for v, pose in fixed_visuals(wrist_camera_urdf(side))]
    if not turns or any(not np.allclose(t, turns[0], atol=1e-9) for t in turns):
        raise ValueError(f"{side}'s wrist camera URDF is not a rigid move of the right arm's")
    return turns[0]


def mount_world_point(side: str, point) -> np.ndarray:
    mount = MOUNTS[side]
    return (
        np.asarray(mount["rot"]) @ np.asarray(point, dtype=float)[:3]
        + np.asarray(mount["translation"])
    )


def arm_world_rot(side: str) -> np.ndarray:
    """Rotation from an arm controller's world frame to the viewer's world.

    The Flexiv controller knows its arm is mounted tilted, so the poses and
    wrenches it reports "in world" (``eef``, ``flange_pose``, ``wrench_world``)
    are in a gravity-aligned frame at the arm's base: the mount's yaw without
    its tilt. That is not the tilted base frame joint-angle FK and the
    calibration files use (``MOUNTS[side]["rot"]``). Checked on the right arm
    against FK on 2026-12-09; the left arm is assumed to be set up the same way.
    """
    if side not in MOUNTS:
        raise KeyError(side)
    return rot_from_axis_angle((0.0, 0.0, 1.0), MOUNT_YAW_RAD)


def arm_world_point(side: str, point) -> np.ndarray:
    """A point the arm controller reports in its world frame, in the viewer's world."""
    return arm_world_rot(side) @ np.asarray(point, dtype=float)[:3] + np.asarray(
        MOUNTS[side]["translation"])


def camera_world_pose(cam) -> tuple[np.ndarray, np.ndarray]:
    anchors = {
        "world": (0.0, 0.0, 0.0),
        "mount_left": MOUNTS["left"]["translation"],
        "mount_right": MOUNTS["right"]["translation"],
    }
    if cam.pose_frame not in anchors:
        raise ValueError(f"camera pose_frame {cam.pose_frame!r}; expected one of {sorted(anchors)}")
    rotation = rot_from_rpy(*cam.pose_rpy)
    translation = np.asarray(anchors[cam.pose_frame]) + np.asarray(cam.pose_xyz)
    return rotation, translation
