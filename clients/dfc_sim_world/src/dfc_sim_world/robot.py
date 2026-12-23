"""The rig's two Rizon arms as one MuJoCo file for RoboSimStudio.

Kinematics, masses and meshes come from the same URDFs the dashboard draws
(``Rizon4s.urdf`` and ``grav_gn01.urdf``). The GN01 is a four-bar gripper. Here
each jaw is one slide along the closing direction that carries the fingertip,
which keeps the pad faces parallel as the real linkage does and leaves out the
few millimetres the tips travel along the tool axis as they close.

Only standard library and numpy.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ARM_URDF = Path("urdf") / "Rizon4s.urdf"
SIDES = ("left", "right")
JOINTS = tuple(f"joint{i}" for i in range(1, 8))
#: Half of a fingertip pad, metres: thickness along the closing direction, width, length along the tool.
PAD_HALF = (.0045, .00725, .0175)
#: How far short of the drawing's place the pads end on the rig, metres. By the linkage alone they would end
#: 8 mm beyond the tool centre point when they hold a 50 mm block. On the rig (2026-12-21) a hand closed with
#: its tool centre point 1 mm below the top of a block lying flat met only the block's eased edge (it read
#: 41.5 mm on 49), and the grasps that held all had it 9 mm below the top: the pads end at the tool centre point.
PAD_SHORT = .008
#: Contact faces a pad is divided into, across its width and along the tool.
PAD_GRID = (2, 3)
PAD_FRICTION = .6   # sliding, pad on wood


def pad_reach(half_gap):
    """Where the pad centres sit along the tool axis, measured from the tool centre point, by half the gap.

    The GN01 fingertips swing on a 58 mm parallel linkage (``grav_gn01.urdf``), so they reach further out as
    the hand closes: shut, their ends are about 9 mm beyond the nominal tool centre point, and wide open they
    stop short of it.
    """
    return (.142 + np.sqrt(.058 ** 2 - (np.asarray(half_gap, dtype=float) - .009) ** 2) - .190 - PAD_HALF[2]
            - PAD_SHORT)


def _reach_polynomial(opening: float) -> np.ndarray:
    """``pad_reach`` relative to a shut hand as a quartic in half the gap with no constant term."""
    half = np.linspace(0., opening / 2, 200)
    powers = np.stack([half ** k for k in range(1, 5)], axis=1)
    return np.linalg.lstsq(powers, pad_reach(half) - pad_reach(0.), rcond=None)[0]


def _numbers(values) -> str:
    return " ".join(f"{float(v):.9g}" for v in values)


def _rotation(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _quat(matrix) -> np.ndarray:
    """A rotation matrix as ``w x y z``."""
    m = np.asarray(matrix, dtype=float)
    w = np.sqrt(max(0., 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    if w > 1e-6:
        return np.array([w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)])
    i = int(np.argmax(np.diag(m)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(max(0., 1 + m[i, i] - m[j, j] - m[k, k])) * 2
    q = np.empty(4)
    q[0] = (m[k, j] - m[j, k]) / s
    q[1 + i] = s / 4
    q[1 + j] = (m[j, i] + m[i, j]) / s
    q[1 + k] = (m[k, i] + m[i, k]) / s
    return q


def _origin(element) -> tuple[np.ndarray, np.ndarray]:
    origin = element.find("origin") if element is not None else None
    if origin is None:
        return np.zeros(3), np.eye(3)
    xyz = np.array(origin.get("xyz", "0 0 0").split(), dtype=float)
    return xyz, _rotation(np.array(origin.get("rpy", "0 0 0").split(), dtype=float))


def _pose(element, at) -> None:
    xyz, rotation = at
    element.set("pos", _numbers(xyz))
    element.set("quat", _numbers(_quat(rotation)))


class _Arm:
    """One URDF read once: links, and the joint each hangs on."""

    def __init__(self, path: Path) -> None:
        robot = ET.parse(path).getroot()
        self.links = {link.get("name"): link for link in robot.iter("link")}
        self.joints = {joint.find("child").get("link"): joint for joint in robot.iter("joint")}
        self.children: dict[str, list[str]] = {}
        for child, joint in self.joints.items():
            self.children.setdefault(joint.find("parent").get("link"), []).append(child)
        self.folder = path.parent


def _mesh(asset, arm: _Arm, known: dict, filename: str, scale: str | None) -> str:
    path = (arm.folder / filename).resolve()
    key = (str(path), scale or "")
    if key not in known:
        known[key] = f"mesh{len(known)}"
        mesh = ET.SubElement(asset, "mesh", name=known[key], file=str(path))
        if scale:
            mesh.set("scale", scale)
    return known[key]


def _link(parent, asset, arm: _Arm, known: dict, prefix: str, name: str, color: str) -> ET.Element:
    link, joint = arm.links[name], arm.joints.get(name)
    body = ET.SubElement(parent, "body", name=prefix + name)
    if joint is not None:
        _pose(body, _origin(joint))
        if joint.get("type") == "revolute":
            limit = joint.find("limit")
            ET.SubElement(body, "joint", name=prefix + joint.get("name"), type="hinge",
                          axis=joint.find("axis").get("xyz"), limited="true",
                          range=f"{limit.get('lower')} {limit.get('upper')}",
                          actuatorfrcrange=f"-{limit.get('effort')} {limit.get('effort')}",
                          armature=".1", damping="1")
    # Rizon4s.urdf states mass and inertia directly under the link, with no <inertial> around them.
    inertial = link.find("inertial") if link.find("inertial") is not None else link
    if inertial.find("mass") is not None:
        tensor = inertial.find("inertia")
        full = [tensor.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
        ET.SubElement(body, "inertial", pos=inertial.find("origin").get("xyz"),
                      mass=inertial.find("mass").get("value"), fullinertia=" ".join(full))
    for kind in ("visual", "collision"):
        for shape in link.findall(kind):
            mesh = shape.find("geometry/mesh")
            if mesh is None:
                continue
            geom = ET.SubElement(body, "geom", type="mesh",
                                 mesh=_mesh(asset, arm, known, mesh.get("filename"), mesh.get("scale")))
            _pose(geom, _origin(shape))
            if kind == "visual":
                geom.attrib.update({"class": "visual", "rgba": color})
            else:
                geom.set("class", "collision")
    for child in arm.children.get(name, []):
        _link(body, asset, arm, known, prefix, child, color)
    return body


def _find(body, name):
    return next(b for b in body.iter("body") if b.get("name") == name)


def _hand(flange, prefix: str, tool, opening: float, moving: bool) -> None:
    """Two fingertip pads at the tool centre point, closing along the tool's x axis."""
    tool = np.asarray(tool, dtype=float)
    hand = ET.SubElement(flange, "body", name=prefix + "hand")
    _pose(hand, (tool[:3, 3], tool[:3, :3]))
    # The housing between flange and jaws, as one capsule a little slimmer than the real body.
    ET.SubElement(hand, "geom", {"class": "collision"}, type="capsule", size=".03",
                  fromto=f"0 0 {-tool[2, 3] + .02} 0 0 {-.075}")
    ET.SubElement(hand, "geom", {"class": "visual"}, type="capsule", size=".03", rgba=".2 .2 .22 1",
                  fromto=f"0 0 {-tool[2, 3] + .02} 0 0 {-.075}")
    travel = float(pad_reach(0.) - pad_reach(opening / 2))
    for sign, label in ((-1, "a"), (1, "b")):
        # Each finger slides sideways; its tip rides on it along the tool axis, tied to the sideways travel so
        # the pad follows the arc of the real linkage (see ``mjcf``).
        finger = ET.SubElement(hand, "body", name=f"{prefix}finger_{label}",
                               pos=f"{sign * PAD_HALF[0]} 0 {float(pad_reach(0.))}")
        ET.SubElement(finger, "inertial", pos="0 0 0", mass=".1", diaginertia="2e-5 2e-5 2e-5")
        tip = finger
        if moving:
            ET.SubElement(finger, "joint", name=f"{prefix}finger_{label}", type="slide", axis=f"{sign} 0 0",
                          limited="true", range=f"0 {opening / 2}", damping="35", armature=".05")
            tip = ET.SubElement(finger, "body", name=f"{prefix}tip_{label}")
            ET.SubElement(tip, "inertial", pos="0 0 0", mass=".02", diaginertia="4e-6 4e-6 4e-6")
            ET.SubElement(tip, "joint", name=f"{prefix}reach_{label}", type="slide", axis="0 0 1",
                          limited="true", range=f"{-travel - .002} .002", damping="5", armature=".01")
        # The pad is one flat face, built from a grid of small boxes. Two flat faces pressed together are
        # given a single contact point by this simulator, and it jumps about, so a block held off its middle
        # walks along the pads. Each small box gets its own point, which pins the block as a real pad does.
        across, along = PAD_HALF[1] / PAD_GRID[0], PAD_HALF[2] / PAD_GRID[1]
        for i in range(PAD_GRID[0]):
            for j in range(PAD_GRID[1]):
                ET.SubElement(tip, "geom", {"class": "pad"}, name=f"{prefix}pad_{label}_{i}{j}", type="box",
                              size=_numbers((PAD_HALF[0], across, along)),
                              pos=_numbers((0., (2 * i + 1) * across - PAD_HALF[1], (2 * j + 1) * along - PAD_HALF[2])))
        # The bar that carries the pad, so a jaw is visible and cannot pass through a block from above.
        ET.SubElement(tip, "geom", {"class": "visual"}, type="box", size=f"{PAD_HALF[0]} {PAD_HALF[1]} .03",
                      pos=f"{sign * .002} 0 -.047", rgba=".2 .2 .22 1")


def mjcf(assets, tool, opening: float, jaws=("right",), pad_friction: float = PAD_FRICTION) -> str:
    """Both arms, each on its own base body at the origin. The scene says where each base stands.

    ``assets`` is the dashboard's robot asset folder, ``tool`` the flange-to-tool-centre
    transform of the rig, ``opening`` the widest gap between the pads in metres, and
    ``jaws`` the arms whose hand opens and closes.
    """
    arm = _Arm(Path(assets) / ARM_URDF)
    root = ET.Element("mujoco", model="dual_rizon4s")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    default = ET.SubElement(root, "default")
    ET.SubElement(ET.SubElement(default, "default", {"class": "visual"}), "geom",
                  contype="0", conaffinity="0", group="2", mass="0")
    ET.SubElement(ET.SubElement(default, "default", {"class": "collision"}), "geom",
                  group="3", mass="0", rgba=".5 .5 .5 .3")
    # A rubber pad touches a block over an area, which resists the block turning against it. The pad's boxes
    # touch at points, and the pads end at the tool centre point, so they hold a block lying flat by a band
    # above its middle: with sliding friction alone the block rolls between them and is thrown out as soon
    # as the hand changes speed (every carried block in a trial was, 2026-12-21; the rig's gripper held all
    # of them). Twisting and rolling friction give the points what the area has.
    ET.SubElement(ET.SubElement(default, "default", {"class": "pad"}), "geom",
                  group="3", mass="0", friction=f"{pad_friction:g} .01 .005", condim="6", rgba=".12 .12 .13 1",
                  priority="1", solref=".005 1", solimp=".999 .999 .001")
    asset = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    actuator = ET.SubElement(root, "actuator")
    equality = ET.SubElement(root, "equality")
    known: dict = {}
    for side in SIDES:
        prefix = f"{side}_"
        base = _link(world, asset, arm, known, prefix, "base_link", ".85 .85 .87 1")
        _hand(_find(base, prefix + "flange"), prefix, tool, opening, side in jaws)
        for name in JOINTS:
            ET.SubElement(actuator, "position", name=prefix + name, joint=prefix + name, kp="4000", kv="300")
        if side in jaws:
            for label in ("a", "b"):
                ET.SubElement(actuator, "position", name=f"{prefix}finger_{label}", joint=f"{prefix}finger_{label}",
                              kp="2000", kv="60", forcerange="-25 25")
            ET.SubElement(equality, "joint", joint1=f"{prefix}finger_a", joint2=f"{prefix}finger_b", solref=".005 1")
            reach = _numbers([0., *_reach_polynomial(opening)])
            for label in ("a", "b"):
                ET.SubElement(equality, "joint", joint1=f"{prefix}reach_{label}", joint2=f"{prefix}finger_{label}",
                              polycoef=reach, solref=".004 1")
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")
