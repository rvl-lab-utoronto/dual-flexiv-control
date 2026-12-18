"""Tower-local MuJoCo scene and open loop replay. SI units, x into the tower."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def _numbers(v):
    return " ".join(f"{x:.10g}" for x in v)


def block_name(layer, slot):
    return f"block_{layer}_{slot + 1}"


def tower_file(layers, gap_m=0.0):
    """Identify a scene by both height and slot pitch, keeping old filenames valid."""
    suffix = f"_gap{round(gap_m * 1e6)}um" if gap_m else ""
    return f"tower_{int(layers)}{suffix}.xml"


def block_world(friction):
    """Common tabletop and contact defaults for recorded and live-initialized scenes."""
    root = ET.Element("mujoco", model="dfc_wooden_jenga")
    ET.SubElement(
        root,
        "option",
        timestep="0.0025",
        integrator="implicitfast",
        solver="Newton",
        iterations="12",
        tolerance="1e-8",
        cone="elliptic",
        impratio="5",
    )
    default = ET.SubElement(root, "default")
    ET.SubElement(
        default,
        "geom",
        type="box",
        condim="3",
        solref=".010 1",
        solimp=".95 .99 .001",
        friction=f"{friction} .001 .0001",
    )
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 -.4 1")
    ET.SubElement(
        world,
        "geom",
        name="table",
        pos="0 0 -.025",
        size=".5 .5 .025",
        rgba=".22 .28 .34 1",
        friction=".7 .001 .0001",
    )
    return root, world


def add_block(world, name, pos, yaw_deg, size, mass, color, *, quat=None):
    """Free block, with the same 0.3 mm seam as in the recorded tower replays."""
    orientation = {"euler": f"0 0 {yaw_deg}"} if quat is None else {"quat": _numbers(quat)}
    body = ET.SubElement(world, "body", name=name, pos=_numbers(pos), **orientation)
    ET.SubElement(body, "freejoint")
    length, width, height = size
    return ET.SubElement(
        body, "geom", size=_numbers([length / 2, width / 2 - 0.00015, height / 2]),
        mass=str(mass), rgba=(".82 .58 .35 1", ".92 .71 .48 1", ".77 .50 .29 1")[color % 3],
    )


def build_xml(config, layers, friction, by_slot=None, *, gap_m=0.0):
    """Independent free bodies and a pair of position-driven GN01 finger pairs."""
    _, width, height = config["block_size"]
    pitch = width + gap_m
    thick, span, depth = config["finger_size"]
    root, world = block_world(friction)
    for layer in range(1, layers + 1):
        for slot in (-1, 0, 1):
            transverse = layer % 2 == 1
            x, y = (slot * pitch, 0) if transverse else (0, slot * pitch)
            wood = add_block(world, block_name(layer, slot), [x, y, height * (layer - .5)],
                             90 if transverse else 0, config["block_size"], config["block_mass_kg"], slot + 1)
            key = f"{layers - layer}:{slot}"
            if not transverse and by_slot and key in by_slot:
                wood.set("priority", "1")
                wood.set("friction", f"{by_slot[key]} .001 .0001")
    for side, sign in (("left", -1), ("right", 1)):
        for index in (-1, 1):
            body = ET.SubElement(
                world,
                "body",
                name=f"{side}_{index}",
                mocap="true",
                pos=_numbers([sign * 0.35, index * 0.02, 0.3]),
            )
            ET.SubElement(
                body,
                "geom",
                size=_numbers([depth / 2, thick / 2, span / 2]),
                rgba=".19 .47 .61 1",
                friction=".6 .001 .0001",
            )
    return ET.tostring(root, encoding="unicode")


class Tower:
    """Step a free tower with externally driven fingers. No kinematic block attachments."""

    def __init__(self, xml, config):
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.thick, _, self.depth = config["finger_size"]
        self.dt = self.model.opt.timestep
        mujoco.mj_step(self.model, self.data, nstep=120)

    def set_tip(self, side, tip, opening=0.0):
        """Horizontal approach from -x (left) or +x (right), tip at the finger ends."""
        sign = -1 if side == "left" else 1
        if side not in ("left", "right") or opening < 0:
            raise ValueError("invalid gripper command")
        for index in (-1, 1):
            i = self.model.body(f"{side}_{index}").mocapid[0]
            self.data.mocap_pos[i] = np.asarray(tip) + [
                sign * self.depth / 2,
                index * (self.thick + opening) / 2,
                0,
            ]

    def step(self):
        mujoco.mj_step(self.model, self.data)
        if any(w.number for w in self.data.warning):
            raise RuntimeError("MuJoCo warning during tower replay")


def replay(xml, config, probe):
    sim = Tower(xml, config)
    tip = probe["tip"]
    ticks = np.rint(probe["times"] / sim.dt).astype(int)
    if np.any(np.diff(ticks) <= 0):
        raise ValueError("non-increasing probe times")
    poses = [sim.data.qpos.copy()]
    for a, b, steps in zip(tip, tip[1:], np.diff(ticks)):
        for point in np.linspace(a, b, steps + 1)[1:]:
            sim.set_tip("left", point)
            sim.step()
        poses.append(sim.data.qpos.copy())
    poses = np.array(poses).reshape(len(tip), -1, 7)
    if not np.isfinite(poses).all() or np.max(abs(poses[:, :, :3])) > 2:
        raise ValueError("non-finite or divergent tower replay")
    return poses


def replay_actions(snapshot, name, actions):
    """Drive an initialized episode from counterfactual DFC bimanual qpos targets.

    Only the poker operates in this phase. It remains closed. The other arm is parked.
    The pre-touch servo history, tower frame, and sampling times are fixed.
    """
    import json

    from ..layout import DFCStateActionLayout
    from ..tools.kinematics import ArmKinematics
    from . import servo

    manifest = json.loads((snapshot / "manifest.json").read_text())
    layout = DFCStateActionLayout.bimanual_qpos()
    if name not in {p["name"] for p in manifest["probes"]}:
        raise ValueError("unknown probe")
    with np.load(snapshot / f"{name}.npz") as probe:
        side = str(probe["poker"])
        if actions.shape != (len(probe["times"]), layout.action_dim) or not np.isfinite(actions).all():
            raise ValueError("expected a finite [frames,16] DFC action matrix")
        target = actions[:, layout.primary_slice(side)]
        history = probe["history"]
        q = servo.predict(np.array(manifest["model"]["servo"]), np.vstack([history, target]))[
            len(history) :
        ]
        kin = ArmKinematics()
        tcp = np.array([kin.fk(row, tool=manifest["tool"])[:3, 3] for row in q])
        xyz = (tcp - probe["center_base"]) @ np.array(manifest["mounts"][side])[:3, :3].T
        c, s = np.cos(probe["yaw"]), np.sin(probe["yaw"])
        xyz[:, :2] = (1 if side == "left" else -1) * xyz[:, :2] @ np.array([[c, -s], [s, c]])
        xml = (snapshot / tower_file(probe["layers"], float(probe.get("gap_m", 0.0)))).read_text()
        return replay(xml, manifest["config"], {"times": probe["times"], "tip": xyz - probe["origin"]})
