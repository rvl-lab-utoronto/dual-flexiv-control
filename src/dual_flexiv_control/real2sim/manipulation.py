"""Short, sensor-seeded Jenga rollouts. No hardware or dataset dependencies."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ..tools.rig_model import base_in_mount
from . import scene

# First-order tracking fit on jenga_reset_eval_jenga_reset #12–31 (right arm).
# Time constants transfer between recording and command rates, unlike FIR tap counts.
TAU_S = np.array([.1445, .1531, .1358, .1267, .1293, .0921, .1228])
WOOD_FRICTION = .10170046  # median from the recorded tower fit f2e288b8a28d1aec
GRIP_SPEED = .20  # full gap, m/s
GRIP_FORCE = 25.  # N


def _xml(parameters, sides, blocks, dt):
    root, world = scene.block_world(WOOD_FRICTION)
    # Keep the fitted tower's friction impedance. Raising it for all contacts
    # to reduce slip at the pads also makes stacked wood drift at rest.
    root.find("option").set("timestep", str(dt))
    # Detect flush wood faces on the first tick instead of waiting for
    # gravity to compress the stack enough to create a penetration.
    root.find("default/geom").set("margin", "1e-6")
    half = np.array(parameters["table"]["size"]) / 2
    world.find("geom").attrib.update(size=scene._numbers(half), pos=f"0 0 {-half[2]}")
    for i, block in enumerate(blocks):
        # Accept the same xyz + wxyz poses that the plant returns, including
        # blocks on edge and tilted pieces resting on a pile.
        if len(block) not in (4, 7) or not np.all(np.isfinite(block)):
            raise ValueError(f"block{i} needs finite xyz and either yaw or a wxyz quaternion")
        x, y, h = block[:3]
        quat = None if len(block) == 4 else np.asarray(block[3:], dtype=float)
        if quat is not None and not np.isclose(np.linalg.norm(quat), 1., atol=1e-5):
            raise ValueError(f"block{i} needs a unit quaternion in wxyz order")
        yaw = block[3] if quat is None else 0.
        if abs(x) > half[0] or abs(y) > half[1] or h < 0:
            raise ValueError(f"block{i} center must be above the calibrated table, in metres")
        scene.add_block(world, f"block{i}", [x, y, h], np.degrees(yaw % (2*np.pi)),
                        parameters["block_size_m"], .12, i, quat=quat)

    for side in sides:
        # Prescribe pose AND velocity of the hand base. Plain mocap boxes have
        # zero surface velocity and cannot carry a block by sliding friction.
        base = ET.SubElement(world, "body", name=side, gravcomp="1")
        ET.SubElement(base, "freejoint", name=side)
        ET.SubElement(base, "inertial", mass="100", diaginertia="1 1 1", pos="0 0 0")
        for sign in (-1, 1):
            pad = ET.SubElement(base, "body", pos=f"{sign * .0045} 0 0", gravcomp="1")
            if side == "right":
                ET.SubElement(pad, "joint", type="slide", name=f"slide{sign}", axis=f"{sign} 0 0",
                              limited="true", range=f"0 {parameters['gripper_max_open_m'] / 2}",
                              damping="35", solreflimit=".005 1")
            ET.SubElement(pad, "geom", name=f"{side}{sign}", size=".0045 .00725 .0175", mass=".12",
                          contype="2", conaffinity="1", friction=".6 .001 .0001",
                          priority="1", solref=".005 1", solimp=".999 .999 .001")
        if side == "right":
            ET.SubElement(ET.SubElement(root, "equality"), "joint", joint1="slide1", joint2="slide-1",
                          solref=".005 1")
    return root


def _model(parameters, sides, blocks, dt):
    return mujoco.MjModel.from_xml_string(ET.tostring(_xml(parameters, sides, blocks, dt), encoding="unicode"))


def _pad_pose(tcp, gap):
    # GN01 linkage in grav_gn01.urdf. At closure the end extends ~9 mm
    # beyond the nominal TCP. Box centers sit 17.5 mm back from that end.
    offset = .142 + np.sqrt(.058**2 - (gap / 2 - .009)**2) - .190 - .0175
    pose = np.empty(7)
    pose[:3] = tcp[:3, 3] + offset * tcp[:3, 2]
    mujoco.mju_mat2Quat(pose[3:], tcp[:3, :3].flatten())
    return pose


def _poses(values):
    x, y, z, w, i, j, k = values.T
    yaw = np.arctan2(2 * (w*k + i*j), 1 - 2 * (j*j + k*k))
    return np.column_stack((x, y, z, yaw)).round(6).tolist()


def _pad_wrench(contact, finger, tcp, local):
    """Environment on pad, in table axes, with the moment taken about the TCP."""
    # MuJoCo reports force on geom 1 from geom 0. The rows of frame are
    # the contact axes expressed in the table frame, including both tangents.
    wrench = (local.reshape(2, 3) @ contact.frame.reshape(3, 3)).ravel()
    if contact.geom[0] == finger:
        wrench *= -1
    moment = np.empty(3)
    mujoco.mju_cross(moment, contact.pos - tcp, wrench[:3])
    wrench[3:] += moment
    return wrench


class Manipulation:
    """One evolving scene in the tabletop frame. Blocks are always independent free bodies."""

    _build = staticmethod(_model)  # a subclass may add cameras or visuals to the same scene

    def __init__(self, parameters, blocks, poses, width, dt):
        self.n = len(blocks)
        self.substeps = int(np.ceil(dt / .0025))
        self.dt = dt / self.substeps
        self.model = self._build(parameters, poses, blocks, self.dt)
        self.data = mujoco.MjData(self.model)
        self.opening = float(parameters["gripper_max_open_m"])
        self.hands = {s: self.data.joint(s) for s in poses}
        self.paths = {s: [t[:3, 3].copy()] for s, t in poses.items()}
        self.fingers = {s: [self.model.geom(f"{s}{i}").id for i in (-1, 1)] for s in poses}
        self._pads = {finger: (side, index) for side, fingers in self.fingers.items()
                      for index, finger in enumerate(fingers)}
        self.slides = [self.data.joint(f"slide{i}") for i in (-1, 1)] if "right" in poses else []
        if self.slides:
            if width is None or not np.isfinite(width) or not -.001 <= width <= self.opening + .001:
                raise ValueError("simulation needs a fresh, valid right gripper width in metres")
            for slide in self.slides:
                slide.qpos[0] = np.clip(width, 0, self.opening) / 2
        self.goal = self.width
        for side, hand in self.hands.items():
            hand.qpos[:] = _pad_pose(poses[side], self.width if side == "right" else 0.)
        self.initial = self.blocks.copy()
        self.peak_shift = np.zeros(self.n)
        self.peak_lift = np.zeros(self.n)
        self.contacts = {}
        self.last_contacts = {}
        self.adjustment = 0.
        mujoco.mj_forward(self.model, self.data)
        self._fit_loaded_grip()
        for c in self.data.contact:
            if c.dist < -.0005:
                names = [self.model.geom(i).name or self.model.body(self.model.geom_bodyid[i]).name
                         for i in c.geom]
                raise ValueError(f"initial overlap of {names} by {-1000*c.dist:.2f} mm; correct blocks")
        self._reset_loads()
        self._contacts()  # mj_forward has already solved the initial contacts.

    def _fit_loaded_grip(self):
        # In reset episode 32 a nominal 50 mm block read 45–46 mm under load.
        # Allow pad compression only for a supplied block between BOTH pads.
        # Keep the initial sensor observation and report the geometry correction.
        if not self.slides:
            return
        contacts = {}
        for c in self.data.contact:
            obj, finger = sorted(map(int, c.geom))
            if 0 < obj <= self.n and finger in self.fingers["right"]:
                contacts.setdefault(obj, set()).add(finger)
        pinched = {obj for obj, ids in contacts.items() if len(ids) == 2}
        if not pinched:
            return
        overlap = max(-c.dist for c in self.data.contact
                      if max(c.geom) in self.fingers["right"] and min(c.geom) in pinched)
        if 0 < 2 * overlap <= min(.005, self.opening - self.goal):
            self.adjustment = 2 * overlap
            for slide in self.slides:
                slide.qpos[0] += overlap
            mujoco.mj_forward(self.model, self.data)

    @property
    def blocks(self):
        return self.data.qpos[:self.n * 7].reshape(-1, 7)

    @property
    def width(self):
        return float(np.clip(sum(j.qpos[0] for j in self.slides), 0, self.opening))

    def _reset_loads(self):
        self.wrenches = {side: np.zeros(6) for side in self.hands}
        self.grip_forces = {side: 0. for side in self.hands}

    def advance(self, poses, grip=None, force=None):
        if grip is not None:
            self.goal = (1 - grip) * self.opening
        limit = min(force or GRIP_FORCE, GRIP_FORCE)
        dt = self.dt * self.substeps
        for side, hand in self.hands.items():
            self.paths[side].append(poses[side][:3, 3].copy())
            target = _pad_pose(poses[side], self.width if side == "right" else 0.)
            hand.qvel[:3] = (target[:3] - hand.qpos[:3]) / dt
            mujoco.mju_subQuat(hand.qvel[3:], target[3:], hand.qpos[3:])
            hand.qvel[3:] /= dt
        self._reset_loads()
        for step in range(self.substeps):
            # The drive stalls under load. Do not attach a block to the TCP
            # or force the measured gap through a grasped object.
            for slide in self.slides:
                delta = np.clip(self.goal / 2 - slide.qpos[0], -GRIP_SPEED / 2 * self.dt,
                                GRIP_SPEED / 2 * self.dt)
                drive = .12 * (delta / self.dt - slide.qvel[0]) / self.dt + 35 * delta / self.dt
                slide.qfrc_applied[0] = np.clip(drive, -limit, limit)
            mujoco.mj_step(self.model, self.data)
            self._contacts(step)
        if np.any(self.data.warning.number) or not np.isfinite(self.data.qpos).all():
            raise RuntimeError("unstable simulation")
        delta = self.blocks[:, :3] - self.initial[:, :3]
        self.peak_shift = np.maximum(self.peak_shift, np.linalg.norm(delta, axis=1))
        self.peak_lift = np.maximum(self.peak_lift, delta[:, 2])

    def _contacts(self, step=None):
        """Average forces and moments over a tick, including substeps without contact."""
        # Table geom 0, then the N block geoms, then finger geoms.
        pairs = self.data.contact.geom
        current = {}
        weight = 1. if step is None else 1. / self.substeps
        loads = {}
        local = np.empty(6)
        for index in np.flatnonzero((pairs > self.n).any(axis=1)):
            obj, finger = sorted(map(int, pairs[index]))
            if obj > self.n:
                continue  # ignore pad-to-pad contacts
            side, pad = self._pads[finger]
            if side not in loads:
                # implicitfast evaluates contacts before each substep advances.
                path = self.paths[side]
                tcp = path[-1] if step is None else path[-2] + step * weight * (path[-1] - path[-2])
                loads[side] = (tcp, [0., 0.])
            tcp, outward = loads[side]
            mujoco.mj_contactForce(self.model, self.data, index, local)
            wrench = _pad_wrench(self.data.contact[index], finger, tcp, local)
            self.wrenches[side] += weight * wrench
            axis = self.data.geom_xmat[finger].reshape(3, 3)[:, 0]
            outward[pad] += (2 * pad - 1) * float(wrench[:3] @ axis)
            name = f"{side}/" + ("table" if obj == 0 else f"block{obj - 1}")
            current.setdefault(name, set()).add(finger)
        for side, (_, outward) in loads.items():
            # Report the common opposing load per finger. A one-pad push
            # loads the wrist, while a balanced pinch can have zero net force.
            self.grip_forces[side] += weight * max(0., min(outward))
        if step is None:
            return  # initial contacts have no elapsed time for the metrics
        for key, fingers in current.items():
            record = self.contacts.setdefault(key, {"first_s": round(self.data.time, 4), "pinch_s": 0.})
            record["last_s"] = round(self.data.time, 4)
            if len(fingers) == 2 and key.startswith("right/block"):
                record["pinch_s"] += self.dt
        self.last_contacts = current

    def metrics(self):
        quat = self.blocks[:, 3:]
        tilt = np.degrees(np.arccos(np.clip(1 - 2 * np.sum(quat[:, 1:3]**2, axis=1), -1, 1)))
        return {
            "initial": _poses(self.initial), "final": _poses(self.blocks),
            "peak_shift_mm": (1000 * self.peak_shift).round(2).tolist(),
            "peak_lift_mm": (1000 * self.peak_lift).round(2).tolist(),
            "final_tilt_deg": tilt.round(1).tolist(),
            "contacts": {k: {**v, "pinch_s": round(v["pinch_s"], 4),
                             "touching_at_end": k in self.last_contacts,
                             "pinched_at_end": v["pinch_s"] > 0 and len(self.last_contacts.get(k, ())) == 2}
                         for k, v in self.contacts.items()},
            "initial_gap_adjustment_mm": round(1000 * self.adjustment, 3),
            "initial_tcp_m": {s: pts[0].round(5).tolist() for s, pts in self.paths.items()},
            "final_gap_m": {s: round(self.width, 5) if s == "right" else 0. for s in self.hands},
            "final_tcp_m": {s: pts[-1].round(5).tolist() for s, pts in self.paths.items()},
        }


class Simulation:
    """Bridge DFC qpos rows to the tabletop and give the next tick simulated proprioception."""

    def __init__(self, rig, observation, held, blocks, *, sensors=None, model_query=None,
                 studio_query=None):
        from ..tools.kinematics import ArmKinematics
        from .dynamics import ArmDynamics, controller_world_from_base

        self.rig = rig
        p = rig.parameters
        self.kin = ArmKinematics()
        self.tool = np.array(p["T_flange_tcp"])
        table = np.array(p["table"]["pose"], dtype=float)
        table[:3, 3] += table[:3, 2] * (p["table"]["size"][2] / 2)
        mount = np.linalg.inv(base_in_mount(p["side"]) @ table)
        self.base = {s: mount @ base_in_mount(s) for s in rig.sides}
        self.q = {s: np.array(observation["observation.state"][rig.q_slices[s]]) for s in rig.sides}
        self.target = {s: np.array(held["q"][s]) for s in rig.sides}
        self.dt = 1 / rig.rate_hz
        self.a = np.exp(-self.dt / TAU_S)
        self.b = (1 - self.a) * TAU_S / self.dt
        self.dq = {s: (self.target[s] - self.q[s]) / TAU_S for s in rig.sides}
        self._sensors = sensors
        self.arms = {
            s: ArmDynamics(s, self.kin, self.tool, self.base[s], self.dt,
                           serial=getattr(rig, "serials", {}).get(s),
                           wrench_frame=getattr(rig, "wrench_frames", {}).get(s, "local"),
                           model_query=model_query, studio_query=studio_query,
                           world_from_base=controller_world_from_base(s))
            for s in rig.sides
        }
        self.world = Manipulation(p, blocks, self._poses(), observation.get("observation.gripper.right"), self.dt)
        self._publish(observation, initial=True)

    def _poses(self):
        self.flange = {s: self.kin.fk(q) for s, q in self.q.items()}
        return {s: self.base[s] @ flange @ self.tool for s, flange in self.flange.items()}

    def query(self, side, request):
        return self.arms[side].query(request)

    def _publish(self, obs, *, initial=False):
        values = {}
        obs["observation.state"] = self.rig.pack_q(self.q)
        for s, arm in self.arms.items():
            # The exact endpoint velocity of the first-order tracker. Estimate
            # acceleration over this tick, with no velocity history at launch.
            dq = (self.target[s] - self.q[s]) / TAU_S
            ddq = (dq - self.dq[s]) / self.dt
            self.dq[s] = dq
            sample = arm.sample(self.q[s], dq, ddq, self.flange[s], self.world.wrenches[s])
            width = self.world.width if s == "right" else 0.
            if initial and s == "right":
                width = float(obs["observation.gripper.right"])  # before the loaded-gap geometry correction
            moving = s == "right" and any(abs(j.qvel[0]) > .0005 for j in self.world.slides)
            force = self.world.grip_forces[s]
            sample["gripper"] = np.array([width, force, float(moving)])
            values.update({f"{s}/{key}": value for key, value in sample.items()})
            obs[f"observation.gripper.{s}"] = width
            obs[f"observation.gripper_force.{s}"] = force
            obs[f"observation.wrench.{s}"] = sample["wrench_world"].copy()
        if self._sensors is not None:
            self._sensors.append(values)

    def advance(self, commands, robot, obs):
        for s, command in commands.items():
            u = command[self.rig.layout.field(s)]
            # Exact first-order lag for a linearly interpolated target.
            self.q[s] = u + self.a * (self.q[s] - self.target[s]) - self.b * (u - self.target[s])
            self.target[s] = u
        grip = commands["right"]["gripper"] if "right" in robot.commanded_grippers else None
        self.world.advance(self._poses(), grip, robot.grip_force_limits.get("right"))
        self._publish(obs)
