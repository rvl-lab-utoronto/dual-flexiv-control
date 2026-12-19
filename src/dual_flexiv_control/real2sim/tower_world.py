"""A simulated Jenga table for hardware-free sessions.

Block and fingertip contact come from :mod:`manipulation`. The static stereo
pair is rendered from the same scene through the rig calibration, so a skill
that measures the table from images sees what its commands did. Arm links are
neither drawn nor collided with. Only the fingertip pads touch the blocks.

A session opts in with ``DFC_SIM_WORLD=<spec.json>`` and ``runtime.sim=true``.
The static camera node then owns the world, and the fake right arm reads its
jaw width from the small state file beside the spec.
"""

import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ENV = "DFC_SIM_WORLD"
#: [commanded grip 0..1, commanded force N, width m, grip force N, moving, steps]
STATE_FIELDS = 6
TABLE_RGBA = (.26, .26, .27, 1.)
WOOD_RGBA = ((.80, .70, .52, 1.), (.84, .74, .55, 1.), (.77, .67, .49, 1.))
PAD_RGBA = (.12, .12, .13, 1.)
# The contact model prescribes each hand's velocity, which is fine for a short
# trial but lets a commanded path drive the fingertips through a stack with
# unbounded force. A session runs arbitrary skills for minutes, so here each
# hand is a light body servoed to the commanded pose with capped force, about
# what a joint-impedance arm applies before its tracking error grows.
HAND_MASS = 2.
HAND_INERTIA = .01
SERVO_HZ = 20.
PUSH_LIMIT_N = 50.
TWIST_LIMIT_NM = 5.
BLOCK_SPEED_LIMIT = 1.


def spec_path():
    path = os.environ.get(ENV)
    return Path(path) if path else None


def load_spec(path=None):
    path = Path(path) if path else spec_path()
    spec = json.loads(path.read_text())
    spec["dir"] = path.parent
    return spec


def open_state(spec, *, create=False):
    """The jaw command and measurement shared by the arm and the world."""
    path = Path(spec["dir"]) / "state.f64"
    if create or not path.exists():
        state = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(STATE_FIELDS,))
        state[:] = [np.nan, np.nan, float(spec.get("width", spec["parameters"]["gripper_max_open_m"])), 0., 0., 0.]
        state.flush()
    return np.load(path, mmap_mode="r+")


def bases(parameters):
    """Each arm base in the tabletop frame, as ``manipulation.Simulation`` derives it."""
    from ..tools.rig_model import base_in_mount

    table = np.array(parameters["table"]["pose"], dtype=float)
    table[:3, 3] += table[:3, 2] * (parameters["table"]["size"][2] / 2)
    mount = np.linalg.inv(base_in_mount(parameters["side"]) @ table)
    return {s: mount @ base_in_mount(s) for s in ("left", "right")}


def site(parameters, x=-.011, y=.529):
    """A point given on the mount's projected axes, as tabletop u and v."""
    from ..tools.rig_model import base_in_mount

    table = np.array(parameters["table"]["pose"], dtype=float)
    table[:3, 3] += table[:3, 2] * (parameters["table"]["size"][2] / 2)
    point = np.linalg.inv(base_in_mount(parameters["side"]) @ table) @ [x, y, 0., 1.]
    return point[:2]


def _scene_class():
    import mujoco

    from . import manipulation

    class Scene(manipulation.Manipulation):
        @staticmethod
        def _build(parameters, sides, blocks, dt):
            root = manipulation._xml(parameters, sides, blocks, dt)
            width, height = parameters["image_size"]
            visual = ET.SubElement(root, "visual")
            ET.SubElement(visual, "global", offwidth=str(width), offheight=str(height))
            ET.SubElement(visual, "headlight", ambient=".55 .55 .55", diffuse=".35 .35 .35", specular="0 0 0")
            ET.SubElement(visual, "map", znear=".05", zfar="20")
            world = root.find("worldbody")
            world.find("light").attrib.update(pos="0 0 1.5", dir="0 0 -1", diffuse=".45 .45 .45",
                                              specular="0 0 0", castshadow="true")
            camera = bases(parameters)[parameters["side"]] @ np.array(parameters["T_base_camera"], dtype=float)
            K = np.array(parameters["K"], dtype=float)
            for view, shift in (("left", 0.), ("right", float(parameters["baseline_m"]))):
                # OpenCV looks along +z with y down. MuJoCo looks along -z with y up.
                ET.SubElement(
                    world, "camera", name=f"static_{view}",
                    pos=" ".join(map(str, camera[:3, 3] + shift * camera[:3, 0])),
                    xyaxes=" ".join(map(str, [*camera[:3, 0], *-camera[:3, 1]])),
                    resolution=f"{width} {height}",
                    sensorsize=f"{width * 1e-5} {height * 1e-5}",  # only its ratio to the focal length matters
                    focalpixel=f"{K[0, 0]} {K[1, 1]}",
                    principalpixel=f"{width / 2 - K[0, 2]} {height / 2 - K[1, 2]}",
                )
            model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
            for side in sides:
                model.body(side).mass = HAND_MASS
                model.body(side).inertia = HAND_INERTIA
            model.geom("table").rgba = TABLE_RGBA
            for i in range(len(blocks)):
                model.geom_rgba[model.body(f"block{i}").geomadr[0]] = WOOD_RGBA[i % 3]
            for side in sides:
                for sign in (-1, 1):
                    model.geom(f"{side}{sign}").rgba = PAD_RGBA
            return model

        def advance(self, poses, grip=None, force=None):
            if grip is not None:
                self.goal = (1 - grip) * self.opening
            limit = min(force or manipulation.GRIP_FORCE, manipulation.GRIP_FORCE)
            dt = self.dt * self.substeps
            omega = 2 * np.pi * SERVO_HZ
            goals = getattr(self, "_goals", None)
            if goals is None:
                goals = self._goals = {side: hand.qpos.copy() for side, hand in self.hands.items()}
            moves = {}
            for side in self.hands:
                self.paths[side].append(poses[side][:3, 3].copy())
                target = manipulation._pad_pose(poses[side], self.width if side == "right" else 0.)
                moves[side] = goals[side], target
                goals[side] = target
            self._reset_loads()
            twist = np.empty(3)
            for step in range(self.substeps):
                for side, hand in self.hands.items():
                    start, target = moves[side]
                    mass = HAND_MASS + .24
                    want = start[:3] + (step + 1) / self.substeps * (target[:3] - start[:3])
                    push = mass * (omega**2 * (want - hand.qpos[:3])
                                   + 2 * omega * ((target[:3] - start[:3]) / dt - hand.qvel[:3]))
                    size = np.linalg.norm(push)
                    if size > PUSH_LIMIT_N:
                        push *= PUSH_LIMIT_N / size
                    # A free joint's angular velocity and torque are in the body's own frame.
                    mujoco.mju_subQuat(twist, target[3:], hand.qpos[3:])
                    torque = HAND_INERTIA * (omega**2 * twist - 2 * omega * hand.qvel[3:])
                    size = np.linalg.norm(torque)
                    if size > TWIST_LIMIT_NM:
                        torque *= TWIST_LIMIT_NM / size
                    hand.qfrc_applied[:3] = push
                    hand.qfrc_applied[3:] = torque
                for slide in self.slides:
                    delta = np.clip(self.goal / 2 - slide.qpos[0], -manipulation.GRIP_SPEED / 2 * self.dt,
                                    manipulation.GRIP_SPEED / 2 * self.dt)
                    drive = .12 * (delta / self.dt - slide.qvel[0]) / self.dt + 35 * delta / self.dt
                    slide.qfrc_applied[0] = np.clip(drive, -limit, limit)
                mujoco.mj_step(self.model, self.data)
                # A block pinched between a 50 N hand and the stack shoots out like a
                # seed and leaves the table; a real one skids a few centimetres.
                speed = self.data.qvel[:self.n * 6].reshape(-1, 6)[:, :3]
                fast = np.linalg.norm(speed, axis=1)
                speed[fast > BLOCK_SPEED_LIMIT] *= (BLOCK_SPEED_LIMIT / fast[fast > BLOCK_SPEED_LIMIT])[:, None]
                self._contacts(step)
            if np.any(self.data.warning.number) or not np.isfinite(self.data.qpos).all():
                raise RuntimeError("unstable simulation")
            delta = self.blocks[:, :3] - self.initial[:, :3]
            self.peak_shift = np.maximum(self.peak_shift, np.linalg.norm(delta, axis=1))
            self.peak_lift = np.maximum(self.peak_lift, delta[:, 2])

    return Scene


class TowerWorld:
    """Nine loose blocks, two fingertip pairs and the static stereo camera."""

    def __init__(self, parameters, blocks, q, width, rate_hz, *, render=True):
        import mujoco

        from ..tools.kinematics import ArmKinematics

        self.parameters = parameters
        self.kin = ArmKinematics()
        self.tool = np.array(parameters["T_flange_tcp"], dtype=float)
        self.bases = bases(parameters)
        self.sides = tuple(q)
        self.scene = _scene_class()(parameters, blocks, self._poses(q), width, 1 / rate_hz)
        self.renderer = None
        if render:
            w, h = parameters["image_size"]
            self.renderer = mujoco.Renderer(self.scene.model, height=h, width=w)
        self._rng = np.random.default_rng(0)

    def _poses(self, q):
        return {s: self.bases[s] @ self.kin.fk(np.asarray(q[s], dtype=float)) @ self.tool for s in q}

    def step(self, q, grip=None, force=None):
        self.scene.advance(self._poses(q), grip, force)

    @property
    def blocks(self):
        return self.scene.blocks.copy()

    def render(self, depth=True):
        frames = {}
        for view in ("left", "right"):
            self.renderer.update_scene(self.scene.data, camera=f"static_{view}")
            rgb = self.renderer.render().astype(np.int16)
            # A little sensor noise keeps flat faces from being perfectly uniform.
            rgb += self._rng.integers(-3, 4, size=rgb.shape, dtype=np.int16)
            frames[view] = np.clip(rgb, 0, 255).astype(np.uint8)
        if depth:
            self.renderer.enable_depth_rendering()
            self.renderer.update_scene(self.scene.data, camera="static_left")
            frames["depth"] = self.renderer.render().astype(np.float32)
            self.renderer.disable_depth_rendering()
        return frames


def tower(parameters, center, yaw=0., layers=3):
    """Poses of a finished tower, bottom layer first."""
    length, width, height = parameters["block_size_m"]
    blocks = []
    for layer in range(layers):
        a = yaw + layer * np.pi / 2
        across = np.array([-np.sin(a), np.cos(a)])
        for slot in (-1, 0, 1):
            u, v = np.asarray(center) + slot * width * across
            blocks.append([u, v, height * (layer + .5), a])
    return blocks


def pile(parameters, seed, center=None):
    """A knocked-over tower near the site, settled. Returns xyz + wxyz per block."""
    import mujoco

    from . import manipulation

    rng = np.random.default_rng(seed)
    center = site(parameters) if center is None else np.asarray(center, dtype=float)
    camera = np.linalg.inv(bases(parameters)[parameters["side"]] @ np.array(parameters["T_base_camera"], dtype=float))
    K = np.array(parameters["K"], dtype=float)
    width, height = parameters["image_size"]
    for _ in range(50):
        start = center + rng.uniform(-.05, .05, size=2)
        blocks = tower(parameters, start, yaw=rng.uniform(0, np.pi))
        world = manipulation.Manipulation(parameters, blocks, {}, None, .01)
        n = world.n
        push = rng.uniform(0, 2 * np.pi)
        speed = rng.uniform(.5, 1.1)
        velocity = world.data.qvel[:6 * n].reshape(n, 6)
        for i in range(3, n):  # the bottom layer stays put, the upper layers are swept off
            direction = push + rng.normal(0, .5)
            scale = speed * rng.uniform(.6, 1.2) * (1 if i >= 6 else .7)
            velocity[i, :2] = scale * np.array([np.cos(direction), np.sin(direction)])
            velocity[i, 3:] = rng.normal(0, 3., size=3)
        for i in range(3):
            velocity[i, :2] = rng.normal(0, .15, size=2)
            velocity[i, 5] = rng.normal(0, 1.)
        try:
            for _ in range(400):
                world.advance({})
        except RuntimeError:
            continue
        final = world.blocks
        still = np.abs(world.data.qvel[:6 * n]).max() < .02
        spread = np.linalg.norm(final[:, :2] - center, axis=1).max()
        pixels = (K @ (camera[:3, :3] @ final[:, :3].T + camera[:3, 3:])).T
        pixels = pixels[:, :2] / pixels[:, 2:]
        seen = ((pixels > [160, 90]) & (pixels < [width - 160, height - 110])).all()
        if still and seen and spread < .22 and (final[:, 2] > .005).all():
            return final.round(6).tolist()
    raise RuntimeError("no settled pile near the site")


def score(parameters, blocks, center=None):
    """How close ground-truth block poses are to the three-layer tower of the task."""
    blocks = np.asarray(blocks, dtype=float)
    length, width, height = parameters["block_size_m"]
    center = site(parameters) if center is None else np.asarray(center, dtype=float)
    w, i, j, k = blocks[:, 3:].T
    yaw = np.arctan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k))
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (i * i + j * j), -1, 1)))
    tilt = np.minimum(tilt, 180 - tilt)  # a block lying on its other broad face is just as flat
    layer = np.rint(blocks[:, 2] / height - .5).astype(int)
    flat = (tilt < 5) & (np.abs(blocks[:, 2] - height * (layer + .5)) < .006)
    report = {"blocks": len(blocks), "flat": int(flat.sum()),
              "per_layer": [int(((layer == n) & flat).sum()) for n in range(3)],
              "max_tilt_deg": round(float(tilt.max()), 1)}
    ok = report["per_layer"] == [3, 3, 3]
    axes, offsets = [], []
    for n in range(3):
        members = blocks[(layer == n) & flat]
        if len(members) != 3:
            continue
        angle = yaw[(layer == n) & flat]
        # A block's long axis has no direction. Average on the doubled angle.
        mean = .5 * np.arctan2(np.sin(2 * angle).mean(), np.cos(2 * angle).mean())
        spread = np.degrees(np.abs((angle - mean + np.pi / 2) % np.pi - np.pi / 2).max())
        across = np.array([-np.sin(mean), np.cos(mean)])
        along = np.array([np.cos(mean), np.sin(mean)])
        gaps = np.diff(np.sort(members[:, :2] @ across))
        stagger = np.ptp(members[:, :2] @ along)
        axes.append(mean)
        offsets.append(members[:, :2].mean(0) - center)
        report[f"layer{n}"] = {"yaw_spread_deg": round(float(spread), 1),
                               "pitch_mm": (1000 * gaps).round(1).tolist(),
                               "end_stagger_mm": round(float(1000 * stagger), 1),
                               "center_offset_mm": (1000 * offsets[-1]).round(1).tolist()}
        ok &= spread < 6 and (np.abs(gaps - width) < .008).all() and stagger < .012
    if len(axes) == 3:
        turns = [float(np.degrees(abs((axes[n + 1] - axes[n] + np.pi / 2) % np.pi - np.pi / 2))) for n in range(2)]
        report["turn_from_right_angle_deg"] = [round(90 - t, 1) for t in turns]
        ok &= all(t > 80 for t in turns) and max(np.linalg.norm(o) for o in offsets) < .03
    report["tower"] = bool(ok)
    return report


class WorldCamera:
    """What the static camera node reads in a simulated session with a world."""

    def __init__(self, cam, spec, runtime_dir, run_id):
        self.cam = cam
        self.spec = spec
        self.runtime_dir = runtime_dir
        self.run_id = run_id
        self.world = None
        self._readers = {}
        self._log = None
        self._logged = 0.

    def _joints(self, side):
        """The arm's newest measured joints, or the last known ones before it publishes."""
        from ..streams.registry import StreamRegistry
        from ..streams.stream import StreamReader

        reader = self._readers.get(side)
        if reader is None:
            entry = StreamRegistry(self.runtime_dir, self.run_id).get(f"{side}/q")
            if entry is None:
                return self._q[side]
            reader = self._readers[side] = StreamReader.attach(entry)
        sample = reader.latest()
        return self._q[side] if sample.n == 0 else np.asarray(sample.newest, dtype=float).reshape(-1)[:7]

    def open(self):
        spec = self.spec
        parameters = spec["parameters"]
        self.state = open_state(spec)
        q = {arm["side"]: np.array(arm["q"], dtype=float) for arm in spec["arms"].values()}
        self._q = q
        self.world = TowerWorld(parameters, spec["blocks"], q, float(self.state[2]), float(self.cam.fps))
        self._depth = np.lib.format.open_memmap(
            Path(spec["dir"]) / "depth.f32", mode="w+", dtype=np.float32,
            shape=tuple(parameters["image_size"][::-1]))
        self._log = (Path(spec["dir"]) / "blocks.jsonl").open("a")

    def read(self):
        for side in self._q:
            self._q[side] = self._joints(side)
        grip, force = self.state[0], self.state[1]
        self.world.step(self._q, None if np.isnan(grip) else float(grip), None if np.isnan(force) else float(force))
        scene = self.world.scene
        moving = any(abs(j.qvel[0]) > .0005 for j in scene.slides)
        self.state[2:6] = [scene.width, scene.grip_forces.get("right", 0.), float(moving), self.state[5] + 1]
        frames = self.world.render()
        self._depth[:] = frames.pop("depth")
        now = time.time()
        if now - self._logged >= 1.:
            self._logged = now
            self._log.write(json.dumps({"t": round(now, 3), "blocks": self.world.blocks.round(5).tolist(),
                                        "width": round(scene.width, 5)}) + "\n")
            self._log.flush()
        return {view: frames[view] for view in self.cam.views if view in frames}

    def close(self):
        for reader in self._readers.values():
            reader.close()
        self._readers = {}
        if self._log is not None:
            self._log.close()
