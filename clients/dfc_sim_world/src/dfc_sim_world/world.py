"""The rig's table in RoboSimStudio: the blocks, both arms and the static stereo camera.

Needs ``robosimstudio``, so it runs under the simulator's own interpreter
(``~/dfc-sim/.venv``) and imports nothing from the DFC platform. The rig side
writes the spec this is built from and talks to the running world through
:mod:`dfc_sim_world.link`.

Poses in and out are in the tabletop frame the rest of DFC uses: origin at the
centre of the table top, metres, a block as ``x y z`` then ``w x y z``. Inside
the simulator the table top stands :data:`TABLE_TOP` above the floor.
"""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path

import numpy as np

from . import robot as rss_robot
from .drive import ARM_ACC, JAW_SPEED, JAW_WAIT_S, Drive

TABLE_TOP = .75
BLOCK_MASS = .12
WOOD_FRICTION = .5
TABLE_FRICTION = .4   # anything on the table top, whatever its own friction. A guess at wood on the rig's
                      # matte top: replayed rollouts come out alike from .3 to 1 (2026-12-27)
# Surface colours under the lights below: a lit top face of a block reads about 225 of 255 in the camera
# and the table about 76, which is what the skills' picture checks were written against.
WOOD = ((.74, .65, .48), (.78, .69, .51), (.71, .62, .45))
TABLE = (.215, .215, .225)
GRIP_FORCE = 25.  # N, each jaw
CONTROL_HZ = 250.
# Physics steps per control step, by the engine the device gives. On a GPU the solver is MuJoCo Warp and
# 500 Hz is enough. On a CPU it is MuJoCo's C library, where at 500 Hz a block leaning on another never
# stops trembling and creeps about a millimetre a second: of 48 dropped piles 16 came to rest, against 44
# at 3 kHz and 21 of 24 on the GPU (measured 2026-12-21, speeds over the last half of 8 s).
SUBSTEPS = {"cuda": 2, "cpu": 12}
# The same physics rates, for a world asked to take its targets at another rate than CONTROL_HZ.
PHYSICS_HZ = {engine: CONTROL_HZ * steps for engine, steps in SUBSTEPS.items()}
FINGER_KP = 2000.
# How the rig's own blocks and gripper differ from a plain box and an exact ruler (measured on the rig
# 2026-12-21). The blocks' edges are eased: a hand that closes within a few millimetres of a block's top
# lands on the eased edge, not on the face, and stops about 40 mm apart on a 49 mm block. And a firm hold
# on the face reads 45 to 46 mm: the reported width runs about 4 mm under the gap at full force.
BLOCK_EDGE = .003
WIDTH_GIVE = .004
# How far each arm joint gives under a load, N m/rad: the rig's own torque over deflection, held still in
# contact (15 rollouts, 2026-12-27; joints 1 to 4 to about 2 %, the wrist's to about 10 %). The damping
# goes with it, so a free arm keeps the lag ``drive`` was fitted with.
ARM_KP = (2000., 2010., 1360., 1445., 540., 505., 565.)
ARM_LAG_S = .075
# What a spec may replace under ``physics``, with the values used without it. A fidelity check
# (``dual_flexiv_control.real2sim.fidelity``) builds a world that is wrong on purpose with these, to see
# that the measurement notices.
# How much lower a block's large face lies at its rim (``eased_block``), metres: the least that carries a
# resting block on the middle in each engine. A spun block then stops as an evenly loaded one would: as if
# its weight stood 41.7 mm (CPU) or 43.4 mm (GPU) from the middle. It is 41.6; on the bare corners it was 74.
CROWN = {"cpu": .0001, "cuda": .0004}
PHYSICS = {"block_mass_kg": BLOCK_MASS, "wood_friction": WOOD_FRICTION, "table_friction": TABLE_FRICTION, "finger_shells": 1., "block_crown": 1.,
           "arm_kp": 0.,        # one stiffness for every arm joint; 0: each its own, ARM_KP
           "pad_friction": rss_robot.PAD_FRICTION,
           "arm_acc": ARM_ACC, "jaw_wait_s": JAW_WAIT_S, "jaw_speed_mps": JAW_SPEED}
SIDES = rss_robot.SIDES
_REGISTERED: set = set()


def _xyzw(matrix, lift: float = 0.) -> tuple[float, ...]:
    """A 4x4 pose as the simulator's ``x y z qx qy qz qw``."""
    m = np.asarray(matrix, dtype=float)
    w, x, y, z = rss_robot._quat(m[:3, :3])
    return (float(m[0, 3]), float(m[1, 3]), float(m[2, 3] + lift), float(x), float(y), float(z), float(w))


def eased_block(size, edge: float, crown: float = 0.) -> str:
    """A block with every edge cut back by ``edge``, as the text of a Wavefront file. The rim of
    its two large faces lies ``crown`` lower than the rectangle inside it whose corners are as far from
    the middle as an evenly loaded face is on average.

    The engine carries a face on its corners alone. That is right for a push straight ahead, but a corner
    is twice as far out as the face is on average, so a block took nearly twice the torque to turn."""
    from scipy.spatial import ConvexHull

    h = np.asarray(size, dtype=float) / 2
    points = np.array([[sx * (h[0] - edge * (axis != 0)), sy * (h[1] - edge * (axis != 1)), sz * (h[2] - edge * (axis != 2))]
                       for axis in range(3) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    if crown > 0:
        points[16:, 2] -= np.sign(points[16:, 2]) * crown
        x, y = np.meshgrid(np.linspace(-h[0], h[0], 401), np.linspace(-h[1], h[1], 401))
        inner = h[:2] * np.hypot(x, y).mean() / np.hypot(h[0], h[1])
        points = np.vstack([points, [[sx * inner[0], sy * inner[1], sz * h[2]]
                                     for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]])
    hull = ConvexHull(points)
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in points]
    for face, plane in zip(hull.simplices, hull.equations):
        a, b, c = points[face]
        if np.dot(np.cross(b - a, c - a), plane[:3]) < 0:   # wound so the face looks outward
            face = face[::-1]
        lines.append("f " + " ".join(str(i + 1) for i in face))
    return "\n".join(lines) + "\n"


def reported_width(gap: float, force: float) -> float:
    """What the gripper reports for a gap between the pads it presses with ``force`` newtons a jaw."""
    return max(0., gap - WIDTH_GIVE * min(1., max(0., force) / GRIP_FORCE))


def _block(pose) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """A DFC block pose (yaw or ``w x y z``) as position and ``x y z w``."""
    x, y, z = (float(v) for v in pose[:3])
    if len(pose) == 4:
        return (x, y, z + TABLE_TOP), (0., 0., float(np.sin(pose[3] / 2)), float(np.cos(pose[3] / 2)))
    w, i, j, k = (float(v) for v in pose[3:])
    return (x, y, z + TABLE_TOP), (i, j, k, w)


class World:
    """One table with ``len(spec["blocks"])`` loose blocks. Step it with joint targets."""

    def __init__(self, spec: dict, *, cameras: bool = True, device: str = "auto", control_hz: float | None = None,
                 views=None, num_worlds: int = 1) -> None:
        """``num_worlds`` above 1 builds that many copies of the scene in one model (a GPU steps them
        together). This class's own readers and writers then speak of the first copy;
        :mod:`dfc_sim_world.tables` addresses the others.

        ``views`` names the cameras to build: ``left`` and ``right`` of the static pair and every wrist
        camera of ``spec["wrist_cameras"]`` (a name to its arm, flange-to-camera pose, ``K`` and picture
        size). None builds all the spec has."""
        import robosimstudio as rss
        import warp as wp
        from robosimstudio.robots.registry import register_gripper
        from robosimstudio.specs import CellSpec, GripperSpec, StaticSpec

        on_cpu = device == "cpu" or (device == "auto" and not wp.is_cuda_available())
        engine = "cpu" if on_cpu else "cuda"
        # Whoever sends targets less often than CONTROL_HZ (a trial sends 100 a second) can have the
        # world take them at that rate: the physics rate stays, and the simulator's bookkeeping around
        # each control step, which on a CPU costs more than the physics inside it, is paid once a target.
        self.control_hz = float(control_hz or CONTROL_HZ)
        self.substeps = round(PHYSICS_HZ[engine] / self.control_hz)
        if abs(self.substeps * self.control_hz - PHYSICS_HZ[engine]) > 1e-6:
            raise ValueError(f"{PHYSICS_HZ[engine]:g} Hz of physics is not a whole number of steps at "
                             f"{self.control_hz:g} Hz of control")

        parameters = spec["parameters"]
        self.parameters = parameters
        unknown = sorted(set(spec.get("physics") or {}) - set(PHYSICS))
        if unknown:
            raise ValueError(f"the world has no physics value {unknown} (it has {sorted(PHYSICS)})")
        self.physics = {**PHYSICS, **{name: float(value) for name, value in (spec.get("physics") or {}).items()}}
        self.opening = float(parameters["gripper_max_open_m"])
        width = float(np.clip(spec.get("width", self.opening), 0., self.opening))
        self.jaws = tuple(arm["side"] for arm in spec["arms"].values() if arm.get("jaw"))
        self.start_q = {arm["side"]: tuple(float(v) for v in arm["q"]) for arm in spec["arms"].values()}
        half = np.array(parameters["table"]["size"], dtype=float)[:2] / 2
        self.half = half
        self.size = np.array(parameters["block_size_m"], dtype=float)

        cell = f"dfc_table_{half[0]:.3f}_{half[1]:.3f}"
        if cell not in rss.list_cells():
            rss.register_cell(CellSpec(
                name=cell, ground_z=0., surface_z=TABLE_TOP, center=(0., 0., 0.),
                half=(half[0], half[1], TABLE_TOP / 2),
                statics=(StaticSpec(name="table", half_extents=(half[0], half[1], TABLE_TOP / 2),
                                    xform=(0., 0., TABLE_TOP / 2, 0., 0., 0., 1.), color=TABLE),)))
        for side in self.jaws:
            if f"dfc_gn01_{side}" in _REGISTERED:
                continue  # a second world of this process: the gripper is the same
            _REGISTERED.add(f"dfc_gn01_{side}")
            register_gripper(GripperSpec(
                name=f"dfc_gn01_{side}", finger_names=(f"{side}_finger_a", f"{side}_finger_b"),
                finger_open_q=(self.opening / 2,) * 2, finger_closed_q=(0., 0.), open_width=self.opening / 2,
                tcp_body=f"{side}_hand", approach_axis=(0., 0., 1.), close_axis=(1., 0., 0.),
                finger_bodies=((f"{side}_finger_a", f"{side}_tip_a"), (f"{side}_finger_b", f"{side}_tip_b")), open_axis_signs=(1., 1.),
                actuation=rss.ActuationSpec(target_ke=FINGER_KP, target_kd=60., effort_limit=GRIP_FORCE)))

        # The simulator reads the robot from a file. It is only needed while the scene is built.
        with tempfile.TemporaryDirectory(prefix="dfc-rss-") as folder:
            path = Path(folder) / "dual_rizon4s.xml"
            path.write_text(rss_robot.mjcf(spec["assets"], parameters["T_flange_tcp"], self.opening, self.jaws,
                                           pad_friction=self.physics["pad_friction"],
                                           shells=Path(folder) if self.physics["finger_shells"] else None))
            arm_kp = (self.physics["arm_kp"],) * 7 if self.physics["arm_kp"] else ARM_KP
            robot = rss.EmbodimentSpec(
                name="rizon_pair", asset=rss.AssetSpec(path=str(path)), hull_colliders=True, gravcomp=True,
                arms=tuple(rss.ArmSpec(
                    name=side, joint_names=tuple(f"{side}_{joint}" for joint in rss_robot.JOINTS),
                    ee_body_name=f"{side}_flange", base_body_name=f"{side}_base_link",
                    gripper=f"dfc_gn01_{side}" if side in self.jaws else "", home_q=self.start_q[side],
                    home_gripper_q=(width / 2,) * 2 if side in self.jaws else ())
                    for side in SIDES),
                arm_actuation=rss.ActuationSpec(target_ke=arm_kp[0], target_kd=arm_kp[0] * ARM_LAG_S,
                                                target_ke_per_dof=arm_kp,
                                                target_kd_per_dof=tuple(kp * ARM_LAG_S for kp in arm_kp)))
            # The preset a hand can lift a rigid body in, with two changes. A longer line search: at the
            # preset's 20 the solver reports running out while a jaw squeezes a block. And targets taken 250
            # times a second instead of 50, at the same 500 Hz of physics: at 50 a block held off its middle
            # creeps along the pads about 3 mm for every second the arm moves, at 250 it stays put (measured).
            physics = dataclasses.replace(
                rss.MUJOCO_500HZ.with_backend("*", rss.backend(
                    "mujoco", nconmax=512, njmax=512, enable_multiccd=True, ls_iterations=50)),
                control_hz=self.control_hz, substeps=self.substeps)
            scene = rss.Scene(cell=cell, name="dfc_table", physics=physics)
            self._refs = []
            edge = float(spec.get("block_edge_m", BLOCK_EDGE))
            if edge > 0:
                shape = Path(folder) / "block.obj"
                shape.write_text(eased_block(self.size, edge, CROWN[engine] * self.physics["block_crown"]))
            for i, pose in enumerate(spec["blocks"]):
                at, quat = _block(pose)
                common = dict(name=f"block{i}", at=(at[0], at[1], at[2] - TABLE_TOP), quat=quat,
                              mass=self.physics["block_mass_kg"], friction=self.physics["wood_friction"],
                              color=WOOD[i % 3])
                self._refs.append(scene.add(
                    rss.body(asset=rss.AssetSpec(path=str(shape), approximate="convex_hull"), **common) if edge > 0
                    else rss.box(half=tuple(self.size / 2), **common)))
            scene.add(rss.robot(robot, arms_at={side: _xyzw(spec["bases"][side]) for side in SIDES}))
            self.views = ()
            self._cameras = {}
            if cameras:
                K = np.array(parameters["K"], dtype=float)
                width, height = (int(v) for v in parameters["image_size"])
                camera = np.array(spec["camera_pose"], dtype=float)
                shifts = {"left": 0., "right": float(parameters["baseline_m"])}
                wrists = spec.get("wrist_cameras") or {}
                if views is None:
                    views = (*shifts, *wrists)
                for view, shift in ((view, shifts[view]) for view in views if view in shifts):
                    pose = camera.copy()
                    pose[:3, 3] += shift * camera[:3, 0]
                    self._cameras[view] = rss.CameraSpec(
                        name=f"static_{view}", width=width, height=height, fx=K[0, 0], fy=K[1, 1],
                        cx=K[0, 2], cy=K[1, 2], near=.05, far=20., xform=_xyzw(pose, TABLE_TOP),
                        channels=("rgb", "depth"))
                    scene.add(self._cameras[view])
                for view in (view for view in views if view not in shifts):
                    # A wrist camera rides on its arm's flange, where the rig's calibration places it.
                    wrist = wrists[view]
                    K = np.array(wrist["K"], dtype=float)
                    self._cameras[view] = rss.CameraSpec(
                        name=view, width=int(wrist["size"][0]), height=int(wrist["size"][1]), fx=K[0, 0],
                        fy=K[1, 1], cx=K[0, 2], cy=K[1, 2], near=.02, far=20.,
                        xform=_xyzw(np.array(wrist["T_flange_camera"], dtype=float)),
                        parent_frame=f"{wrist['side']}_flange", channels=("rgb", "depth"))
                    scene.add(self._cameras[view])
                self.views = tuple(views)
            self.sim = scene.build(control_mode="joint_position", device=device, num_worlds=int(num_worlds))

        sim = self.sim
        self._table_friction(self.physics["table_friction"])
        self.dt = 1. / float(sim.request.physics.control_hz)
        self.n = len(self._refs)
        model = sim.model
        child = model.joint_child.numpy()
        q_start, qd_start = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
        self._bodies = np.array([int(ref.bodies[0]) for ref in self._refs], dtype=int)
        joints = [int(np.flatnonzero(child == body)[0]) for body in self._bodies]
        self._block_q = np.array([int(q_start[j]) for j in joints], dtype=int)
        self._block_qd = np.array([int(qd_start[j]) for j in joints], dtype=int)
        labels = [str(label).rsplit("/", 1)[-1] for label in model.joint_label]
        # The first of each label: with several worlds in the model every label repeats once a world.
        self._joint_q = {label: int(q_start[i]) for i, label in reversed(list(enumerate(labels)))}
        self._joint_qd = {label: int(qd_start[i]) for i, label in reversed(list(enumerate(labels)))}
        self._action = np.array(sim.idle_action(), dtype=float)
        if len(self._action) != 8 * len(SIDES):
            raise RuntimeError("unexpected action layout: expected seven joints and a grip value per arm")
        self._slot = {side: 8 * i for i, side in enumerate(SIDES)}
        # What each arm and jaw was last sent, and what its motors are told of it by now (``drive``).
        self._sent_q = np.array([self._action[self._slot[side]:self._slot[side] + 7] for side in SIDES])
        self._sent_gap = np.array([self.gap(side) for side in self.jaws])
        self.drive = self.new_drive(self._sent_q[None], self._sent_gap[None])
        # Each camera as the simulator bound it: a wrist camera with the body it rides on.
        self._bound = {camera.name: camera for camera in sim._resolve_cameras()} if self._cameras else {}
        self._renderer = None
        self._renderers = {}
        if self.views:
            from robosimstudio.core.render.spec import RenderSpec

            # One light straight down that casts shadows, and one along the camera's view that fills the faces
            # the first leaves dark. This renderer has no brightness per light, only directions.
            view = tuple(float(v) for v in np.array(spec["camera_pose"], dtype=float)[:3, 2])
            self._lights = RenderSpec(shadows=True, light_direction=(0., 0., -1.), fill_lights=((view, 1.),))
            self._renderer = self._renderers[self.views] = sim.make_renderer(
                "tiled", channels=("rgb", "depth"), render=self._lights)
        # With photographs of the rig (``look``) the pictures look like its cameras'; without them, or on a CPU, they are plain shapes.
        self._look = None
        if self.views and spec.get("look") and not on_cpu:
            from .look import Look

            self._look = Look(spec["look"], model, self._bodies, self.size, TABLE_TOP, spec.get("light"))
        self._rng = np.random.default_rng(0)

    def _table_friction(self, friction: float) -> None:
        """What slides on the table slides with ``friction``. The engine takes the higher of two surfaces'
        own values unless one of them has priority, and the simulator's table comes with 1."""
        import mujoco

        solver = self.sim.pipeline.solver
        names = [mujoco.mj_id2name(solver.mj_model, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(solver.mj_model.ngeom)]
        table = [i for i, name in enumerate(names) if name.rsplit("/", 1)[-1].startswith("table_")]
        if not table:
            raise RuntimeError("the simulated table top is not among the engine's shapes")
        solver.mj_model.geom_friction[table, 0], solver.mj_model.geom_priority[table] = friction, 1
        warp = solver.mjw_model
        if warp is not None:
            sliding, priority = warp.geom_friction.numpy(), warp.geom_priority.numpy()
            sliding[..., table, 0], priority[..., table] = friction, 1
            warp.geom_friction.assign(sliding)
            warp.geom_priority.assign(priority)

    def new_drive(self, arms, gaps) -> Drive:
        """How the arms and jaws of this world follow their commands, from where they are."""
        return Drive(arms, gaps, self.dt, arm_acc=self.physics["arm_acc"], jaw_wait=self.physics["jaw_wait_s"],
                     jaw_speed=self.physics["jaw_speed_mps"])

    @property
    def goals(self) -> dict:
        """The gap each jaw's motors are told to make now."""
        return dict(zip(self.jaws, self.drive.gaps[0].tolist()))

    # State ---------------------------------------------------------------

    @property
    def blocks(self) -> np.ndarray:
        """``x y z`` and ``w x y z`` of every block in the tabletop frame."""
        self.sim.sync()
        q = self.sim.state.body_q.numpy()[self._bodies]
        out = np.empty((self.n, 7))
        out[:, :3] = q[:, :3]
        out[:, 2] -= TABLE_TOP
        out[:, 3] = q[:, 6]
        out[:, 4:] = q[:, 3:6]
        return out

    @property
    def block_speed(self) -> float:
        self.sim.sync()
        speed = self.sim.state.body_qd.numpy()[self._bodies]
        return float(np.abs(speed).max()) if self.n else 0.

    def joints(self, side: str) -> np.ndarray:
        q = self.sim.state.joint_q.numpy()
        return np.array([q[self._joint_q[f"{side}_{joint}"]] for joint in rss_robot.JOINTS])

    def joint_speeds(self, side: str) -> np.ndarray:
        qd = self.sim.state.joint_qd.numpy()
        return np.array([qd[self._joint_qd[f"{side}_{joint}"]] for joint in rss_robot.JOINTS])

    def bodies(self) -> np.ndarray:
        """Where every body is now: what :meth:`render` needs to draw this moment later."""
        self.sim.sync()
        return self.sim.state.body_q.numpy().copy()

    @property
    def body_labels(self) -> list:
        """The name of every body, in the order :meth:`bodies` gives their poses. A world built from
        another spec (a hand that does not open, another number of blocks) has other bodies."""
        return [str(label) for label in self.sim.model.body_label]

    def show_bodies(self, poses, into=None) -> None:
        """Have the scene drawn with bodies where ``poses`` (one :meth:`bodies` row each) puts them:
        all of them, or those at the indices ``into``. Only what is drawn changes. The physics keeps
        its own state and the next :meth:`step` draws that again."""
        pipeline = self.sim.pipeline
        pipeline.sync()
        body = pipeline.state_0.body_q.numpy()
        if into is None:
            body[:] = poses
        else:
            body[np.asarray(into, dtype=int)] = poses
        pipeline.state_0.body_q.assign(body)

    def gap(self, side: str) -> float:
        """The gap between the pads of one arm's jaw, metres."""
        q = self.sim.state.joint_q.numpy()
        return float(q[self._joint_q[f"{side}_finger_a"]] + q[self._joint_q[f"{side}_finger_b"]])

    def press(self, side: str) -> float:
        """What each pad of one arm's jaw presses with once it has stopped short of where it was sent."""
        return float(np.clip(FINGER_KP * (self.gap(side) - self.goals[side]) / 2, 0., GRIP_FORCE))

    @property
    def width(self) -> float:
        """The gap between the pads of the first jaw, metres."""
        return self.gap(self.jaws[0]) if self.jaws else 0.

    @property
    def goal(self) -> float:
        return self.goals[self.jaws[0]] if self.jaws else 0.

    @property
    def grip_force(self) -> float:
        """What each pad of the first jaw presses with once it has stopped short of where it was sent."""
        return self.press(self.jaws[0]) if self.jaws else 0.

    def camera_pose(self, view: str, bodies=None) -> np.ndarray:
        """Where one camera is on the tabletop, as a 4x4 pose (looking along its z). ``bodies`` as :meth:`render` takes."""
        from robosimstudio.core.math import transform_matrix

        camera = self._bound[self._cameras[view].name]
        local = transform_matrix(np.array(camera.xform, dtype=float))
        if camera.parent_body >= 0:
            if bodies is None:
                bodies = self.bodies()
            local = transform_matrix(np.asarray(bodies, dtype=float)[camera.parent_body]) @ local
        pose = np.array(local, dtype=float)
        pose[2, 3] -= TABLE_TOP
        return pose

    def set_blocks(self, poses) -> None:
        """Put every block somewhere, at rest."""
        if len(poses) != self.n:
            raise ValueError(f"this world was built with {self.n} blocks, not {len(poses)}")
        pipeline = self.sim.pipeline
        pipeline.sync()
        for state in (pipeline.state_0, pipeline.state_1):
            q, qd = state.joint_q.numpy(), state.joint_qd.numpy()
            for i, pose in enumerate(poses):
                at, quat = _block(pose)
                q[self._block_q[i]:self._block_q[i] + 7] = (*at, *quat)
                qd[self._block_qd[i]:self._block_qd[i] + 6] = 0.
            state.joint_q.assign(q)
            state.joint_qd.assign(qd)
            # A block's body is its joint, and the body poses are what is drawn and read back
            # (:attr:`blocks`): without this they stay where the last step left them until the next one.
            body, speed = state.body_q.numpy(), state.body_qd.numpy()
            for i, pose in enumerate(poses):
                at, quat = _block(pose)
                body[self._bodies[i]] = (*at, *quat)
                speed[self._bodies[i]] = 0.
            state.body_q.assign(body)
            state.body_qd.assign(speed)

    # Stepping ------------------------------------------------------------

    def step(self, q=None, grip=None) -> None:
        """One control period. ``q`` maps a side to seven joint targets. ``grip`` is 0 open to 1 closed:
        one number for every jaw, or a side to its number."""
        for side, target in (q or {}).items():
            self._sent_q[SIDES.index(side)] = target
        if grip is not None:
            for jaw, side in enumerate(self.jaws):
                value = grip.get(side) if isinstance(grip, dict) else grip
                if value is None:
                    continue
                self._sent_gap[jaw] = (1 - float(np.clip(value, 0., 1.))) * self.opening
        self.drive.step(self._sent_q[None], self._sent_gap[None])
        for i, side in enumerate(SIDES):
            self._action[self._slot[side]:self._slot[side] + 7] = self.drive.arms[0, i]
        for side, gap in self.goals.items():
            self._action[self._slot[side] + 7] = 1 - gap / self.opening
        self.sim.apply_action(self._action, "joint_position")
        self.sim.step_teleop()

    def hold(self) -> None:
        """Send both arms back to where the scene started them."""
        for side in SIDES:
            self._sent_q[SIDES.index(side)] = self.start_q[side]

    def settle(self, poses, seconds: float = 6.) -> tuple[list, dict]:
        """Drop a layout and wait for it to rest. Returns the resting poses and what happened."""
        self.set_blocks(poses)
        start = self.blocks
        still = False
        check = max(1, round(.1 / self.dt))
        for step in range(int(seconds / self.dt)):
            self.step()
            if step >= 4 * check and step % check == 0 and self.block_speed < .02:
                still = True
                break
        final = self.blocks
        if not np.isfinite(final).all():
            raise ValueError("the layout is physically unstable: objects overlap or cannot come to rest")
        off = (np.abs(final[:, :2]) > self.half).any(axis=1) | (final[:, 2] < 0)
        report = {
            "objects": int(self.n),
            "came_to_rest": still,
            "off_table": int(off.sum()),
            "moved_while_settling_mm": (1000 * np.linalg.norm(final[:, :3] - start[:, :3], axis=1)).round(1).tolist(),
        }
        return final.round(6).tolist(), report

    # Pictures ------------------------------------------------------------

    def render(self, noise: bool = True, bodies=None, views=None) -> dict:
        """``left`` and ``right`` colour frames and ``depth`` of the left one, metres along the view axis.

        With ``bodies`` (from :meth:`bodies`) the picture is of that earlier moment. The physics
        keeps its own state elsewhere, so drawing the past does not change what happens next.
        ``views`` draws only some of the cameras: each one costs its own share of the time.
        """
        views = self.views if views is None else tuple(view for view in self.views if view in views)
        if views not in self._renderers:
            self._renderers[views] = self.sim.make_renderer(
                "tiled", channels=("rgb", "depth"), render=self._lights,
                cameras=[self._bound[self._cameras[view].name] for view in views])
        renderer = self._renderers[views]
        draw = renderer.render if self._look is None else (lambda state: self._look.render(renderer, state))
        state = self.sim.state
        if bodies is None:
            frames = draw(state)
        else:
            self.sim.sync()
            now = state.body_q.numpy().copy()
            state.body_q.assign(bodies)
            try:
                frames = draw(state)
            finally:
                state.body_q.assign(now)
        out = {}
        for view in views:
            name = self._cameras[view].name
            rgb = np.asarray(frames[name]["rgb"])
            if noise:
                # A little sensor noise keeps flat faces from being perfectly uniform.
                rgb = np.clip(rgb.astype(np.int16) + self._rng.integers(-3, 4, size=rgb.shape, dtype=np.int16), 0, 255)
            out[view] = np.ascontiguousarray(rgb, dtype=np.uint8)
            if view == "left":
                out["depth"] = np.ascontiguousarray(frames[name]["depth"], dtype=np.float32)
            elif view != "right":  # a wrist camera: its own depth beside its picture
                out[f"{view}_depth"] = np.ascontiguousarray(frames[name]["depth"], dtype=np.float32)
        return out

    def close(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self.sim.close()
