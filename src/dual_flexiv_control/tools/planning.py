"""Offline single-arm and bimanual joint planning against the rig's collision scene.

Detours around obstacles come from OMPL (RRT-Connect, then OMPL vertex
reduction); trajectories are timed by TOPP-RA.

``RobotPlanning`` (what programs use) checks against the rig's mesh scene
(``tools/mesh_collision``), built once from the program's calibration: both
arms, the gripper and wrist camera, the pedestal, the static camera and the
table, with the program's own obstacles as task boxes. ``JointPlanner`` alone
falls back to ``CollisionWorld``: URDF convex meshes and boxes in a private
Bullet DIRECT client. Nothing here connects to RDK, cameras or the control channel.
"""

import json
import logging
import math
import os
import time
from collections.abc import Callable
from contextlib import closing, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from itertools import pairwise
from types import SimpleNamespace

import numpy as np

from .kinematics import KinematicsError, _origin, transform, vector
from .transport import ToolError


class PlanningError(ToolError):
    def __init__(self, message, *, details=None):
        super().__init__(message)
        self.details = details



def _collision_error(world, message):
    return PlanningError(f"{message}: {world.last_collision}", details=world.last_collision_details)


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise PlanningError(f"{name} must be finite and positive")
    return value


def flange_sigma_min(model, q):
    """Smallest singular value of the base-frame flange Jacobian in metres and radians."""
    jacobian = np.asarray(model.jacobian(q), dtype=float)
    if jacobian.shape != (6, model.dof) or not np.isfinite(jacobian).all():
        raise PlanningError(f"singularity check requires a finite 6 x {model.dof} flange Jacobian")
    try:
        sigma = float(np.linalg.svd(jacobian, compute_uv=False)[-1])
    except np.linalg.LinAlgError as exc:
        raise PlanningError("flange Jacobian singularity check failed") from exc
    if not math.isfinite(sigma):
        raise PlanningError("non-finite flange Jacobian singular value")
    return sigma


def _box(spec):
    size = vector(spec["size"], 3, "box size")
    if np.any(size <= 0):
        raise PlanningError("box size must be positive")
    return transform(spec["pose"], "box pose"), size


class CollisionWorld:
    """Arm self-collisions, static boxes, tool boxes and stationary other arms.

    All scene transforms are relative to the moving arm's base. Adjacent URDF
    links are excluded from self checks. An obstacle may carry ``name`` (used
    in collision reports) and ``ignore_links``: arm links that are fixed to it
    and so never checked against it. Attached tool boxes may touch the final
    movable link, but are checked against other links and the scene.
    """

    def __init__(self, model, *, obstacles, other_arms=(), tool_boxes=(), clearance_m=0.005):
        import pybullet as bullet

        self.model, self.bullet = model, bullet
        self.clearance = _positive(clearance_m, "clearance_m")
        self.client = bullet.connect(bullet.DIRECT)
        if self.client < 0:
            raise PlanningError("could not create offline collision checker")
        self.moving, self.static = [], []
        self.last_collision = None
        self.last_collision_details = None
        self._obstacle_specs = {}
        # Static body -> arm links never checked against it (a link bolted to it).
        self._ignored = {}
        try:
            self._mesh_shapes = self._collision_shapes()
            self.moving = self._make_arm("active")
            for i, spec in enumerate(tool_boxes):
                pose, size = _box(spec)
                self.moving.append((self._body_box(size), model.tip_link, pose, f"tool[{i}]"))
            self._tool_count = len(tool_boxes)
            for i, spec in enumerate(obstacles):
                pose, size = _box(spec)
                body = self._body_box(size)
                self._place(body, pose)
                self.static.append((body, str(spec.get("name") or f"obstacle[{i}]")))
                self._obstacle_specs[body] = spec
                ignored = spec.get("ignore_links") or ()
                if isinstance(ignored, str) or not all(isinstance(v, str) for v in ignored):
                    raise PlanningError("obstacle ignore_links must be a list of link names")
                self._ignored[body] = frozenset(ignored)
            for i, spec in enumerate(other_arms):
                base = transform(spec["base_pose"], "other arm base pose")
                frames = model.link_poses(model.validate_q(spec["q"], bounded=True))
                for body, link, local, name in self._make_arm(f"other_arm[{i}]"):
                    self._place(body, base @ frames[link] @ local)
                    self.static.append((body, name))
                for j, tool in enumerate(spec.get("tool_boxes", ())):
                    local, size = _box(tool)
                    body = self._body_box(size)
                    self._place(body, base @ frames[model.tip_link] @ local)
                    self.static.append((body, f"other_arm[{i}].tool[{j}]"))
            adjacent = {frozenset((j.parent, j.child)) for j in model.joints}
            last_movable = [j.child for j in model.joints if j.axis is not None][-1]
            adjacent.add(frozenset((last_movable, model.tip_link)))
            self._pairs = [
                (a, b) for i, a in enumerate(self.moving) for b in self.moving[i + 1:]
                if a[1] != b[1] and frozenset((a[1], b[1])) not in adjacent
            ]
            # Cache pair topology and stationary AABBs once. Broad-phase boxes
            # only reject pairs separated by MORE than the requested clearance;
            # all remaining pairs still use Bullet's exact distance query.
            self._body_ids = [a[0] for a in self.moving] + [b for b, _ in self.static]
            indices = {body: i for i, body in enumerate(self._body_ids)}
            self._query_pairs = [(a[0], b[0], a[3], b[3]) for a, b in self._pairs]
            self._query_pairs.extend((a[0], b, a[3], name)
                                     for a in self.moving for b, name in self.static
                                     if a[1] not in self._ignored.get(b, ()))
            self._pair_indices = np.asarray(
                [(indices[a], indices[b]) for a, b, _, _ in self._query_pairs], dtype=int
            ).reshape(-1, 2)
            self._aabbs = np.asarray([
                bullet.getAABB(body, physicsClientId=self.client) for body in self._body_ids
            ], dtype=float).reshape(-1, 2, 3)
        except Exception:
            self.close()
            raise

    def _collision_shapes(self):
        shapes = []
        links = {self.model.base_link, *(j.child for j in self.model.joints)}
        for link in self.model.root.findall("link"):
            name = link.get("name")
            if name not in links:
                continue
            for collision in link.findall("collision"):
                mesh = collision.find("geometry/mesh")
                if mesh is None:
                    raise PlanningError("this planner requires URDF convex collision meshes")
                path = (self.model.urdf.parent / mesh.get("filename")).resolve(strict=True)
                scale = vector([float(v) for v in mesh.get("scale", "1 1 1").split()], 3, "mesh scale")
                if np.any(scale <= 0):
                    raise PlanningError("mesh scale must be positive")
                shape = self.bullet.createCollisionShape(
                    self.bullet.GEOM_MESH, fileName=str(path), meshScale=scale.tolist(), physicsClientId=self.client,
                )
                if shape < 0:
                    raise PlanningError(f"failed to load collision mesh {path}")
                shapes.append((shape, name, _origin(collision.find("origin"))))
        if not shapes:
            raise PlanningError("URDF has no collision geometry")
        # Require geometry on each movable link rather than silently planning
        # with an incomplete custom robot model.
        covered = {name for _, name, _ in shapes}
        required = {j.child for j in self.model.joints if j.axis is not None}
        if not required <= covered:
            raise PlanningError(f"missing collision geometry for {sorted(required - covered)}")
        return shapes

    def _make_arm(self, prefix):
        return [
            (self.bullet.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape,
                                         physicsClientId=self.client), link, local, f"{prefix}.{link}")
            for shape, link, local in self._mesh_shapes
        ]

    def _body_box(self, size):
        shape = self.bullet.createCollisionShape(self.bullet.GEOM_BOX, halfExtents=(size / 2).tolist(),
                                                 physicsClientId=self.client)
        return self.bullet.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape, physicsClientId=self.client)

    def _place(self, body, pose):
        from scipy.spatial.transform import Rotation

        self.bullet.resetBasePositionAndOrientation(body, pose[:3, 3].tolist(),
                                                    Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(),
                                                    physicsClientId=self.client)

    def valid(self, q):
        if self.client is None:
            raise PlanningError("collision world is closed")
        try:
            q = self.model.validate_q(q, bounded=True)
        except KinematicsError:
            self.last_collision = "joint limits"
            return False
        frames = self.model.link_poses(q)
        # One quaternion conversion for all bodies: per-body conversion dominated
        # the check when a gripper is modelled with many boxes.
        from scipy.spatial.transform import Rotation

        poses = np.stack([frames[link] @ local for _, link, local, _ in self.moving])
        quats = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
        self.last_collision_details = None
        for i, (body, _, _, _) in enumerate(self.moving):
            self.bullet.resetBasePositionAndOrientation(
                body, poses[i, :3, 3].tolist(), quats[i].tolist(), physicsClientId=self.client)
            self._aabbs[i] = self.bullet.getAABB(body, physicsClientId=self.client)
        a = self._aabbs[self._pair_indices[:, 0]]
        b = self._aabbs[self._pair_indices[:, 1]]
        gap = np.maximum(a[:, 0] - b[:, 1], b[:, 0] - a[:, 1])
        candidates = np.flatnonzero(np.all(gap <= self.clearance + 1e-9, axis=1))
        for index in candidates:
            body_a, body_b, name_a, name_b = self._query_pairs[index]
            contacts = self.bullet.getClosestPoints(
                body_a, body_b, self.clearance, physicsClientId=self.client
            )
            if contacts:
                contact = min(contacts, key=lambda item: item[8])
                self.last_collision = f"{name_a} / {name_b}"
                self.last_collision_details = {
                    "bodies": [name_a, name_b], "q": q.tolist(),
                    "distance_m": float(contact[8]), "clearance_m": self.clearance,
                    "point_a_base": list(contact[5]), "point_b_base": list(contact[6]),
                }
                spec = self._obstacle_specs.get(body_b)
                if spec is not None:
                    self.last_collision_details["obstacle"] = {
                        "pose": np.asarray(spec["pose"]).tolist(),
                        "size": np.asarray(spec["size"]).tolist(),
                    }
                return False
        self.last_collision = None
        return True

    def collision_error(self, message):
        return _collision_error(self, message)

    @property
    def coverage(self):
        return {"self_collision": True, "static_bodies": len(self.static),
                "tool_boxes": self._tool_count, "clearance_m": self.clearance}

    def close(self):
        if self.client is not None:
            self.bullet.disconnect(physicsClientId=self.client)
            self.client = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


_OMPL_SEEDED = False


def _ompl_ready(seed=0):
    """Quiet OMPL's logging and seed its generator, once per process (before it draws)."""
    global _OMPL_SEEDED
    if not _OMPL_SEEDED:
        from ompl import util as ou

        ou.setLogLevel(ou.LogLevel.LOG_ERROR)
        ou.RNG.setSeed(int(seed) + 1)
        _OMPL_SEEDED = True


class _PathAdapter:
    """A scipy piecewise polynomial on [0, 1] as a TOPP-RA geometric path."""

    def __init__(self, curve):
        self.curve = curve

    def __call__(self, positions, order=0):
        return self.curve(positions, nu=order) if order else self.curve(positions)

    @property
    def dof(self):
        return self.curve.c.shape[-1]

    @property
    def path_interval(self):
        return np.array([0.0, 1.0])

    @property
    def waypoints(self):
        return None


def _toppra_rows(path, velocity, acceleration, dt, *, gridpoints, endpoints=None):
    """Fixed-dt joint rows along ``path``, fastest within the limits, at rest at both ends (TOPP-RA)."""
    import toppra.algorithm
    import toppra.constraint

    # toppra logs every solve at INFO; its setup_logging() would add a handler per call.
    logging.getLogger("toppra").setLevel(logging.WARNING)
    constraints = [toppra.constraint.JointVelocityConstraint(np.column_stack([-velocity, velocity])),
                   toppra.constraint.JointAccelerationConstraint(np.column_stack([-acceleration, acceleration]))]
    solver = toppra.algorithm.TOPPRA(constraints, path, gridpoints=gridpoints, parametrizer="ParametrizeConstAccel")
    trajectory = solver.compute_trajectory(0.0, 0.0)
    if trajectory is None:
        raise PlanningError("TOPP-RA found no timing within the velocity and acceleration limits")
    duration = float(trajectory.duration)
    if not math.isfinite(duration) or duration <= 0:
        raise PlanningError("TOPP-RA returned an invalid duration")
    if duration / dt > 999_999:
        raise PlanningError("trajectory would exceed one million samples")
    steps = max(1, math.ceil(duration / dt))
    if endpoints is None:
        # Keep the original tick times on exact straight joint segments.
        return np.asarray(trajectory(np.minimum(np.arange(steps + 1) * dt, duration)), dtype=float)
    # TOPP-RA constrains a finite grid. Check the actual command differences,
    # including transitions to/from rest, and stretch the same clock if needed.
    for _ in range(5):
        if steps + 1 > 1_000_000:
            raise PlanningError("trajectory would exceed one million samples")
        rows = np.asarray(trajectory(np.linspace(0, duration, steps + 1)), dtype=float)
        rows[[0, -1]] = endpoints
        if not np.isfinite(rows).all():
            raise PlanningError("TOPP-RA returned non-finite samples")
        speed = np.diff(rows, axis=0) / dt
        accel = np.diff(speed, axis=0, prepend=0., append=0.) / dt
        scale = max(np.max(np.abs(speed) / velocity), math.sqrt(np.max(np.abs(accel) / acceleration)))
        if scale <= 1 + 1e-8:
            return rows
        steps = math.ceil(steps * scale * 1.01)
    raise PlanningError("sampled trajectory exceeds the velocity or acceleration limits")


def _cartesian_scene_factory(world, make, inputs):
    """Reopen the planning scene when the caller chooses a sample period."""
    from .mesh_collision import ArmCollisionWorld

    if not isinstance(world, ArmCollisionWorld):
        # The standalone Bullet client is closed on return from cartesian().
        return partial(make, **inputs)

    # The mesh rig is cached by calibration. Other plans on the same rig
    # replace both its task boxes and the measured pose of the stationary arm.
    rig, side = world.rig, world.side
    others = {s: rig.q[rig.q_index[s]].copy() for s in rig.sides if s != side}

    def reopen():
        for other, q in others.items():
            rig.set_q(other, q)
        return ArmCollisionWorld(rig, side, boxes=inputs["obstacles"], clearance_m=inputs["clearance_m"])

    return reopen


def _samples_clear(world, rows, resolution):
    """Check the actual straight moves between commands, including across knots."""
    if not world.valid(rows[0]):
        return False
    motion_clear = getattr(world, "motion_clear", None)
    for a, b in zip(rows, rows[1:]):
        if motion_clear is not None:
            if not world.valid(b) or not motion_clear(a, b):
                return False
        else:
            count = max(1, math.ceil(float(np.max(np.abs(b - a))) / resolution))
            if any(not world.valid(a + (b - a) * i / count) for i in range(1, count + 1)):
                return False
    return True


class _PathLimits:
    """Kinematic checks shared by a geometric plan and its final commands."""

    def __init__(self, model, start, joint_margin_rad, min_singular_value, resolution_rad):
        self.model = model
        self.resolution = _positive(resolution_rad, "resolution_rad")
        self.min_singular_value = None
        if min_singular_value is not None:
            self.min_singular_value = _positive(min_singular_value, "min_singular_value")
            if model.dof < 6 or not callable(getattr(model, "jacobian", None)):
                raise PlanningError("min_singular_value requires a flange Jacobian and at least 6 joints")
        if not isinstance(joint_margin_rad, (int, float, np.integer, np.floating)) or \
                not math.isfinite(joint_margin_rad) or joint_margin_rad < 0:
            raise PlanningError("joint_margin_rad must be finite and nonnegative")
        self.goal_lower = np.asarray(model.lower) + joint_margin_rad
        self.goal_upper = np.asarray(model.upper) - joint_margin_rad
        if np.any(self.goal_lower >= self.goal_upper):
            raise PlanningError("joint_margin_rad leaves no usable joint range")
        # As for home, a start already in the reserve can move out of it,
        # but the plan cannot go closer to that stop or end inside the reserve.
        self.lower = np.minimum(self.goal_lower, start)
        self.upper = np.maximum(self.goal_upper, start)

    def check(self, q, where="path", *, goal=False):
        lower, upper = (self.goal_lower, self.goal_upper) if goal else (self.lower, self.upper)
        if not np.isfinite(q).all() or np.any(q < lower) or np.any(q > upper):
            index = int(np.flatnonzero(~np.isfinite(q) | (q < lower) | (q > upper))[0])
            raise PlanningError(f"{where} violates joint limit margin at joint {index + 1}",
                                details={"q": q.tolist(), "joint": index + 1})
        if self.min_singular_value is not None:
            sigma = flange_sigma_min(self.model, q)
            if sigma < self.min_singular_value:
                raise PlanningError(
                    f"{where} is near a singularity (smallest flange Jacobian singular value "
                    f"{sigma:.6g} < {self.min_singular_value:g})",
                    details={"q": q.tolist(), "singular_value": sigma,
                             "min_singular_value": self.min_singular_value},
                )

    def __call__(self, rows):
        # A coarse clock may skip a knot. Check each command and the new edges.
        steps = np.ceil(np.max(np.abs(np.diff(rows, axis=0)), axis=1) / self.resolution)
        for i, q in enumerate(rows):
            self.check(q, "sampled path", goal=i == len(rows) - 1)
            if i and self.min_singular_value is not None and steps[i - 1] > 1:
                n = int(steps[i - 1])
                for j in range(1, n):
                    self.check(rows[i - 1] + (q - rows[i - 1]) * (j / n), "sampled path")


@dataclass(frozen=True)
class JointPlan:
    waypoints: np.ndarray
    velocity_limits: np.ndarray
    acceleration_limits: np.ndarray
    collision_resolution_rad: float | None  # None for continuous segment checks
    coverage: dict
    _sampling_scene: Callable | None = field(default=None, repr=False, compare=False)
    _check_rows: Callable | None = field(default=None, repr=False, compare=False)

    def sample(self, dt):
        """Fixed-dt targets respecting reference velocity/acceleration limits.

        Cartesian interpolation points share a single TOPP-RA clock. Recheck
        the resulting motion against the planning scene before returning it.
        If smoothing fails, use the original segments with stops at corners.
        Joint-space detours retain their exact checked corners. No commands
        are sent here.
        """
        dt = _positive(dt, "dt")
        if self._sampling_scene is not None:
            with closing(self._sampling_scene()) as world:
                try:
                    rows = self._sample_continuous(dt)
                    if self._check_rows is not None:
                        self._check_rows(rows)
                except PlanningError:
                    # The curve may leave the feasible region between knots.
                    rows = None
                if rows is not None and _samples_clear(world, rows, self.collision_resolution_rad):
                    return rows
                rows = self._sample_segments(dt)
                if self._check_rows is not None:
                    self._check_rows(rows)
                if not _samples_clear(world, rows, self.collision_resolution_rad):
                    raise _collision_error(world, "sampled Cartesian path is in collision")
                return rows
        rows = self._sample_continuous(dt) if self.coverage.get("self_collision") is False else self._sample_segments(dt)
        if self._check_rows is not None:
            self._check_rows(rows)
        return rows

    def _sample_segments(self, dt):
        from scipy.interpolate import CubicSpline

        rows = [self.waypoints[0][None].copy()]
        count = 1
        # A rest-to-rest triangular velocity profile fits in one tick below
        # this displacement. Tiny IK corrections can be below TOPP-RA's tolerance.
        one_tick = np.minimum(self.velocity_limits * dt / 2, self.acceleration_limits * dt * dt / 4)
        for start, goal in zip(self.waypoints[:-1], self.waypoints[1:]):
            if not np.any(goal != start):
                continue
            if np.all(np.abs(goal - start) <= one_tick):
                segment = goal[None].copy()
            else:
                # Two knots with natural ends: exactly the straight segment that was checked.
                line = CubicSpline([0.0, 1.0], np.stack([start, goal]), bc_type="natural", axis=0)
                segment = _toppra_rows(_PathAdapter(line), self.velocity_limits, self.acceleration_limits, dt,
                                       gridpoints=np.linspace(0.0, 1.0, 101))[1:]
                segment[-1] = goal
            count += len(segment)
            if count > 1_000_000:
                raise PlanningError("trajectory would exceed one million samples")
            rows.append(segment)
        return np.concatenate(rows)


    def _sample_continuous(self, dt):
        """Shape-preserving joint interpolation, timed by TOPP-RA.

        PCHIP is C1 and stays within each joint's waypoint range, preserving
        joint limits. TOPP-RA gives the fastest clock along it within the
        joint velocity and acceleration limits, at rest at both ends.
        """
        from scipy.interpolate import PchipInterpolator

        distance = np.max(np.abs(np.diff(self.waypoints, axis=0)), axis=1)
        points = self.waypoints[np.r_[True, distance > 0]]
        if len(points) == 1:
            return points.copy()
        arc = np.r_[0., np.cumsum(np.max(np.abs(np.diff(points, axis=0)), axis=1))]
        arc /= arc[-1]
        if np.any(np.diff(arc) <= 1e-12):
            raise PlanningError("waypoints too close for continuous timing")
        curve = PchipInterpolator(arc, points, axis=0)
        # Resolve both sides of each knot. PCHIP has continuous velocity
        # but its second derivative can jump, even on a very short interval.
        grid = [np.linspace(a, b, max(8, math.ceil((b - a) * 100)), endpoint=False)
                for a, b in zip(arc, arc[1:])]
        return _toppra_rows(_PathAdapter(curve), self.velocity_limits, self.acceleration_limits, dt,
                            gridpoints=np.concatenate([*grid, [1.]]), endpoints=points[[0, -1]])


_SIDES = ("left", "right")


def _split_arms(q):
    """The planner always stores left then right, independent of dict or action order."""
    n = len(q) // 2
    return {"left": q[:n], "right": q[n:]}


def _arm_pair(model, joints, name):
    if not isinstance(joints, dict) or set(joints) != set(_SIDES):
        raise PlanningError(f"{name} must specify exactly left and right")
    values = []
    for side in _SIDES:
        try:
            values.append(model.validate_q(joints[side], bounded=True))
        except (KinematicsError, TypeError, ValueError) as exc:
            raise PlanningError(f"{name} for {side}: {exc}") from exc
    return np.concatenate(values)


@dataclass(frozen=True)
class BimanualPlan(JointPlan):
    """One path and one TOPP-RA clock for both arms. Each sample is [left q, right q]."""

    def actions(self, robot, *, gripper=0.0):
        """Yield full DFC rows. Supply a scalar gripper target or one per side."""
        if set(robot.sides) != set(_SIDES):
            raise PlanningError("following a bimanual plan requires both driven arms")
        if not isinstance(gripper, dict):
            gripper = dict.fromkeys(_SIDES, gripper)
        if set(gripper) != set(_SIDES):
            raise PlanningError("gripper must specify both left and right")
        try:
            gripper = {s: float(gripper[s]) for s in _SIDES}
        except (TypeError, ValueError) as exc:
            raise PlanningError("gripper targets must be numbers") from exc
        if not all(0.0 <= value <= 1.0 for value in gripper.values()):
            raise PlanningError("gripper targets must be in [0, 1]")
        for q in self.sample(robot.dt):
            yield robot.action(_split_arms(q), gripper=gripper)


class JointPlanner:
    """Direct joint interpolation, then OMPL RRT-Connect plus path simplification.

    ``timeout_s`` bounds the whole call. ``max_iterations`` is still validated
    but OMPL is bounded by time, not iterations. ``seed`` seeds OMPL's random
    generator once per process (OMPL allows no per-call seed), so a process
    plans the same sequence of problems the same way.
    """

    def __init__(self, model):
        self.model = model

    def plan(self, start, goal, *, obstacles, other_arms=(), tool_boxes=(), clearance_m=0.005,
             resolution_rad=0.025, step_rad=0.2, timeout_s=5.0, max_iterations=2000,
             max_velocity=0.3, max_acceleration=0.5, seed=0, allow_detour=True,
             check_collisions=True, scene=None, min_singular_value=None, joint_margin_rad=0.0):
        """A checked joint path from ``start`` to ``goal``: the direct segment, else an OMPL detour.

        ``min_singular_value`` requires collision checking and sets a floor on
        the smallest singular value of the unscaled flange Jacobian. Check
        both endpoints and sample every edge at most ``resolution_rad`` apart
        per joint, including when the rig checks collisions continuously.
        ``joint_margin_rad`` reserves space at both stops. A start inside the
        reserve can retreat, but the goal must clear it. Both constraints
        also apply to detours, shortcuts and timed commands.

        ``scene``: makes the collision world, called with ``obstacles``,
        ``other_arms``, ``tool_boxes`` and ``clearance_m``; default
        ``CollisionWorld`` (``RobotPlanning`` passes the rig's mesh scene).
        """
        start, goal = (self.model.validate_q(q, bounded=True) for q in (start, goal))
        resolution = _positive(resolution_rad, "resolution_rad")
        step = _positive(step_rad, "step_rad")
        timeout = _positive(timeout_s, "timeout_s")
        if not isinstance(max_iterations, int) or max_iterations <= 0:
            raise PlanningError("max_iterations must be positive")
        velocity = np.minimum(self.model.velocity, np.full(self.model.dof, _positive(max_velocity, "max_velocity")))
        acceleration = np.full(self.model.dof, _positive(max_acceleration, "max_acceleration"))
        if not isinstance(check_collisions, bool):
            raise PlanningError("check_collisions must be a boolean")
        limits = None
        if min_singular_value is not None or joint_margin_rad != 0:
            if not check_collisions:
                raise PlanningError("planning with a margin requires check_collisions=True")
            limits = _PathLimits(self.model, start, joint_margin_rad, min_singular_value, resolution)
            limits.check(start, "start configuration")
            limits.check(goal, "goal configuration", goal=True)
        if not check_collisions:
            # Joint limits are a convex box: the segment between validated
            # endpoints stays inside them. Timing still respects motion limits.
            return JointPlan(np.asarray([start, goal]), velocity, acceleration,
                             resolution, {"self_collision": False, "static_bodies": 0,
                                          "tool_boxes": 0, "clearance_m": None})
        make = scene or partial(CollisionWorld, self.model)
        with closing(make(obstacles=obstacles, other_arms=other_arms, tool_boxes=tool_boxes,
                          clearance_m=clearance_m)) as world:
            motion_clear = getattr(world, "motion_clear", None) if limits is not None else None
            path = self._search(start, goal, world, world.valid, resolution=resolution,
                                motion_clear=motion_clear, limits=limits,
                                timeout=timeout, step=step, seed=seed, allow_detour=allow_detour)
            coverage = world.coverage
            if joint_margin_rad:
                coverage = {**coverage, "joint_margin_rad": float(joint_margin_rad)}
            if min_singular_value is not None:
                coverage = {**coverage, "min_singular_value": min_singular_value,
                            "singularity_resolution_rad": resolution}
            return JointPlan(np.asarray(path), velocity, acceleration,
                             None if motion_clear is not None else resolution, coverage, _check_rows=limits)

    def bimanual(self, start, goals, *, scene, clearance_m=0.005, step_rad=0.2, timeout_s=5.0,
                 max_velocity=0.3, max_acceleration=0.5, seed=0, allow_detour=True):
        """Search the product of the two arms' joint spaces against a shared mesh scene."""
        start = _arm_pair(self.model, start, "start")
        goal = _arm_pair(self.model, goals, "goals")
        step = _positive(step_rad, "step_rad")
        timeout = _positive(timeout_s, "timeout_s")
        velocity = np.minimum(np.tile(self.model.velocity, 2), _positive(max_velocity, "max_velocity"))
        acceleration = np.full(len(start), _positive(max_acceleration, "max_acceleration"))
        rig = scene(_positive(clearance_m, "clearance_m"))

        def valid(q):
            return rig.check(_split_arms(q))

        def motion_clear(a, b):
            return rig.motion_clear(_split_arms(a), _split_arms(b))

        path = self._search(start, goal, rig, valid, motion_clear=motion_clear,
                            timeout=timeout, step=step, seed=seed, allow_detour=allow_detour)
        coverage = {**rig.coverage, "self_collision": True, "moving_arms": list(_SIDES)}
        return BimanualPlan(np.asarray(path), velocity, acceleration, None, coverage)

    def _search(self, start, goal, world, valid, *, timeout, step, seed, allow_detour,
                resolution=None, motion_clear=None, limits=None):
        """Use the same edge check for direct motion, both RRT trees and shortcuts."""
        deadline = time.monotonic() + timeout

        def check_time():
            if time.monotonic() > deadline:
                raise PlanningError("joint planning timed out")

        def within_limits(q, where=None):
            if limits is None:
                return True
            try:
                limits.check(q, where)
                return True
            except PlanningError as exc:
                if where is not None or not exc.details:
                    raise
                return False

        def edge(a, b, where=None):
            # Skip expensive swept collision queries for edges already ruled
            # out by the Jacobian, especially during OMPL shortcut attempts.
            if motion_clear is None or limits is not None:
                count = max(1, math.ceil(float(np.max(np.abs(b - a))) / resolution))
                # Include both ends for Jacobian checks: the goal tree grows in reverse.
                first = 0 if limits is not None else 1
                for i in range(first, count + 1):
                    check_time()
                    q = b if i == count else a + (b - a) * i / count
                    if motion_clear is None and not valid(q):
                        return False
                    if not within_limits(q, where):
                        return False
            if motion_clear is not None:
                clear = motion_clear(a, b)
                check_time()
                return bool(clear)
            return True

        for name, q in (("start", start), ("goal", goal)):
            check_time()
            if not valid(q):
                raise _collision_error(world, f"{name} configuration is in collision")
        if edge(start, goal, None if allow_detour else "direct joint segment"):
            return [start, goal]
        if not allow_detour:
            raise _collision_error(world, "direct joint segment is in collision")

        def state_valid(q):
            return bool(within_limits(q) and valid(q))

        return self._detour(start, goal, state_valid, edge, deadline, step, seed)

    def _detour(self, start, goal, valid, edge, deadline, step, seed):
        """OMPL RRT-Connect and vertex reduction, in one or both arms' joint space."""
        from ompl import base as ob
        from ompl import geometric as og

        _ompl_ready(seed)
        dof = len(start)
        space = ob.RealVectorStateSpace(dof)
        bounds = ob.RealVectorBounds(dof)
        for i in range(dof):
            joint = i % self.model.dof
            bounds.setLow(i, float(self.model.lower[joint]))
            bounds.setHigh(i, float(self.model.upper[joint]))
        space.setBounds(bounds)
        setup = og.SimpleSetup(space)
        info = setup.getSpaceInformation()
        failure = []

        def joints(state):
            return np.fromiter((state[i] for i in range(dof)), dtype=float, count=dof)

        def checked(fn, *args):
            # Exceptions must not cross into OMPL's C++: keep the first, report it after.
            if failure or time.monotonic() > deadline:
                return False
            try:
                return fn(*args)
            except Exception as exc:  # noqa: BLE001 - re-raised after OMPL returns
                failure.append(exc)
                return False

        class Segments(ob.MotionValidator):
            def checkMotion(self, a, b, *_):
                return checked(edge, joints(a), joints(b))

        setup.setStateValidityChecker(lambda state: checked(valid, joints(state)))
        validator = Segments(info)
        info.setMotionValidator(validator)
        planner = og.RRTConnect(info)
        # OMPL's range is Euclidean in joint space: step * sqrt(dof) lets a tree step move
        # every joint by up to `step`, as one step of the previous planner could.
        planner.setRange(step * math.sqrt(dof))
        setup.setPlanner(planner)
        a, b = space.allocState(), space.allocState()
        for i in range(dof):
            a[i], b[i] = float(start[i]), float(goal[i])
        setup.setStartAndGoalStates(a, b)
        remaining = deadline - time.monotonic()
        solved = remaining > 0 and bool(setup.solve(remaining)) and setup.haveExactSolutionPath()
        if failure:
            raise failure[0]
        if not solved:
            if time.monotonic() > deadline:
                raise PlanningError("joint planning timed out")
            raise PlanningError("no collision-free joint path found within the time budget")
        if deadline > time.monotonic():
            # Vertex reduction only: OMPL's full simplify() spent ~10x the search's checks for
            # a few % shorter paths (measured on random detour problems). Fewer corners also
            # mean fewer stops, since checked paths come to rest at each one.
            setup.getPathSimplifier().reduceVertices(setup.getSolutionPath())
        if failure:
            raise failure[0]
        path = setup.getSolutionPath()
        waypoints = [joints(path.getState(k)) for k in range(path.getStateCount())]
        waypoints[0], waypoints[-1] = start.copy(), goal.copy()
        return waypoints

    def _cartesian_prefix(self, prefix, start, tool, initial, delta_p, delta_r, step_m, step_rad):
        """Validate solved knots on this TCP line. Stop at the last knot before the target."""
        from scipy.spatial.transform import Rotation

        knots = np.asarray(prefix, dtype=float)
        if (knots.ndim != 2 or knots.shape[1] != self.model.dof or not 1 <= len(knots) <= 10001
                or not np.array_equal(knots[0], start)):
            raise PlanningError("Cartesian prefix must begin at start and contain at most 10001 joint vectors")
        # Project progress along the component better resolved by IK. Check
        # both components against that progress using the normal IK tolerances.
        dist, angle = np.linalg.norm(delta_p), np.linalg.norm(delta_r)
        use_translation = dist / 1e-4 >= angle / 1e-3
        if dist == angle == 0:
            return []
        accepted = []
        previous = initial
        fraction = 0.
        for i, row in enumerate(knots[1:], 1):
            q = self.model.validate_q(row, bounded=True)
            pose = self.model.fk(q, tool=tool)
            dp = pose[:3, 3] - initial[:3, 3]
            dr = Rotation.from_matrix(pose[:3, :3] @ initial[:3, :3].T).as_rotvec()
            u = dp @ delta_p / dist**2 if use_translation else dr @ delta_r / angle**2
            if (u <= fraction or np.linalg.norm(dp - u * delta_p) > 1e-4
                    or np.linalg.norm(dr - u * delta_r) > 1e-3):
                raise PlanningError("Cartesian prefix does not advance along the requested TCP line")
            if np.linalg.norm(dp - delta_p) <= 1e-4 and np.linalg.norm(dr - delta_r) <= 1e-3:
                u = 1.
            if u > 1.:
                break  # Shorter retreat. Solve its final, partial step afresh.
            rotation = Rotation.from_matrix(pose[:3, :3] @ previous[:3, :3].T)
            if (np.linalg.norm(pose[:3, 3] - previous[:3, 3]) > step_m + 2e-4
                    or rotation.magnitude() > step_rad + 2e-3
                    or np.max(np.abs(q - knots[i - 1])) > .75):
                raise PlanningError("Cartesian prefix exceeds the requested waypoint spacing or IK joint step")
            accepted.append(q)
            previous, fraction = pose, u
            if fraction == 1.:
                break
        return accepted

    def cartesian(self, start, target, *, obstacles, tool=None, other_arms=(), tool_boxes=(),
                  translation_step_m=0.005, rotation_step_rad=0.05, resolution_rad=0.025,
                  clearance_m=0.005, timeout_s=10.0, max_velocity=0.2, max_acceleration=0.4,
                  check_collisions=True, scene=None, min_singular_value=None,
                  joint_margin_rad=0.0, limit_buffer_rad=0.0, prefix=None):
        """Interpolated TCP waypoints, sequential IK and checked joint segments.

        No RRT detour is allowed during this move. Cartesian straightness is
        approximated at the requested waypoint resolution. ``scene``: as in
        :meth:`plan`.

        ``prefix`` may supply solved joint waypoints along this same TCP line,
        including ``start``, e.g. the reverse of a descent. A shorter retreat
        uses only the knots up to its target. All reused knots are rechecked
        for this scene. The entire path gets a fresh timing and collision check.
        ``limit_buffer_rad`` is a soft IK preference. ``joint_margin_rad`` and
        ``min_singular_value`` constrain both geometric and timed motion.
        """
        from scipy.spatial.transform import Rotation

        start = self.model.validate_q(start, bounded=True)
        target = transform(target)
        step_m = _positive(translation_step_m, "translation_step_m")
        step_rad = _positive(rotation_step_rad, "rotation_step_rad")
        resolution = _positive(resolution_rad, "resolution_rad")
        timeout = _positive(timeout_s, "timeout_s")
        velocity = np.minimum(self.model.velocity, np.full(self.model.dof, _positive(max_velocity, "max_velocity")))
        acceleration = np.full(self.model.dof, _positive(max_acceleration, "max_acceleration"))
        if not isinstance(check_collisions, bool):
            raise PlanningError("check_collisions must be a boolean")
        limits = None
        if min_singular_value is not None or joint_margin_rad != 0:
            if not check_collisions:
                raise PlanningError("planning with a margin requires check_collisions=True")
            limits = _PathLimits(self.model, start, joint_margin_rad, min_singular_value, resolution)
        if prefix is not None and not check_collisions:
            raise PlanningError("Cartesian prefix requires check_collisions=True")
        ik_options = {}
        if limit_buffer_rad != 0:
            ik_options["limit_buffer_rad"] = _positive(limit_buffer_rad, "limit_buffer_rad")

        def line(q):
            pose = self.model.fk(q, tool=tool)
            dp = target[:3, 3] - pose[:3, 3]
            dr = Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T).as_rotvec()
            return pose, dp, dr

        initial, delta_p, delta_r = line(start)
        reused = []
        if prefix is not None:
            reused = self._cartesian_prefix(prefix, start, tool, initial, delta_p, delta_r, step_m, step_rad)
        if reused:
            initial, delta_p, delta_r = line(reused[-1])
        steps = max(1, math.ceil(np.linalg.norm(delta_p) / step_m), math.ceil(np.linalg.norm(delta_r) / step_rad))
        if reused and np.linalg.norm(delta_p) <= 1e-4 and np.linalg.norm(delta_r) <= 1e-3:
            steps = 0
        if len(reused) + steps > 10000:
            raise PlanningError("Cartesian path would exceed 10000 waypoints")
        path = [start]
        make = scene or partial(CollisionWorld, self.model)
        if check_collisions:
            inputs = deepcopy({"obstacles": list(obstacles), "other_arms": list(other_arms),
                               "tool_boxes": list(tool_boxes), "clearance_m": clearance_m})
            context = closing(make(**inputs))
        else:
            context = nullcontext(None)
        with context as world:
            deadline = time.monotonic() + timeout
            if limits is not None:
                limits.check(start, "start configuration")
            if world is not None and not world.valid(start):
                raise _collision_error(world, "start configuration is in collision")

            def append(q):
                if world is not None:
                    count = max(1, math.ceil(float(np.max(np.abs(q - path[-1]))) / resolution))
                    for i in range(1, count + 1):
                        if time.monotonic() > deadline:
                            raise PlanningError("Cartesian planning timed out")
                        point = q if i == count else path[-1] + (i / count) * (q - path[-1])
                        if limits is not None:
                            limits.check(point, "Cartesian path")
                        if not world.valid(point):
                            raise _collision_error(world, "Cartesian path is in collision")
                path.append(q)

            for q in reused:
                append(q)
            for i in range(1, steps + 1):
                if time.monotonic() > deadline:
                    raise PlanningError("Cartesian planning timed out")
                fraction = i / steps
                pose = np.eye(4)
                pose[:3, 3] = initial[:3, 3] + fraction * delta_p
                pose[:3, :3] = Rotation.from_rotvec(fraction * delta_r).as_matrix() @ initial[:3, :3]
                append(self.model.ik(pose, path[-1], tool=tool, **ik_options).q)
            if limits is not None:
                limits.check(path[-1], "goal configuration", goal=True)
            coverage = (world.coverage if world is not None else
                        {"self_collision": False, "static_bodies": 0,
                         "tool_boxes": 0, "clearance_m": None})
            if joint_margin_rad:
                coverage = {**coverage, "joint_margin_rad": float(joint_margin_rad)}
            if min_singular_value is not None:
                coverage = {**coverage, "min_singular_value": min_singular_value,
                            "singularity_resolution_rad": resolution}
            if prefix is not None:
                coverage = {**coverage, "reused_waypoints": len(reused)}
            reopen = None
            if world is not None and (len(path) > 2 or limits is not None or prefix is not None):
                reopen = _cartesian_scene_factory(world, make, inputs)
            return JointPlan(np.asarray(path), velocity, acceleration, resolution, coverage, reopen, limits)


#: The least clearance a planned move keeps from everything but the table and the
#: program's task boxes: the pedestal, the static camera and its stand, the other
#: arm and the arm itself, whatever ``clearance_m`` a program asks for.
PLANNING_FLOOR_M = 0.02
_MIN_SIGMA = 0.02
_JOINT_MARGIN_RAD = math.radians(2)
_LIMIT_BUFFER_RAD = math.radians(10)


def controller_goal_bounds(desired_q, start_q, joint_limits):
    """Validate absolute joint coordinates before planning a multi-step move."""
    goal = np.asarray(desired_q, dtype=float)
    start = np.asarray(start_q, dtype=float)
    limits = np.asarray(joint_limits, dtype=float)
    if (goal.ndim != 1 or not goal.size or start.shape != goal.shape
            or limits.shape != (2 * goal.size,) or not np.isfinite(goal).all()
            or not np.isfinite(start).all() or not np.isfinite(limits).all()):
        raise ValueError("invalid joint positions or limits for planning")
    lower, upper = np.split(limits, 2)
    outside = (goal < lower) | (goal > upper)
    if outside.any():
        i = int(np.flatnonzero(outside)[0])
        raise ValueError(f"joint {i + 1} goal outside controller limits "
                         f"[{lower[i]:.7f}, {upper[i]:.7f}] rad")
    return lower, upper


def controller_joint_path(side, goal, *, positions, controller_limits, workspace_file,
                          dt, max_velocity, max_acceleration, obstacles, resolution_rad=0.01):
    """Sample an absolute joint move on a private rig model with live joint stops."""
    from .kinematics import ArmKinematics, RobotKinematics

    model = ArmKinematics()
    for measured in positions.values():
        model.validate_q(measured, bounded=True)
    start = np.asarray(positions[side], dtype=float)
    goal = np.asarray(goal, dtype=float)
    lower, upper = controller_goal_bounds(goal, start, controller_limits)
    model.lower = np.maximum(model.lower, lower)
    model.upper = np.minimum(model.upper, upper)
    if np.any(model.lower >= model.upper) or np.any(start < model.lower) or np.any(start > model.upper):
        raise PlanningError("measured start outside the controller and URDF joint limits")
    robot = SimpleNamespace(sides=tuple(positions), q=positions.__getitem__, results={},
                            workspace_file=workspace_file)
    planning = RobotPlanning(RobotKinematics(robot, model))
    plan = planning.joint_path(
        side, goal, start=start, obstacles=obstacles, resolution_rad=resolution_rad,
        joint_margin_rad=_JOINT_MARGIN_RAD, min_singular_value=_MIN_SIGMA,
        max_velocity=max_velocity, max_acceleration=max_acceleration,
    )
    # JointPlan.sample checks the shared path constraints. The controller also
    # needs exact endpoints and a bounded step at its actual command rate.
    rows = plan.sample(dt)
    if (not np.array_equal(rows[0], start) or not np.array_equal(rows[-1], goal)
            or np.any(np.abs(np.diff(rows, axis=0)) > resolution_rad)):
        raise PlanningError("invalid sampled controller trajectory")
    return rows, model


def check_measured_configuration(model, q):
    """Live measurements use physical bounds, including starts within the reserve."""
    q = model.validate_q(q)
    if np.any(q < model.lower) or np.any(q > model.upper):
        raise PlanningError("measured arm outside joint limits")
    if flange_sigma_min(model, q) < _MIN_SIGMA:
        raise PlanningError("measured arm near a singularity")
    return q


class RobotPlanning:
    """Planning for the arms a program drives, against the rig's mesh collision scene.

    The scene (``mesh_collision.rig_for_scene``, the builder the control
    service's workspace gate uses too) comes from the rig calibration file the
    gate is built from, ``robot.workspace_file`` (the skill server sets it from
    the rig config). Only a robot without one (a simulation, a test) uses the
    calibration copy in ``robot.parameters`` (``side``, ``T_base_camera``,
    ``table``, ``wrist_cameras``). Each scene is cached by calibration, moving
    and stationary arms, and clearance. Each call places up to 16 task boxes
    (``{"pose", "size", "name"?, "ignore_links"?}``) from ``obstacles``.

    Single-arm plans take boxes in the moving arm's base frame. They hold
    the other driven arm at its measured joints. For an undriven arm, pass
    ``other_arms[0]["q"]`` to include it in the scene.

    ``bimanual_path`` moves both arms in the same search and checks shared task
    boxes against both. Box poses default to the mount frame.

    Every pair except the table and task boxes keeps at least
    ``PLANNING_FLOOR_M`` (2 cm). With a workspace file, the table keeps at
    least the default stream gate clearance (5 mm). A larger ``clearance_m``
    is respected. Task boxes always use the requested ``clearance_m``.

    The mount, the static camera and the table are always in it: no argument
    leaves them out. ``tool_boxes`` are not used: the gripper and the wrist
    camera are their meshes. Set ``mount`` to False only for a simulated world
    that has no pedestal or static camera.
    """

    mount = True
    floor_m = PLANNING_FLOOR_M

    def __init__(self, kinematics):
        self.kinematics = kinematics
        self.planner = JointPlanner(kinematics.model)
        self._rigs = {}
        self._loaded = None          # (path, file revision, scene): read again only when the file changes

    def joint_path(self, side, goal, *, obstacles, start=None, **kwargs):
        return self._call(self.planner.plan, self.kinematics._q(side, start), goal,
                          obstacles=obstacles, scene=partial(self._world, side), **kwargs)

    def path_cost(self, waypoints, *, limit_buffer_rad=_LIMIT_BUFFER_RAD, sigma_buffer=0.04,
                  resolution_rad=0.025):
        """Additive cost for comparing single-arm paths, independent of timing.

        Integrate joint travel weighted by squared shortfalls in the distance
        to each stop and the smallest flange singular value. A full shortfall
        adds four times the local travel cost. Costs never decrease as segments
        are appended, so a prefix can rule out a competitor to a complete plan.
        This ranking alone does not check feasibility or collision clearance.
        """
        model = self.kinematics.model
        radius = _positive(limit_buffer_rad, "limit_buffer_rad")
        sigma = _positive(sigma_buffer, "sigma_buffer")
        resolution = _positive(resolution_rad, "resolution_rad")
        path = np.asarray(waypoints, float)
        if path.ndim != 2 or path.shape[1] != model.dof or not len(path) or not np.isfinite(path).all():
            raise PlanningError("expected finite single-arm joint waypoints")
        cost = 0.0
        for a, b in pairwise(path):
            length = float(np.linalg.norm(b - a))
            if not length:
                continue
            steps = max(1, math.ceil(np.max(np.abs(b - a)) / resolution))
            q = np.linspace(a, b, steps + 1)
            margin = np.minimum(q - model.lower, model.upper - q)
            joint = np.maximum(0., 1. - margin / radius)
            values = np.array([flange_sigma_min(model, row) for row in q])
            weak = np.maximum(0., 1. - values / sigma)
            penalty = np.sum(joint**2, axis=1) + weak**2
            cost += length * (1. + 2. * float(np.mean(penalty[:-1] + penalty[1:])))
        return cost

    def pose_path(self, side, target, *, obstacles, start=None, tool=None, seeds=(),
                  joint_margin_rad=_JOINT_MARGIN_RAD, limit_buffer_rad=_LIMIT_BUFFER_RAD,
                  min_singular_value=_MIN_SIGMA, resolution_rad=0.025, clearance_m=0.005,
                  max_velocity=0.3, max_acceleration=0.5, max_attempts=18,
                  allow_detour=True, timeout_s=5.0, max_cost=None):
        """Plan a joint move to a TCP pose, selecting IK and checking the path together.

        Start with local IK. For a long, poorly conditioned or blocked move,
        try distinct seeds in small batches. Rank direct segments by path_cost,
        and try OMPL within the remaining budget only if direct planning fails.
        Both the hard joint reserve and flange singularity floor are checked on
        the entire path. The tool transform, obstacles and start follow joint_path.
        Set max_cost to the remaining cost of a better complete candidate.
        Only direct candidates below that cost are tried for detours. Sample
        the returned JointPlan before execution.
        """
        from .kinematics import POSTURE_COST

        deadline = time.monotonic() + _positive(timeout_s, "timeout_s")
        model = self.kinematics.model
        start = model.validate_q(self.kinematics._q(side, start), bounded=True)
        target = transform(target, "IK target")
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
            raise PlanningError("max_attempts must be a positive integer")
        if not isinstance(allow_detour, bool):
            raise PlanningError("allow_detour must be a boolean")
        ceiling = math.inf if max_cost is None else _positive(max_cost, "max_cost")
        floor = _positive(min_singular_value, "min_singular_value")
        radius = _positive(limit_buffer_rad, "limit_buffer_rad")
        limits = _PathLimits(model, start, joint_margin_rad, floor, resolution_rad)
        limits.check(start, "start configuration")
        boxes = list(obstacles)

        def candidates():
            yield start
            for hint in seeds:
                yield model.validate_q(hint, bounded=True)
            for joint in (0, 2, 4, 6):
                for sign in (1, -1):
                    q = start.copy()
                    q[joint] += sign * .5
                    yield np.clip(q, limits.goal_lower, limits.goal_upper)
            rng = np.random.default_rng(0)
            for _ in range(max_attempts):
                yield np.clip(start + rng.normal(0, .8, model.dof), limits.goal_lower, limits.goal_upper)

        def cost(points):
            return self.path_cost(points, limit_buffer_rad=radius, sigma_buffer=2*floor,
                                  resolution_rad=resolution_rad)

        hints, goals, pending, blocked = [], [], [], []
        last = None

        def try_plan(goal, detour, remaining, direct_cost):
            nonlocal last
            try:
                path = self.joint_path(
                    side, goal, start=start, obstacles=boxes, max_velocity=max_velocity,
                    max_acceleration=max_acceleration, clearance_m=clearance_m,
                    joint_margin_rad=joint_margin_rad, min_singular_value=floor,
                    resolution_rad=resolution_rad, timeout_s=remaining, allow_detour=detour)
            except PlanningError as exc:
                last = exc
                return None
            score = cost(path.waypoints) if detour else direct_cost
            if score >= ceiling or time.monotonic() >= deadline:
                return None
            path.coverage.update(path_cost=score, ik_attempts=len(hints))
            return path

        def try_direct():
            # Sorting here avoids a swept collision check for every seed.
            for score, goal in sorted(pending, key=lambda item: item[0]):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if score >= ceiling:
                    break
                plan = try_plan(goal, False, remaining, score)
                if plan is not None:
                    return plan
                # A different route to this goal may still clear the constraints.
                if allow_detour:
                    blocked.append((score, goal))
            pending.clear()
            return None

        seeds_to_try = candidates()
        while len(hints) < max_attempts and time.monotonic() < deadline:
            seed = next(seeds_to_try, None)
            if seed is None:
                break
            if any(np.max(abs(seed - q)) < 1e-6 for q in hints):
                continue
            hints.append(seed)
            try:
                goal = model.ik(target, seed, tool=tool, max_joint_delta=3.0, max_evaluations=800,
                                posture_cost=POSTURE_COST, limit_buffer_rad=radius).q
                limits.check(goal, "IK goal", goal=True)
            except (KinematicsError, PlanningError) as exc:
                last = exc
                continue
            distance = float(np.linalg.norm(goal - start))
            if distance >= ceiling or any(np.max(abs(goal - q)) < .01 for q in goals):
                continue
            goals.append(goal)
            score = cost([start, goal])
            pending.append((score, goal))
            if len(pending) >= 3 or score <= distance <= 1.0:
                result = try_direct()
                if result is not None:
                    return result
        result = try_direct()
        if result is not None:
            return result
        for i, (score, goal) in enumerate(sorted(blocked, key=lambda item: item[0])):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            result = try_plan(goal, True, remaining / (len(blocked) - i), score)
            if result is not None:
                return result
        reason = "pose planning timed out" if time.monotonic() >= deadline else "no feasible pose path within budget"
        raise PlanningError(f"{reason} after {len(hints)} IK attempts" + (f": {last}" if last else ""))

    def bimanual_path(self, goals, *, obstacles=(), obstacle_frame="mount", start=None, **kwargs):
        """Plan to {"left": q_left, "right": q_right} from measured joints or a matching start dict.

        Task boxes are shared. Their poses are in the mount frame by default, or
        in the named base frame for obstacle_frame="left" or "right". See
        JointPlanner.bimanual for timing and search options. Both arms may move
        on a detour, even if one goal matches its start.

        Use ``yield from plan.actions(robot, gripper=...)`` for full action rows.
        """
        def plan():
            robot = self.kinematics.robot
            if set(robot.sides) != set(_SIDES):
                raise PlanningError("bimanual planning requires both driven arms")
            origin = {side: robot.q(side) for side in _SIDES} if start is None else start
            scene = partial(self._bimanual_rig, obstacles, obstacle_frame)
            return self.planner.bimanual(origin, goals, scene=scene, **kwargs)

        return self._call(plan)

    def cartesian_path(self, side, target, *, obstacles, start=None, **kwargs):
        return self._call(self.planner.cartesian, self.kinematics._q(side, start), target,
                          obstacles=obstacles, scene=partial(self._world, side), **kwargs)

    def clear(self, side, q, *, obstacles=(), clearance_m=0.005):
        """``(ok, what it would touch or None)`` for ``side`` standing at joints ``q``: the
        planner's own check (same scene, same 2 cm floor), without planning a move. For
        choosing among goals before spending a plan on one."""
        world = self._world(side, obstacles=obstacles, clearance_m=clearance_m)
        ok = world.valid(q)
        return ok, (None if ok else world.last_collision)

    def _tool_at(self, side, tcp, width_m, tool):
        """(``mesh_collision.Tool`` for ``side``, flange pose) with the TCP at ``tcp``."""
        from ..visualization import geometry
        from .mesh_collision import Tool

        if tool is None:
            tool = (getattr(self.kinematics.robot, "parameters", None) or {}).get("T_flange_tcp")
            if tool is None:
                raise PlanningError("the gripper's meshes need the TCP: T_flange_tcp in the calibration")
        flange = transform(tcp, "tcp") @ np.linalg.inv(transform(tool, "tool"))
        cameras = set(self._scene().get("wrist_camera_sides") or ())
        width = None if width_m is None else \
            round(float(np.clip(width_m, 0.0, geometry.GRIPPER_OPEN_M)), 3)     # to the mm: cached hulls
        return Tool(gripper=True, gripper_width_m=width, wrist_camera=side in cameras), flange

    def gripper_touches(self, side, tcp, points, *, width_m, margin_m=0.004, tool=None):
        """``{part: count}`` of ``points`` ((N, 3), ``side``'s base frame) that ``side``'s tool
        would touch with its TCP at ``tcp``: within ``margin_m`` of the GN01's meshes, fingers
        ``width_m`` apart, and of the wrist camera and its bracket on an arm that carries
        them. The planner's own meshes (one model of the gripper). ``tool``: flange to TCP
        (default the calibration's ``T_flange_tcp``). For choosing a grip among candidates
        from a depth view; the move to it is checked by planning it."""
        from .mesh_collision import tool_points

        margin = float(margin_m)
        if not (math.isfinite(margin) and margin >= 0.0):
            raise PlanningError("margin_m must be finite and not negative")
        part, flange = self._tool_at(side, tcp, width_m, tool)
        return tool_points(part, side, flange, points, margin_m=margin)

    def gripper_vertices(self, side, tcp, *, width_m=None, tool=None):
        """The vertices ((N, 3), ``side``'s base frame) of ``side``'s tool meshes with its TCP at
        ``tcp``: the GN01, fingers ``width_m`` apart (None: everywhere they reach over their
        travel), and the wrist camera where carried. The lowest is how low the gripper reaches."""
        from .mesh_collision import tool_vertices

        part, flange = self._tool_at(side, tcp, width_m, tool)
        return tool_vertices(part, side, flange)

    def _bimanual_rig(self, obstacles, frame, clearance):
        """Each task box must occupy the same physical volume in both arms' collision tests."""
        from .mesh_collision import MeshCollisionError

        if frame not in ("mount", *_SIDES):
            raise PlanningError("obstacle_frame must be mount, left or right")
        try:
            rig = self._rig(_SIDES, (), clearance)
            to_mount = np.eye(4) if frame == "mount" else rig.base[frame]
            boxes = []
            for spec in obstacles:
                pose, size = _box(spec)
                ignored = spec.get("ignore_links", ())
                if not isinstance(ignored, (tuple, list)) or not all(isinstance(v, str) for v in ignored):
                    raise PlanningError("obstacle ignore_links must be a list of link names")
                boxes.append({**spec, "pose": to_mount @ pose, "size": size})
            # RigCollision stores task boxes per arm, in that arm's base frame.
            for side in _SIDES:
                to_base = np.linalg.inv(rig.base[side])
                rig.set_boxes(side, [{**b, "pose": to_base @ b["pose"]} for b in boxes], clearance)
            return rig
        except (MeshCollisionError, KinematicsError, KeyError, TypeError, ValueError) as exc:
            raise PlanningError(f"bimanual collision scene: {exc}") from exc

    def _world(self, side, *, obstacles, other_arms=(), tool_boxes=(), clearance_m=0.005):
        """``side``'s view of the rig scene, with this call's task boxes and the other arm placed."""
        from .mesh_collision import ArmCollisionWorld, MeshCollisionError

        clearance = _positive(clearance_m, "clearance_m")
        robot = self.kinematics.robot
        others = {}
        for other in self._other_sides(side):
            if other in tuple(getattr(robot, "sides", ())):
                others[other] = np.asarray(robot.q(other), dtype=float)
        if other_arms:
            missing = [s for s in self._other_sides(side) if s not in others]
            if len(other_arms) != 1 or len(missing) > 1:
                raise PlanningError("other_arms: at most one, for the rig's other arm")
            if missing:
                others[missing[0]] = self.kinematics.model.validate_q(other_arms[0]["q"], bounded=True)
        try:
            rig = self._rig((side,), tuple(sorted(others)), clearance)
            for other, q in others.items():
                rig.set_q(other, q)
            return ArmCollisionWorld(rig, side, boxes=[dict(box) for box in obstacles], clearance_m=clearance)
        except MeshCollisionError as exc:
            raise PlanningError(f"collision scene: {exc}") from exc

    @staticmethod
    def _other_sides(side):
        from .rig_model import geometry

        if side not in geometry.MOUNTS:
            raise PlanningError(f"no mount for arm {side!r}")
        return [s for s in geometry.MOUNTS if s != side]

    def _rig(self, moving, others, clearance):
        from ..configs import StreamPolicyCfg
        from .mesh_collision import rig_for_scene

        scene = self._scene()
        # A skill can request tighter task-box tolerances. Those boxes are
        # installed separately, so this cannot relax the calibrated table.
        if getattr(self.kinematics.robot, "workspace_file", None):
            clearance = max(clearance, StreamPolicyCfg.workspace_clearance_m)
        # A bimanual scene owns task boxes on both sides. Keep them out of single-arm plans.
        key = (moving, others, clearance, bool(self.mount), float(self.floor_m), scene["source"])
        rig = self._rigs.get(key)
        if rig is None:
            rig = self._rigs[key] = rig_for_scene(self.kinematics.model, scene, sides=(*moving, *others),
                                                  clearance_m=clearance, mount=bool(self.mount),
                                                  floor_m=float(self.floor_m))
        return rig

    def _scene(self):
        """The rig calibration as ``rig_for_scene`` takes it, with ``source`` identifying it."""
        robot = self.kinematics.robot
        path = getattr(robot, "workspace_file", None)
        if path:
            from ..policy.workspace_gate import WorkspaceGateError, load_scene
            from ..workspace_scene import revision

            try:
                version = revision(os.stat(path))
            except OSError as exc:
                raise PlanningError(f"rig calibration {path} is unusable: {exc}") from exc
            if self._loaded is None or self._loaded[:2] != (path, version):
                try:
                    scene = load_scene(path)
                except WorkspaceGateError as exc:
                    raise PlanningError(str(exc)) from exc
                self._loaded = (path, scene["revision"],
                                {**scene, "source": ("file", str(scene["path"]), scene["sha256"])})
            return self._loaded[2]
        from ..workspace_scene import parse_boxes

        parameters = getattr(robot, "parameters", None) or {}
        try:
            boxes = parse_boxes(parameters)
            camera = transform(parameters["T_base_camera"], "T_base_camera")
        except (KeyError, TypeError, ValueError, KinematicsError) as exc:
            raise PlanningError("collision-checked planning needs the rig calibration: robot.workspace_file, "
                                f"or side, T_base_camera and table in the program's parameters: {exc}") from exc
        wrist = sorted(str(name)[len("wrist_"):] for name in (parameters.get("wrist_cameras") or {})
                       if str(name).startswith("wrist_"))
        source = json.dumps([boxes["side"], [(p.tolist(), s.tolist()) for p, s in boxes["table"]],
                             camera.tolist(), wrist])
        return {"side": boxes["side"], "table": boxes["table"], "T_base_camera": camera,
                "wrist_camera_sides": wrist, "source": ("parameters", source)}

    def _call(self, method, *args, **kwargs):
        try:
            result = method(*args, **kwargs)
        except PlanningError as exc:
            self.kinematics.robot.results["planning_failure"] = {
                "error": str(exc), "details": exc.details,
            }
            raise
        self.kinematics.robot.results.pop("planning_failure", None)
        return result
