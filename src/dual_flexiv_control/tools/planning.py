"""Offline single-arm joint planning against the rig's collision scene.

Detours around obstacles come from OMPL (RRT-Connect, then OMPL vertex
reduction); trajectories are timed by TOPP-RA.

``RobotPlanning`` (what programs use) checks against the rig's mesh scene
(``tools/mesh_collision``), built once from the program's calibration: both
arms, the gripper and wrist camera, the pedestal, the static camera and the
table, with the program's own obstacles as task boxes. ``JointPlanner`` alone
falls back to ``CollisionWorld``: URDF convex meshes and boxes in a private
Bullet DIRECT client. Nothing here connects to RDK, cameras or the control channel.
"""

from contextlib import closing, nullcontext
from dataclasses import dataclass
from functools import partial
import json
import logging
import math
import os
import time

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


def _toppra_rows(path, velocity, acceleration, dt, *, gridpoints):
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
    steps = max(1, math.ceil(duration / dt))
    if steps + 1 > 1_000_000:
        raise PlanningError("trajectory would exceed one million samples")
    return np.asarray(trajectory(np.minimum(np.arange(steps + 1) * dt, duration)), dtype=float)


@dataclass(frozen=True)
class JointPlan:
    waypoints: np.ndarray
    velocity_limits: np.ndarray
    acceleration_limits: np.ndarray
    collision_resolution_rad: float
    coverage: dict

    def sample(self, dt):
        """Fixed-dt targets respecting reference velocity/acceleration limits.

        With external collision handling, interpolate the entire path with
        continuous joint velocity and rest only at endpoints. Collision-checked
        paths retain their exact polyline and stops at corners: smoothing them
        would change the geometry that was checked. Every piece is timed by
        TOPP-RA: as fast as the joint velocity and acceleration limits allow,
        with piecewise-constant acceleration. No commands are sent here.
        """
        dt = _positive(dt, "dt")
        if self.coverage.get("self_collision") is False:
            return self._sample_continuous(dt)
        from scipy.interpolate import CubicSpline

        rows = [self.waypoints[0][None].copy()]
        count = 1
        for start, goal in zip(self.waypoints[:-1], self.waypoints[1:]):
            if not np.any(goal != start):
                continue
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
        curve = PchipInterpolator(arc, points, axis=0)
        rows = _toppra_rows(_PathAdapter(curve), self.velocity_limits, self.acceleration_limits, dt,
                            gridpoints=np.unique(np.r_[np.linspace(0.0, 1.0, 101), arc]))
        rows[0], rows[-1] = points[0], points[-1]
        return rows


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
             check_collisions=True, scene=None):
        """A checked joint path from ``start`` to ``goal``: the direct segment, else an OMPL detour.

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
        if not check_collisions:
            # Joint limits are a convex box: the segment between validated
            # endpoints stays inside them. Timing still respects motion limits.
            return JointPlan(np.asarray([start, goal]), velocity, acceleration,
                             resolution, {"self_collision": False, "static_bodies": 0,
                                          "tool_boxes": 0, "clearance_m": None})
        make = scene or partial(CollisionWorld, self.model)
        with closing(make(obstacles=obstacles, other_arms=other_arms, tool_boxes=tool_boxes,
                          clearance_m=clearance_m)) as world:
            deadline = time.monotonic() + timeout

            def valid(q):
                if time.monotonic() > deadline:
                    raise PlanningError("joint planning timed out")
                return world.valid(q)

            def edge(a, b):
                count = max(1, math.ceil(float(np.max(np.abs(b - a))) / resolution))
                return all(valid(a + (b - a) * i / count) for i in range(1, count + 1))

            for name, q in (("start", start), ("goal", goal)):
                if not valid(q):
                    raise _collision_error(world, f"{name} configuration is in collision")

            def result(path):
                return JointPlan(np.asarray(path), velocity.copy(), acceleration.copy(), resolution, world.coverage)

            if edge(start, goal):
                return result([start, goal])
            if not allow_detour:
                raise _collision_error(world, "direct joint segment is in collision")

            return result(self._detour(start, goal, world, deadline, resolution, step, seed))

    def _detour(self, start, goal, world, deadline, resolution, step, seed):
        """A collision-free joint path around obstacles: OMPL RRT-Connect, then OMPL vertex reduction.

        OMPL checks every segment it keeps, tree edges and shortcuts alike, exactly
        as ``plan`` checks the direct one: states ``resolution`` rad apart in the
        largest joint change. Search and vertex reduction share ``deadline``.
        """
        from ompl import base as ob, geometric as og

        _ompl_ready(seed)
        dof = self.model.dof
        space = ob.RealVectorStateSpace(dof)
        bounds = ob.RealVectorBounds(dof)
        for i in range(dof):
            bounds.setLow(i, float(self.model.lower[i]))
            bounds.setHigh(i, float(self.model.upper[i]))
        space.setBounds(bounds)
        setup = og.SimpleSetup(space)
        info = setup.getSpaceInformation()
        failure = []

        def joints(state):
            return np.fromiter((state[i] for i in range(dof)), dtype=float, count=dof)

        def ok(q):
            # Exceptions must not cross into OMPL's C++: keep the first, report it after.
            if failure or time.monotonic() > deadline:
                return False
            try:
                return world.valid(q)
            except Exception as exc:
                failure.append(exc)
                return False

        def segment(a, b):
            count = max(1, math.ceil(float(np.max(np.abs(b - a))) / resolution))
            return all(ok(a + (b - a) * i / count) for i in range(1, count + 1))

        class Segments(ob.MotionValidator):
            def checkMotion(self, a, b, *_):
                return segment(joints(a), joints(b))

        setup.setStateValidityChecker(lambda state: ok(joints(state)))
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

    def cartesian(self, start, target, *, obstacles, tool=None, other_arms=(), tool_boxes=(),
                  translation_step_m=0.005, rotation_step_rad=0.05, resolution_rad=0.025,
                  clearance_m=0.005, timeout_s=10.0, max_velocity=0.2, max_acceleration=0.4,
                  check_collisions=True, scene=None):
        """Interpolated TCP waypoints, sequential IK and checked joint segments.

        No RRT detour is allowed during this move. Cartesian straightness is
        approximated at the requested waypoint resolution. ``scene``: as in
        :meth:`plan`.
        """
        from scipy.spatial.transform import Rotation

        start = self.model.validate_q(start, bounded=True)
        target = transform(target)
        initial = self.model.fk(start, tool=tool)
        delta_p = target[:3, 3] - initial[:3, 3]
        delta_r = Rotation.from_matrix(target[:3, :3] @ initial[:3, :3].T).as_rotvec()
        steps = max(1, math.ceil(np.linalg.norm(delta_p) / _positive(translation_step_m, "translation_step_m")),
                    math.ceil(np.linalg.norm(delta_r) / _positive(rotation_step_rad, "rotation_step_rad")))
        resolution = _positive(resolution_rad, "resolution_rad")
        timeout = _positive(timeout_s, "timeout_s")
        velocity = np.minimum(self.model.velocity, np.full(self.model.dof, _positive(max_velocity, "max_velocity")))
        acceleration = np.full(self.model.dof, _positive(max_acceleration, "max_acceleration"))
        if steps > 10000:
            raise PlanningError("Cartesian path would exceed 10000 waypoints")
        if not isinstance(check_collisions, bool):
            raise PlanningError("check_collisions must be a boolean")
        path = [start]
        make = scene or partial(CollisionWorld, self.model)
        context = (closing(make(obstacles=obstacles, other_arms=other_arms, tool_boxes=tool_boxes,
                                clearance_m=clearance_m))
                   if check_collisions else nullcontext(None))
        with context as world:
            deadline = time.monotonic() + timeout
            if world is not None and not world.valid(start):
                raise _collision_error(world, "start configuration is in collision")
            for fraction in np.arange(1, steps + 1) / steps:
                if time.monotonic() > deadline:
                    raise PlanningError("Cartesian planning timed out")
                pose = np.eye(4)
                pose[:3, 3] = initial[:3, 3] + fraction * delta_p
                pose[:3, :3] = Rotation.from_rotvec(fraction * delta_r).as_matrix() @ initial[:3, :3]
                q = self.model.ik(pose, path[-1], tool=tool).q
                if world is not None:
                    count = max(1, math.ceil(float(np.max(np.abs(q - path[-1]))) / resolution))
                    for u in np.arange(1, count + 1) / count:
                        if time.monotonic() > deadline:
                            raise PlanningError("Cartesian planning timed out")
                        if not world.valid(path[-1] + u * (q - path[-1])):
                            raise _collision_error(world, "Cartesian path is in collision")
                path.append(q)
            coverage = (world.coverage if world is not None else
                        {"self_collision": False, "static_bodies": 0,
                         "tool_boxes": 0, "clearance_m": None})
            return JointPlan(np.asarray(path), velocity, acceleration, resolution, coverage)


#: The least clearance a planned move keeps from everything but the table and the
#: program's task boxes: the pedestal, the static camera and its stand, the other
#: arm and the arm itself, whatever ``clearance_m`` a program asks for.
PLANNING_FLOOR_M = 0.02


class RobotPlanning:
    """Planning for the arms a program drives, against the rig's mesh collision scene.

    The scene (``mesh_collision.rig_for_scene``, the builder the control
    service's workspace gate uses too) comes from the rig calibration file the
    gate is built from, ``robot.workspace_file`` (the skill server sets it from
    the rig config). Only a robot without one (a simulation, a test) uses the
    calibration copy in ``robot.parameters`` (``side``, ``T_base_camera``,
    ``table``, ``wrist_cameras``). It is built once per calibration, set of
    arms and clearance, and kept. Each call then only places

    * the program's ``obstacles`` (a tower, a box) as task boxes: at most 16,
      ``{"pose", "size", "name"?, "ignore_links"?}`` in the arm's base frame;
    * the other arm at its measured joint positions, when the robot drives it
      (else at ``other_arms[0]["q"]`` if a program gives one, else it is left out).

    Every pair but the table and the task boxes keeps at least
    ``PLANNING_FLOOR_M`` (2 cm), whatever ``clearance_m`` asks; the table and
    the task boxes keep ``clearance_m``.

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
            rig = self._rig(side, tuple(sorted(others)), clearance)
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

    def _rig(self, side, others, clearance):
        from .mesh_collision import rig_for_scene

        scene = self._scene()
        key = (side, others, clearance, bool(self.mount), float(self.floor_m), scene["source"])
        rig = self._rigs.get(key)
        if rig is None:
            rig = self._rigs[key] = rig_for_scene(self.kinematics.model, scene, sides=(side, *others),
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
