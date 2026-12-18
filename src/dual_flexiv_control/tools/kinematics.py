"""Offline Rizon kinematics in the arm's base frame, independent of the UI/RDK.

The URDF chain is parsed here for its joints, limits and links; forward
kinematics and Jacobians come from Pinocchio built from the same URDF
(``ArmKinematics.pin_model``), and IK is pink's differential IK on that model.
"""

from dataclasses import dataclass
import math
from pathlib import Path
import threading
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio
from pink import Configuration, solve_ik
from pink.exceptions import PinkError
from pink.limits import ConfigurationLimit
from pink.tasks import FrameTask, PostureTask

from .transport import ToolError

DEFAULT_URDF = Path(__file__).resolve().parents[1] / "dashboard/assets/robot/urdf/Rizon4s.urdf"


class KinematicsError(ToolError):
    pass


def vector(value, n, name):
    array = np.asarray(value, dtype=float)
    if array.shape != (n,) or not np.isfinite(array).all():
        raise KinematicsError(f"{name} must be a finite ({n},) vector")
    return array.copy()


_BOTTOM_ROW = np.array([0.0, 0.0, 0.0, 1.0])
_IDENTITY3 = np.eye(3)


def transform(value, name="pose"):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise KinematicsError(f"{name} must be a finite 4x4 rigid transform")
    rotation = matrix[:3, :3]
    # The same tests as np.allclose/np.isclose with rtol=0 (values are finite), without their overhead.
    if (np.abs(matrix[3] - _BOTTOM_ROW).max() > 1e-8
            or np.abs(rotation.T @ rotation - _IDENTITY3).max() > 1e-6
            or abs(np.linalg.det(rotation) - 1.0) > 1e-6):
        raise KinematicsError(f"{name} must contain a proper rotation and homogeneous bottom row")
    return matrix.copy()


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _origin(element):
    from scipy.spatial.transform import Rotation

    result = np.eye(4)
    if element is not None:
        result[:3, 3] = vector([float(v) for v in element.get("xyz", "0 0 0").split()], 3, "origin xyz")
        rpy = vector([float(v) for v in element.get("rpy", "0 0 0").split()], 3, "origin rpy")
        result[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    return result


@dataclass(frozen=True)
class Joint:
    name: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray | None


@dataclass(frozen=True)
class IKResult:
    q: np.ndarray
    position_error_m: float
    orientation_error_rad: float
    evaluations: int


@dataclass(frozen=True)
class IKGoal:
    """A joint goal for one of several equally good TCP targets (see ``ArmKinematics.nearest_ik``)."""
    q: np.ndarray
    target: int          # index of the target it reaches
    sweep_m: float       # how far the elbow, wrist and TCP travel getting there from the start


#: The posture pull ``nearest_ik`` gives ``ik`` (plain ``ik`` has none by default).
POSTURE_COST = 1e-3

class ArmKinematics:
    """Serial URDF chain, using soft joint bounds when declared by the vendor.

    FK/IK target the flange by default. Supply ``tool`` = flange-to-TCP to work
    with a calibrated TCP. No mount pose or active RDK tool is guessed.
    """

    def __init__(self, urdf=DEFAULT_URDF, *, base_link="base_link", tip_link="flange"):
        self.urdf = Path(urdf).expanduser().resolve(strict=True)
        self.base_link, self.tip_link = base_link, tip_link
        self.root = ET.parse(self.urdf).getroot()
        by_child = {j.find("child").get("link"): j for j in self.root.findall("joint")}
        chain, seen, link = [], set(), tip_link
        while link != base_link:
            if link in seen or link not in by_child:
                raise KinematicsError(f"no serial URDF chain from {base_link} to {tip_link}")
            seen.add(link)
            element = by_child[link]
            chain.append(element)
            link = element.find("parent").get("link")
        self.joints, names, lower, upper, velocity = [], [], [], [], []
        for element in reversed(chain):
            kind = element.get("type")
            if kind not in {"fixed", "revolute"} or element.find("mimic") is not None:
                raise KinematicsError("only fixed and independent bounded revolute joints are supported")
            axis = None
            if kind == "revolute":
                axis_element = element.find("axis")
                axis = vector([float(v) for v in (axis_element.get("xyz") if axis_element is not None else "1 0 0").split()], 3, "joint axis")
                norm = np.linalg.norm(axis)
                if norm == 0:
                    raise KinematicsError("zero joint axis")
                axis /= norm
                limit = element.find("limit")
                if limit is None:
                    raise KinematicsError("revolute joint has no limits")
                lo, hi, speed = [float(limit.get(k, "nan")) for k in ("lower", "upper", "velocity")]
                safety = element.find("safety_controller")
                if safety is not None:
                    lo = max(lo, float(safety.get("soft_lower_limit", lo)))
                    hi = min(hi, float(safety.get("soft_upper_limit", hi)))
                if not np.isfinite([lo, hi, speed]).all() or lo >= hi or speed <= 0:
                    raise KinematicsError("invalid URDF joint limits")
                names.append(element.get("name"))
                lower.append(lo)
                upper.append(hi)
                velocity.append(speed)
            self.joints.append(Joint(
                element.get("name"), element.find("parent").get("link"),
                element.find("child").get("link"), _origin(element.find("origin")), axis,
            ))
        self.names = tuple(names)
        self.dof = len(names)
        if self.dof == 0:
            raise KinematicsError("chain has no movable joints")
        self.lower, self.upper, self.velocity = map(np.asarray, (lower, upper, velocity))
        self._build_pinocchio()

    def _build_pinocchio(self):
        model = pinocchio.buildModelFromUrdf(str(self.urdf))
        others = [model.getJointId(name) for name in model.names[1:] if name not in self.names]
        if others:
            model = pinocchio.buildReducedModel(model, others, pinocchio.neutral(model))
        if tuple(model.names[1:]) != self.names or model.nq != self.dof or model.nv != self.dof:
            raise KinematicsError(f"Pinocchio's joints {tuple(model.names[1:])} differ from the URDF chain {self.names}")
        self.pin_model = model
        self._frames = {}
        for link in (self.base_link, *(joint.child for joint in self.joints)):
            frame = model.getFrameId(link, pinocchio.FrameType.BODY)
            if frame >= model.nframes:
                raise KinematicsError(f"Pinocchio has no frame for link {link!r}")
            self._frames[link] = frame
        self._tip = self._frames[self.tip_link]
        self._local = threading.local()
        self._tools = {}
        data = self._data()
        pinocchio.framesForwardKinematics(model, data, pinocchio.neutral(model))
        base = data.oMf[self._frames[self.base_link]].homogeneous
        # The model frame is the URDF root; poses are reported in base_link.
        self._base_inverse = None if np.allclose(base, np.eye(4), atol=1e-12) else np.linalg.inv(base)

    def __getstate__(self):
        state = self.__dict__.copy()
        for name in ("pin_model", "_frames", "_tip", "_local", "_base_inverse", "_tools"):
            state.pop(name, None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._build_pinocchio()

    def _data(self):
        """Pinocchio workspace, one per thread (``pinocchio.Data`` is not shareable)."""
        data = getattr(self._local, "data", None)
        if data is None:
            data = self._local.data = self.pin_model.createData()
        return data

    def _ik_state(self):
        """Per-thread pink IK: its own model copy (joint bounds change per call), data, limit and task."""
        state = getattr(self._local, "ik", None)
        if state is None:
            model = self.pin_model.copy()
            state = self._local.ik = (model, model.createData(), ConfigurationLimit(model),
                                      FrameTask(self.tip_link, position_cost=1.0, orientation_cost=0.25))
        return state

    def _tool(self, tool):
        """Validated flange-to-TCP transform; tools already checked are looked up, not rechecked."""
        if tool is None:
            return None
        array = np.asarray(tool, dtype=float)
        key = array.tobytes() if array.shape == (4, 4) else None
        checked = self._tools.get(key)
        if checked is None:
            checked = transform(array, "flange-to-TCP")
            checked.setflags(write=False)
            if key is not None and len(self._tools) < 64:
                self._tools[key] = checked
        return checked

    def frame_id(self, link):
        """Pinocchio frame id of a link of this chain (``pin_model`` BODY frame)."""
        try:
            return self._frames[link]
        except KeyError:
            raise KinematicsError(f"{link!r} is not a link of this chain") from None

    def _in_base(self, pose):
        return pose if self._base_inverse is None else self._base_inverse @ pose

    def validate_q(self, q, *, bounded=False):
        q = vector(q, self.dof, "q")
        if bounded and (np.any(q < self.lower) or np.any(q > self.upper)):
            raise KinematicsError("q exceeds the URDF joint limits")
        return q

    def link_poses(self, q):
        q = self.validate_q(q)
        data = self._data()
        pinocchio.framesForwardKinematics(self.pin_model, data, q)
        return {link: self._in_base(data.oMf[frame].homogeneous) for link, frame in self._frames.items()}

    def fk(self, q, *, tool=None):
        """Base-frame pose of the flange by default. Pass the flange-to-TCP
        transform as ``tool`` for the tool center point pose."""
        q = self.validate_q(q)
        data = self._data()
        pinocchio.forwardKinematics(self.pin_model, data, q)
        pose = self._in_base(pinocchio.updateFramePlacement(self.pin_model, data, self._tip).homogeneous)
        return pose if tool is None else pose @ self._tool(tool)

    def _tcp_jacobian(self, q, tool):
        """TCP pose and its 6x7 Jacobian [linear; angular] in the base frame (prevalidated inputs)."""
        data = self._data()
        pinocchio.computeJointJacobians(self.pin_model, data, q)
        flange = self._in_base(pinocchio.updateFramePlacement(self.pin_model, data, self._tip).homogeneous)
        jacobian = pinocchio.getFrameJacobian(self.pin_model, data, self._tip, pinocchio.LOCAL_WORLD_ALIGNED)
        if self._base_inverse is not None:
            rotation = self._base_inverse[:3, :3]
            jacobian = np.vstack([rotation @ jacobian[:3], rotation @ jacobian[3:]])
        pose = flange @ tool
        # v_tcp = v_flange + w x r, r from the flange origin to the TCP.
        jacobian[:3] -= _skew(pose[:3, 3] - flange[:3, 3]) @ jacobian[3:]
        return pose, jacobian

    def jacobian(self, q, *, tool=None):
        q = self.validate_q(q)
        return self._tcp_jacobian(q, np.eye(4) if tool is None else self._tool(tool))[1]

    #: Joints whose signs are the arm's configuration: shoulder, elbow and wrist, the
    #: pitch joints of this 7-joint arm (as KUKA's Status bits are the iiwa's A2, A4, A6).
    #: Changing one swings the arm through a singularity to its mirror posture.
    CONFIGURATION_JOINTS = (1, 3, 5)
    #: Links whose travel, with the TCP's, is the cost of a joint move.
    SWEEP_LINKS = ("link4", "link6")

    def ik(self, target, seed, *, tool=None, max_joint_delta=0.75,
           position_tolerance_m=1e-4, orientation_tolerance_rad=1e-3, max_evaluations=300,
           posture_cost=0.0, limit_buffer_rad=0.0):
        """Solve for a base-frame pose from ``seed`` and return an IKResult with joints in ``.q``.

        With ``tool=None``, ``target`` is the flange pose. For a TCP target pass
        ``tool=robot.parameters["T_flange_tcp"]``. Use the same tool with FK.

        pink's differential IK (a small QP per step, joint bounds as hard
        constraints) from the seed, one step per evaluation, until the TCP is
        within a tenth of both tolerances. Bounds are the joint limits and,
        with ``max_joint_delta``, that distance from the seed. It gives up when
        the error stops falling (a bound or the reach is in the way) or after
        ``max_evaluations`` steps.

        ``posture_cost`` (default 0: none; ``nearest_ik`` uses ``POSTURE_COST``)
        adds pink's posture task toward the seed: the
        arm's redundant direction, which the TCP target leaves free, is pulled
        back to the seed instead of drifting. Near the target (or when the two
        tasks stall each other) the posture task is dropped and the TCP task
        alone finishes, so it never holds the TCP off the target.

        ``limit_buffer_rad`` adds a soft preference for staying this far from
        either joint limit (zero disables it). The seed distance bound does
        not define a joint limit. Both secondary tasks yield to pose accuracy.
        """
        target = transform(target, "IK target")
        seed = self.validate_q(seed, bounded=True)
        tool = np.eye(4) if tool is None else self._tool(tool)
        values = [position_tolerance_m, orientation_tolerance_rad]
        if max_joint_delta is not None:
            values.append(max_joint_delta)
        if not all(np.isfinite(v) and v > 0 for v in values):
            raise KinematicsError("IK distance and tolerances must be finite and positive")
        if not isinstance(max_evaluations, int) or max_evaluations <= 0:
            raise KinematicsError("max_evaluations must be a positive integer")
        posture_cost = float(posture_cost or 0.0)
        if not np.isfinite(posture_cost) or posture_cost < 0:
            raise KinematicsError("posture_cost must be finite and not negative")
        if not isinstance(limit_buffer_rad, (float, int, np.floating, np.integer)) or \
                not math.isfinite(limit_buffer_rad) or limit_buffer_rad < 0:
            raise KinematicsError("limit_buffer_rad must be finite and nonnegative")
        model, data, limit, task = self._ik_state()
        model.lowerPositionLimit = self.lower if max_joint_delta is None else np.maximum(self.lower, seed - max_joint_delta)
        model.upperPositionLimit = self.upper if max_joint_delta is None else np.minimum(self.upper, seed + max_joint_delta)
        flange_target = target @ np.linalg.inv(tool)
        if self._base_inverse is not None:
            flange_target = np.linalg.inv(self._base_inverse) @ flange_target
        task.set_target(pinocchio.SE3(flange_target))
        configuration = Configuration(model, data, seed, copy_data=False)
        posture = None
        if posture_cost > 0:
            posture = PostureTask(cost=posture_cost)
            posture.set_target(seed.copy())
        margin = None
        if limit_buffer_rad > 0:
            buffer = np.minimum(limit_buffer_rad, (self.upper - self.lower) / 2)
            inner_lower, inner_upper = self.lower + buffer, self.upper - buffer
            # Stronger than the default seed pull, weak relative to the frame task.
            margin = PostureTask(cost=1e-2)

        def errors():
            pose = self._in_base(data.oMf[self._tip].homogeneous) @ tool
            return (float(np.linalg.norm(target[:3, 3] - pose[:3, 3])),
                    float(np.linalg.norm(pinocchio.log3(target[:3, :3] @ pose[:3, :3].T))))

        position, orientation = errors()
        best = (seed, position, orientation)
        history = [position + 0.25 * orientation]
        evaluations = 0
        while (position > 0.1 * position_tolerance_m or orientation > 0.1 * orientation_tolerance_rad) \
                and evaluations < max_evaluations:
            tasks = [task] if posture is None else [task, posture]
            if margin is not None:
                # The inward displacement is the negative gradient of half
                # the squared distance to the buffered joint box. Limit its
                # size for short Cartesian steps (one radian per metre of
                # initial weighted pose error), preserving the gradient direction.
                q = configuration.q
                inward = np.clip(q, inner_lower, inner_upper) - q
                largest = np.abs(inward).max()
                if largest > 0:
                    margin.set_target(q + inward * min(1.0, history[0] / largest))
                    tasks.append(margin)
            try:
                velocity = solve_ik(configuration, tasks, 1.0, solver="daqp", limits=[limit])
            except PinkError:
                break
            configuration.integrate_inplace(velocity, 1.0)
            evaluations += 1
            position, orientation = errors()
            if position + 0.25 * orientation < best[1] + 0.25 * best[2]:
                best = (configuration.q.copy(), position, orientation)
            history.append(position + 0.25 * orientation)
            # The error fell less than 1 % over the last 10 steps: a bound or the reach is in the way.
            stalled = len(history) > 10 and history[-1] > 0.99 * history[-11]
            if len(tasks) > 1 and (stalled or (position < 10 * position_tolerance_m
                                              and orientation < 10 * orientation_tolerance_rad)):
                posture, margin, history = None, None, [history[-1]]  # the TCP task alone finishes
                continue
            if stalled:
                break
        q, position, orientation = best
        if position > position_tolerance_m or orientation > orientation_tolerance_rad:
            raise KinematicsError(
                f"IK did not reach target within joint/seed bounds: {position:.6g} m, {orientation:.6g} rad"
            )
        return IKResult(np.asarray(q, dtype=float).copy(), position, orientation, evaluations)

    def configuration(self, q, *, tolerance_rad=0.05):
        """The arm's configuration at ``q``: the signs (-1, 0, 1) of the shoulder, elbow and
        wrist joints (``CONFIGURATION_JOINTS``); 0 within ``tolerance_rad`` of straight."""
        q = self.validate_q(q)
        return tuple(0 if abs(float(q[i])) < tolerance_rad else int(np.sign(q[i]))
                     for i in self.CONFIGURATION_JOINTS)

    def same_configuration(self, a, b, *, tolerance_rad=0.05):
        """Whether ``a`` and ``b`` are one configuration (a joint near straight matches either sign)."""
        return all(x == y or x == 0 or y == 0 for x, y in
                   zip(self.configuration(a, tolerance_rad=tolerance_rad),
                       self.configuration(b, tolerance_rad=tolerance_rad)))

    def sweep(self, a, b, *, tool=None, samples=16):
        """How far the elbow, the wrist and the TCP travel on the straight joint move
        ``a -> b``, summed [m]: what the move costs in space, where a joint distance
        weighs a shoulder turn (which swings the whole arm) like a wrist turn."""
        a, b = self.validate_q(a), self.validate_q(b)
        if not isinstance(samples, int) or samples < 1:
            raise KinematicsError("samples must be a positive integer")
        tool = np.eye(4) if tool is None else self._tool(tool)
        points = []
        for u in np.linspace(0.0, 1.0, samples + 1):
            poses = self.link_poses(a + (b - a) * u)
            points.append([poses[link][:3, 3] for link in self.SWEEP_LINKS]
                          + [(poses[self.tip_link] @ tool)[:3, 3]])
        points = np.asarray(points)
        return float(np.linalg.norm(np.diff(points, axis=0), axis=2).sum())

    def nearest_ik(self, targets, start, *, tool=None, spread_rad=0.5, keep_configuration=True,
                   max_joint_delta=None, max_evaluations=600, posture_cost=None, **kwargs):
        """Joint goals for ``targets``, the cheapest move from ``start`` first.

        ``targets``: a TCP pose, or a list of poses that are equally good (a
        parallel gripper turned half a turn grips the same). The usual way to pick
        a goal for a redundant arm: IK seeded at the present joints, with a
        posture pull back to them, and at the present joints with each roll joint
        (1, 3, 5, 7) turned ``spread_rad`` either way, seeds that keep the
        configuration; with ``keep_configuration`` only solutions in ``start``'s
        configuration (``same_configuration``) are kept, never a flipped shoulder,
        elbow or wrist; distinct solutions are ranked by ``sweep`` from ``start``.
        An empty list: no solution in this configuration.
        """
        start = self.validate_q(start, bounded=True)
        poses = np.asarray(targets, dtype=float)
        poses = [poses] if poses.shape == (4, 4) else list(poses)
        if not poses:
            raise KinematicsError("nearest_ik needs at least one target")
        seeds = [start]
        for joint in (0, 2, 4, 6):
            for sign in (1.0, -1.0):
                seed = start.copy()
                seed[joint] = np.clip(seed[joint] + sign * spread_rad, self.lower[joint] + 0.02,
                                      self.upper[joint] - 0.02)
                if float(np.max(np.abs(seed - start))) > 1e-6:
                    seeds.append(seed)
        found = []
        for index, pose in enumerate(poses):
            kept = []
            for seed in seeds:
                try:
                    q = self.ik(pose, seed, tool=tool, max_joint_delta=max_joint_delta,
                                max_evaluations=max_evaluations,
                                posture_cost=POSTURE_COST if posture_cost is None else posture_cost,
                                **kwargs).q
                except KinematicsError:
                    continue
                if keep_configuration and not self.same_configuration(start, q):
                    continue
                if all(float(np.max(np.abs(q - other))) > 0.05 for other in kept):
                    kept.append(q)
            found += [IKGoal(q, index, self.sweep(start, q, tool=tool)) for q in kept]
        return sorted(found, key=lambda goal: goal.sweep_m)


class RobotKinematics:
    """Policy facade: measured joints are the default FK input and IK seed."""

    def __init__(self, robot, model):
        self.robot, self.model = robot, model

    def _q(self, side, q):
        if side not in self.robot.sides:
            raise KinematicsError(f"unknown driven side {side!r}; available: {self.robot.sides}")
        return self.robot.q(side) if q is None else q

    def fk(self, side, q=None, *, tool=None):
        return self.model.fk(self._q(side, q), tool=tool)

    def jacobian(self, side, q=None, *, tool=None):
        return self.model.jacobian(self._q(side, q), tool=tool)

    def ik(self, side, target, seed=None, **kwargs):
        return self.model.ik(target, self._q(side, seed), **kwargs)

    def nearest_ik(self, side, targets, start=None, **kwargs):
        """``ArmKinematics.nearest_ik`` from ``start`` (default: the measured joints)."""
        return self.model.nearest_ik(targets, self._q(side, start), **kwargs)

    def configuration(self, side, q=None, **kwargs):
        return self.model.configuration(self._q(side, q), **kwargs)

    def same_configuration(self, side, q, start=None, **kwargs):
        return self.model.same_configuration(self._q(side, start), q, **kwargs)

    def sweep(self, side, goal, start=None, **kwargs):
        """How far the elbow, wrist and TCP travel from ``start`` (default: measured) to ``goal``."""
        return self.model.sweep(self._q(side, start), goal, **kwargs)

    def limits(self, side):
        if side not in self.robot.sides:
            raise KinematicsError(f"unknown driven side {side!r}")
        return {"names": self.model.names, "lower": self.model.lower.copy(),
                "upper": self.model.upper.copy(), "velocity": self.model.velocity.copy()}
