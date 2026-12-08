"""Offline Rizon kinematics in the arm's base frame, independent of the UI/RDK."""

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .transport import ToolError

DEFAULT_URDF = Path(__file__).resolve().parents[1] / "dashboard/assets/robot/urdf/Rizon4s.urdf"


class KinematicsError(ToolError):
    pass


def vector(value, n, name):
    array = np.asarray(value, dtype=float)
    if array.shape != (n,) or not np.isfinite(array).all():
        raise KinematicsError(f"{name} must be a finite ({n},) vector")
    return array.copy()


def transform(value, name="pose"):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise KinematicsError(f"{name} must be a finite 4x4 rigid transform")
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6, rtol=0)):
        raise KinematicsError(f"{name} must contain a proper rotation and homogeneous bottom row")
    return matrix.copy()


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

    def validate_q(self, q, *, bounded=False):
        q = vector(q, self.dof, "q")
        if bounded and (np.any(q < self.lower) or np.any(q > self.upper)):
            raise KinematicsError("q exceeds the URDF joint limits")
        return q

    def _frames_axes(self, q):
        from scipy.spatial.transform import Rotation

        q = self.validate_q(q)
        pose, index = np.eye(4), 0
        frames, axes = {self.base_link: pose.copy()}, []
        for joint in self.joints:
            pose = pose @ joint.origin
            if joint.axis is not None:
                axes.append((pose[:3, 3].copy(), pose[:3, :3] @ joint.axis))
                motion = np.eye(4)
                motion[:3, :3] = Rotation.from_rotvec(joint.axis * q[index]).as_matrix()
                pose = pose @ motion
                index += 1
            frames[joint.child] = pose.copy()
        return frames, axes

    def link_poses(self, q):
        return self._frames_axes(q)[0]

    def fk(self, q, *, tool=None):
        pose = self.link_poses(q)[self.tip_link]
        return pose if tool is None else pose @ transform(tool, "flange-to-TCP")

    def jacobian(self, q, *, tool=None):
        frames, axes = self._frames_axes(q)
        pose = frames[self.tip_link]
        if tool is not None:
            pose = pose @ transform(tool, "flange-to-TCP")
        return np.column_stack([
            np.r_[np.cross(axis, pose[:3, 3] - origin), axis] for origin, axis in axes
        ])

    def _ik_error_jacobian(self, q, target, tool):
        """Pose residual and its analytic derivative (all inputs prevalidated)."""
        from scipy.spatial.transform import Rotation

        frames, axes = self._frames_axes(q)
        pose = frames[self.tip_link] @ tool
        translation = target[:3, 3] - pose[:3, 3]
        rotation = Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T).as_rotvec()
        origins, directions = (np.asarray(part) for part in zip(*axes))
        linear = np.cross(directions, pose[:3, 3] - origins).T
        x, y, z = rotation
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        theta = np.linalg.norm(rotation)
        coefficient = (1 / 12 + theta**2 / 720 if theta < 1e-4 else
                       (1 - 0.5 * theta / np.tan(0.5 * theta)) / theta**2)
        # E = R_target R_current.T; a world-frame angular perturbation acts
        # on E from the right, with the negative sign.
        inverse_right = np.eye(3) + 0.5 * skew + coefficient * (skew @ skew)
        jacobian = np.vstack([-linear, -0.25 * inverse_right @ directions.T])
        return translation, rotation, jacobian

    def ik(self, target, seed, *, tool=None, max_joint_delta=0.75,
           position_tolerance_m=1e-4, orientation_tolerance_rad=1e-3, max_evaluations=300):
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        target = transform(target, "IK target")
        seed = self.validate_q(seed, bounded=True)
        tool = np.eye(4) if tool is None else transform(tool, "flange-to-TCP")
        values = [position_tolerance_m, orientation_tolerance_rad]
        if max_joint_delta is not None:
            values.append(max_joint_delta)
        if not all(np.isfinite(v) and v > 0 for v in values):
            raise KinematicsError("IK distance and tolerances must be finite and positive")
        if not isinstance(max_evaluations, int) or max_evaluations <= 0:
            raise KinematicsError("max_evaluations must be a positive integer")
        lower = self.lower if max_joint_delta is None else np.maximum(self.lower, seed - max_joint_delta)
        upper = self.upper if max_joint_delta is None else np.minimum(self.upper, seed + max_joint_delta)

        # A seven-joint arm has a redundant degree of freedom. Minimizing a
        # six-dimensional residual to machine precision can wander along that
        # nullspace for hundreds of evaluations after the requested pose is
        # already reached. Accept any bounded iterate satisfying BOTH explicit
        # task tolerances; collision checking remains the planner's next step.
        class Reached(Exception):
            def __init__(self, result):
                self.result = result

        evaluations = 0
        cached_q, cached = None, None

        def evaluate(q):
            nonlocal cached_q, cached, evaluations
            if cached_q is None or not np.array_equal(q, cached_q):
                evaluations += 1
                cached_q = q.copy()
                cached = self._ik_error_jacobian(q, target, tool)
            return cached

        def residual(q):
            translation, rotation, _ = evaluate(q)
            position, orientation = float(np.linalg.norm(translation)), float(np.linalg.norm(rotation))
            # Leave tenfold accuracy headroom for sequential Cartesian steps.
            if position <= 0.1 * position_tolerance_m and orientation <= 0.1 * orientation_tolerance_rad:
                raise Reached(IKResult(q.copy(), position, orientation, evaluations))
            return np.r_[translation, 0.25 * rotation]

        def jacobian(q):
            return evaluate(q)[2]

        try:
            solution = least_squares(residual, seed, jac=jacobian, tr_solver="lsmr",
                                     bounds=(lower, upper), max_nfev=max_evaluations,
                                     ftol=1e-10, xtol=1e-10, gtol=1e-10)
        except Reached as reached:
            return reached.result
        position, orientation = (float(np.linalg.norm(v)) for v in evaluate(solution.x)[:2])
        if position > position_tolerance_m or orientation > orientation_tolerance_rad:
            raise KinematicsError(
                f"IK did not reach target within joint/seed bounds: {position:.6g} m, {orientation:.6g} rad"
            )
        return IKResult(solution.x.copy(), position, orientation, evaluations)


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

    def limits(self, side):
        if side not in self.robot.sides:
            raise KinematicsError(f"unknown driven side {side!r}")
        return {"names": self.model.names, "lower": self.model.lower.copy(),
                "upper": self.model.upper.copy(), "velocity": self.model.velocity.copy()}
