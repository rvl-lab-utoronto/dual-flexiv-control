"""Numerical GPU planning requests. No control channel, file names or executable inputs."""

import numpy as np

from .transport import Endpoint, ToolError


def _finite(value, shape):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ToolError(f"expected finite {shape} array")
    return a


def _pose(value):
    a = _finite(value, (4, 4))
    r = a[:3, :3]
    if (not np.allclose(a[3], [0, 0, 0, 1]) or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
            or np.linalg.det(r) < 0):
        raise ToolError("expected a rigid pose")
    return a


def _boxes(boxes):
    from scipy.spatial.transform import Rotation

    rows = []
    for spec in boxes:
        pose = _pose(spec["pose"])
        size = _finite(spec["size"], (3,))
        if min(size) <= 0:
            raise ToolError("box size must be positive")
        q = np.roll(Rotation.from_matrix(pose[:3, :3]).as_quat(), 1)
        rows.append(np.r_[pose[:3, 3], q, size])
    return np.array(rows, dtype=float).reshape(-1, 10)


def _path(result):
    q = result["q"]
    if q.ndim != 2 or q.shape[1] != 7 or not len(q) or not np.isfinite(q).all():
        raise ToolError("invalid planner joint sequence")
    return result


def _valid(result, length):
    flags = result["valid"]
    if flags.dtype != np.bool_ or flags.shape != (length,):
        raise ToolError("invalid trajectory validation flags")
    return flags


class CuRobo:
    """Offline Rizon proposals. Supply base-frame flange targets, seven radians
    and explicit DFC boxes. Convert TCP targets with target @ inv(T_flange_tcp).
    Recheck against the calibrated rig with robot.planning before any use.
    """

    def __init__(self, url="", *, timeout_s=120):
        self._endpoint = Endpoint(url, "curobo", timeout_s)

    def _request(self, op, start, goals, obstacles, side, attachment=None, **kw):
        arrays = dict(start=_finite(start, (7,)), goals=np.stack([_pose(p) for p in goals]),
                      obstacles=_boxes(obstacles))
        if attachment is not None:
            arrays["spheres"] = attachment["spheres"]
        return self._endpoint.infer(arrays, op=op, side=side, **kw)

    def solve_ik(self, side, start, target, *, obstacles):
        """Return one feasible (7,) joint vector for the flange target or raise ToolError."""
        out = self.batch_grasp_feasibility(side, start, [target], obstacles=obstacles)
        if not out["feasible"][0]:
            raise ToolError("cuRobo found no IK solution")
        return out["q"][0]

    def batch_grasp_feasibility(self, side, start, targets, *, obstacles):
        """Return feasible (N,) and q (N,7) for up to 64 flange poses. Use only feasible rows."""
        out = self._request("ik", start, targets, obstacles, side)
        if (out["feasible"].shape != (len(targets),) or out["feasible"].dtype != np.bool_
                or out["q"].shape != (len(targets), 7)):
            raise ToolError("invalid IK feasibility flags")
        return _path(out)

    def plan_to_pose(self, side, start, target, *, obstacles):
        """Return q (steps,7) and dt in seconds for a collision-aware flange motion proposal."""
        return _path(self._request("pose", start, [target], obstacles, side))

    __call__ = plan_to_pose

    def plan_to_grasp_poses(self, side, start, targets, *, obstacles):
        """Plan to one feasible member of a flange goal set. Returns q, dt and goal_index."""
        return _path(self._request("goalset", start, targets, obstacles, side))

    def plan_with_grasped_object(self, side, start, target, attachment, *, obstacles):
        """Plan with flange-frame attachment spheres. Omit the carried object from static boxes."""
        return _path(self._request("held", start, [target], obstacles, side, attachment))

    def plan_linear(self, side, start, target, *, obstacles):
        """Return untimed q waypoints at up to 5 mm spacing for a constant-orientation translation."""
        return _path(self._request("linear", start, [target], obstacles, side))

    def plan_directed_linear(self, side, start, target, axis, *, obstacles):
        """Return untimed q waypoints along a base-frame direction with fixed orientation."""
        return _path(self._request("linear", start, [target], obstacles, side,
                                   axis=_finite(axis, (3,)).tolist()))

    def plan_grasp_motion(self, side, start, targets, *, obstacles, approach=.06, retract=.06):
        """Approach and retract along negative flange Z. Returns q, dt, goal_index and
        retract_q, retract_dt. Does not actuate a gripper or attach the grasped body.
        """
        return _path(self._request("grasp", start, targets, obstacles, side,
                                   approach=float(approach), retract=float(retract)))

    def validate_joint_trajectory_robot(self, side, q, *, obstacles):
        """Bool per supplied sample for joint limits, self and explicit obstacles. No swept check."""
        result = self._endpoint.infer(dict(q=q, obstacles=_boxes(obstacles)), op="check", side=side)
        return _valid(result, len(q))

    def validate_joint_trajectory_grasped(self, side, q, attachment, *, obstacles):
        """Check samples including the supplied flange-frame attachment spheres."""
        arrays = dict(q=q, obstacles=_boxes(obstacles), spheres=attachment["spheres"])
        return _valid(self._endpoint.infer(arrays, op="check_held", side=side), len(q))

    def cloud_to_attachment(self, points, flange_pose, *, max_spheres=64, margin=.002):
        """Fit at most 64 flange-frame spheres on CPU for use with cuRobo. Supply flange pose."""
        if not 1 <= max_spheres <= 64:
            raise ToolError("cuRobo supports 1..64 spheres")
        from .geometry import RobotGeometry

        return RobotGeometry().cloud_to_attachment(points, flange_pose, max_spheres, margin)


class CuTAMP:
    """Experimental single-arm Rizon pick-and-place task and motion proposals."""

    def __init__(self, url="", *, timeout_s=120):
        self._endpoint = Endpoint(url, "cutamp", timeout_s)

    def plan(self, side, start, objects, surfaces, goals, *, obstacles=(), particles=128, steps=200,
             motion=True):
        """Move cuboids onto surfaces. All inputs are base-frame DFC boxes.
        goals maps object indices to surface indices. Returns satisfying count and,
        with motion=True, concatenated q, dt per segment, segment end offsets
        and gripper events [offset, closed]. Offline only. Never commands the arm.
        """
        arrays = dict(start=_finite(start, (7,)), objects=_boxes(objects), surfaces=_boxes(surfaces),
                      goals=np.asarray(list(goals.items())), obstacles=_boxes(obstacles))
        out = self._endpoint.infer(arrays, side=side, particles=particles, steps=steps, motion=motion)
        return _path(out) if motion and out["satisfying"].item() else out

    __call__ = plan


def check_boxes(rows, maximum=64):
    if rows.ndim != 2 or len(rows) > maximum:
        raise ToolError("invalid box count")
    rows = _finite(rows, (len(rows), 10))
    if not np.allclose(np.linalg.norm(rows[:, 3:7], axis=1), 1) or np.any(rows[:, 7:] <= 0):
        raise ToolError("invalid box quaternion or size")
    return rows
