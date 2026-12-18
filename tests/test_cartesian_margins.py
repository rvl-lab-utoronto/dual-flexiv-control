"""Cartesian geometry reuse and opt-in kinematic guards, no hardware."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dual_flexiv_control.tools.kinematics import KinematicsError
from dual_flexiv_control.tools.planning import JointPlan, JointPlanner, PlanningError


def joints(x=0., y=0., yaw=0.):
    return np.array([x, y, yaw, 0., 0., 0., 0.])


class Arm:
    """Two planar axes, yaw and a redundant joint for interior checks."""
    dof = 7
    velocity = np.ones(7)
    upper = np.ones(7)
    lower = -upper

    def __init__(self):
        self.calls = []
        self.blocked = lambda q: False

    def validate_q(self, q, *, bounded):
        q = np.asarray(q)
        if bounded and (not np.isfinite(q).all() or np.any(abs(q) > self.upper)):
            raise KinematicsError("joint limits")
        return q.copy()

    def fk(self, q, *, tool=None):
        pose = np.eye(4)
        pose[:2, 3] = q[:2] / 20
        pose[:3, :3] = Rotation.from_rotvec([0, 0, q[2]]).as_matrix()
        return pose

    def ik(self, target, seed, *, tool, **kwargs):
        self.calls.append((seed.copy(), kwargs))
        q = joints(*(target[:2, 3]*20), Rotation.from_matrix(target[:3, :3]).as_rotvec()[2])
        return SimpleNamespace(q=self.validate_q(q, bounded=True))

    def jacobian(self, q):
        matrix = np.eye(6, 7)
        if self.blocked(q):
            matrix[0, 0] = 0.
        return matrix


class World:
    def __init__(self, *, obstacles, **kwargs):
        self.obstacles = obstacles
        self.coverage = {"self_collision": True}
        self.last_collision = "box"
        self.last_collision_details = {"name": "box"}

    def valid(self, q):
        return not any(abs(q[0] - x) < .001 for x in self.obstacles)

    def close(self):
        pass


def line(arm, target, *, start=None, obstacles=(), **options):
    return JointPlanner(arm).cartesian(joints() if start is None else start, arm.fk(target),
                                       obstacles=obstacles, scene=World, **options)


def test_return_and_shorter_abort_reuse_only_geometry():
    arm = Arm()
    down = line(arm, joints(), start=joints(.19), max_velocity=.2)
    assert len(arm.calls) == 2
    lift = line(arm, joints(.38), prefix=down.waypoints[::-1], limit_buffer_rad=.12,
                joint_margin_rad=.05, min_singular_value=.02, max_velocity=.5)
    assert len(arm.calls) == 4
    np.testing.assert_array_equal(arm.calls[2][0], joints(.19))
    assert arm.calls[2][1] == {"limit_buffer_rad": .12}
    assert lift.coverage["reused_waypoints"] == 2
    np.testing.assert_array_equal(lift.waypoints[:3], down.waypoints[::-1])
    abort = line(arm, joints(.25), prefix=lift.waypoints, max_velocity=.1)
    assert len(arm.calls) == 5
    np.testing.assert_array_equal(arm.calls[-1][0], joints(.19))
    assert abort.coverage["reused_waypoints"] == 2
    lift.waypoints[:] = 0
    rows = abort.sample(.01)
    np.testing.assert_array_equal(rows[[0, -1]], [joints(), joints(.25)])
    assert np.abs(np.diff(rows, axis=0)).max() <= .001 + 1e-10


def test_rotation_only_can_be_reused_without_any_ik():
    arm = Arm()
    knots = [joints(), joints(yaw=.04), joints(yaw=.08)]
    path = line(arm, knots[-1], prefix=knots)
    assert not arm.calls
    np.testing.assert_array_equal(path.waypoints, knots)


@pytest.mark.parametrize("prefix", [
    [], [joints(.01)], [joints(), joints(.15)], [joints(), joints(.09), joints(.05)],
    [joints(), joints(.05, y=.01)], [joints(), joints(.08, yaw=.01)],
])
def test_reject_mismatched_or_sparse_knots(prefix):
    arm = Arm()
    with pytest.raises(PlanningError, match="Cartesian prefix"):
        line(arm, joints(.2), prefix=prefix)
    assert not arm.calls


def test_reuse_checks_new_obstacles_and_singularity_between_knots_before_solving_tail():
    arm = Arm()
    prefix = [joints(), joints(.1)]
    with pytest.raises(PlanningError, match="in collision"):
        line(arm, joints(.2), prefix=prefix, obstacles=[.05])
    arm.blocked = lambda q: abs(q[0] - .05) < .001
    with pytest.raises(PlanningError, match="singularity"):
        line(arm, joints(.2), prefix=prefix, min_singular_value=.02)
    assert not arm.calls


def test_margin_permits_retreat_from_start_inside_reserve_only():
    arm = Arm()
    start = joints(.94)
    plan = line(arm, joints(.75), start=start, joint_margin_rad=.1)
    assert plan.sample(.01)[:, 0].max() <= start[0]
    with pytest.raises(PlanningError, match="goal configuration.*margin"):
        line(arm, joints(.91), start=start, joint_margin_rad=.1)
    with pytest.raises(PlanningError, match="margin"):
        line(arm, joints(.96), start=start, joint_margin_rad=.1)


def test_reused_knots_must_respect_margin_also_on_redundant_axis():
    arm = Arm()
    start, mid, end = joints(), joints(.1), joints(.2)
    start[-1], mid[-1], end[-1] = .8, .95, .7
    with pytest.raises(PlanningError, match="margin"):
        line(arm, end, start=start, prefix=[start, mid, end], joint_margin_rad=.1)


@pytest.mark.parametrize("option", [
    {"limit_buffer_rad": -.1}, {"joint_margin_rad": -1}, {"joint_margin_rad": 1.0},
    {"joint_margin_rad": np.nan}, {"min_singular_value": 0}, {"min_singular_value": np.inf},
    {"check_collisions": False, "min_singular_value": .02},
    {"check_collisions": False, "prefix": [joints()]},
])
def test_bad_options_are_rejected(option):
    with pytest.raises(PlanningError):
        line(Arm(), joints(.2), **option)


def test_timed_interior_singularity_retries_and_rechecks_fallback(monkeypatch):
    arm = Arm()
    # The timed curve skips the middle knot. Its new edge crosses a singular
    # pose, even though the command rows themselves are all nonsingular.
    mid = joints(.1)
    mid[-1] = .1
    prefix = np.array([joints(), mid, joints(.2)])
    arm.blocked = lambda q: abs(q[0] - .1) < .001 and q[-1] < .01
    path = line(arm, joints(.2), prefix=prefix, min_singular_value=.02)
    monkeypatch.setattr(JointPlan, "_sample_continuous", lambda self, dt: prefix[[0, -1]])
    fallback = path.sample(.01)
    assert np.any(np.all(fallback == mid, axis=1))
    monkeypatch.setattr(JointPlan, "_sample_segments", lambda self, dt: prefix[[0, -1]])
    with pytest.raises(PlanningError, match="sampled path.*singularity"):
        path.sample(.01)
