"""IK goal choice for the redundant arm (tools/kinematics): posture pull, configuration, sweep."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pinocchio")

from dual_flexiv_control.tools.kinematics import POSTURE_COST, ArmKinematics  # noqa: E402

HOME = np.array([0.6748, -0.3434, -0.3390, 1.9240, 0.0985, 0.6357, -1.0757])   # the right arm's task home
ELBOW_FLIPPED = np.array([1.56, -2.24, 1.37, -1.03, -1.57, -0.20, 2.08])        # reached on 2026-12-11
HALF_TURN = np.diag([-1.0, -1.0, 1.0, 1.0])                                     # about the tool's z


@pytest.fixture(scope="module")
def arm():
    return ArmKinematics()


def test_posture_keeps_the_redundant_joint_near_the_seed_and_still_reaches(arm):
    rng = np.random.default_rng(3)
    with_posture, without = [], []
    for _ in range(12):
        goal = np.clip(HOME + rng.uniform(-0.35, 0.35, 7), arm.lower + 0.1, arm.upper - 0.1)
        target = arm.fk(goal)
        a = arm.ik(target, HOME, max_joint_delta=None, posture_cost=POSTURE_COST)
        b = arm.ik(target, HOME, max_joint_delta=None)          # plain ik: no posture term
        assert a.position_error_m <= 1e-4 and a.orientation_error_rad <= 1e-3
        with_posture.append(np.linalg.norm(a.q - HOME))
        without.append(np.linalg.norm(b.q - HOME))
    assert np.mean(with_posture) <= np.mean(without) + 1e-6


def test_configuration_is_the_shoulder_elbow_and_wrist_signs(arm):
    assert arm.configuration(HOME) == (-1, 1, 1)
    assert arm.configuration(ELBOW_FLIPPED) == (-1, -1, -1)
    assert not arm.same_configuration(HOME, ELBOW_FLIPPED)
    straight = HOME.copy()
    straight[5] = 0.01
    assert arm.configuration(straight)[2] == 0 and arm.same_configuration(straight, ELBOW_FLIPPED * [1, 1, 1, -1, 1, 1, 1])


def test_sweep_is_zero_standing_still_and_counts_a_shoulder_swing_more(arm):
    assert arm.sweep(HOME, HOME) == pytest.approx(0.0)
    shoulder, wrist = HOME.copy(), HOME.copy()
    shoulder[0] += 0.5
    wrist[6] += 0.5
    assert arm.sweep(HOME, shoulder) > 5 * arm.sweep(HOME, wrist)


def test_nearest_ik_never_flips_the_arm(arm):
    goals = arm.nearest_ik(arm.fk(ELBOW_FLIPPED), HOME)
    assert all(arm.same_configuration(HOME, g.q) for g in goals)
    assert all(np.linalg.norm(arm.fk(g.q)[:3, 3] - arm.fk(ELBOW_FLIPPED)[:3, 3]) < 1e-3 for g in goals)


def test_nearest_ik_takes_the_cheaper_of_two_equal_grips(arm):
    near = HOME + np.array([0.1, -0.2, 0.05, -0.2, 0.0, 0.15, 0.3])
    pose = arm.fk(near)
    goals = arm.nearest_ik([pose @ HALF_TURN, pose], HOME)
    assert goals and goals[0].target == 1
    assert [g.sweep_m for g in goals] == sorted(g.sweep_m for g in goals)
    assert abs(goals[0].q[6] - HOME[6]) < 1.0
    np.testing.assert_allclose(arm.fk(goals[0].q), pose, atol=2e-3)
