"""The admittance example: pure arithmetic, checked without a robot."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import rizon4s_kinematics as kin  # noqa: E402
from compliant import Admittance  # noqa: E402

Q = np.array([0.556, -0.709, 0.027, 1.878, -0.871, 0.672, 0.0])
TCP = (0.0, 0.0, 0.15)
DT = 0.01


def _run(arm, force, seconds):
    for _ in range(int(seconds / DT)):
        arm.step(np.asarray(force, dtype=float), DT)
    return arm


def test_jacobian_matches_finite_differences():
    jac = kin.jacobian(Q, TCP)
    for i in range(kin.DOF):
        d = np.zeros(kin.DOF)
        d[i] = 1e-6
        numeric = (kin.fk(Q + d, TCP)[0] - kin.fk(Q - d, TCP)[0]) / 2e-6
        assert np.allclose(jac[:3, i], numeric, atol=1e-8)


def test_no_motion_inside_the_deadband():
    arm = _run(Admittance(Q, tcp_offset=TCP), [3.0, 0.0, 0.0], 2.0)
    assert np.abs(arm.q - Q).max() < 1e-9


@pytest.mark.parametrize("direction", [[1, 0, 0], [0, -1, 0], [0, 0, 1], [0.6, 0.0, -0.8]])
def test_the_tool_moves_the_way_it_is_pushed_and_keeps_its_orientation(direction):
    direction = np.asarray(direction, dtype=float)
    arm = _run(Admittance(Q, tcp_offset=TCP), 10.0 * direction, 1.5)
    moved = arm.displacement()
    assert 0.03 < np.linalg.norm(moved) < 0.15
    assert moved @ direction / np.linalg.norm(moved) > 0.995
    assert np.linalg.norm(kin.rot_to_vec(arm.r0 @ kin.fk(arm.q, TCP)[1].T)) < np.radians(0.5)


def test_it_stays_where_it_is_left():
    arm = _run(Admittance(Q, tcp_offset=TCP), [10.0, 0.0, 0.0], 1.0)
    left_at = arm.displacement()
    _run(arm, [0.0, 0.0, 0.0], 2.0)
    assert np.linalg.norm(arm.displacement() - left_at) < 0.003


def test_speed_and_reach_limits_hold_under_a_hard_push():
    arm = Admittance(Q, tcp_offset=TCP, max_speed=0.10, max_reach=0.15)
    previous = arm.displacement()
    for _ in range(600):
        arm.step(np.array([35.0, 0.0, 0.0]), DT)
        now = arm.displacement()
        assert np.linalg.norm(now - previous) / DT <= 0.10 * 1.05
        previous = now
    assert 0.14 < np.linalg.norm(arm.displacement()) < 0.155
    _run(arm, [-10.0, 0.0, 0.0], 1.0)  # and it can be pushed back in
    assert np.linalg.norm(arm.displacement()) < 0.13


def test_joint_range_and_lead_limits():
    low, high = Q - 0.12, Q + 0.12
    arm = _run(Admittance(Q, tcp_offset=TCP, joint_limits=(low, high), limit_margin=0.1,
                          max_reach=0.3), [30.0, 0.0, 0.0], 3.0)
    assert np.all(arm.q >= low + 0.1 - 1e-9) and np.all(arm.q <= high - 0.1 + 1e-9)
    stuck = Admittance(Q, tcp_offset=TCP, max_lead=0.05)
    for _ in range(300):  # the real arm never moves
        target = stuck.step(np.array([30.0, 0.0, 0.0]), DT, q_measured=Q)
    assert np.abs(target - Q).max() <= 0.05 + 1e-9


def _run_twist(arm, torque, seconds):
    for _ in range(int(seconds / DT)):
        arm.step(np.zeros(3), DT, torque=np.asarray(torque, dtype=float))
    return arm


def test_no_turning_inside_the_torque_deadband():
    arm = _run_twist(Admittance(Q, tcp_offset=TCP), [0.0, 0.0, 1.0], 2.0)
    assert arm.turned() < 1e-6


@pytest.mark.parametrize("axis", [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0, 0, -1.0]])
def test_a_twist_turns_the_tool_about_its_axis_in_place(axis):
    axis = np.asarray(axis)
    arm = _run_twist(Admittance(Q, tcp_offset=TCP), 3.5 * axis, 1.0)
    turn = kin.rot_to_vec(kin.fk(arm.q, TCP)[1] @ arm.r0.T)
    expected = (3.5 - 1.5) / 10.0 * 1.0
    assert abs(np.linalg.norm(turn) - expected) < 0.03
    assert turn @ axis / np.linalg.norm(turn) > 0.99
    assert np.linalg.norm(arm.displacement()) < 0.005
    turned = arm.turned()
    _run_twist(arm, [0.0, 0.0, 0.0], 1.0)  # released: stays turned
    assert abs(arm.turned() - turned) < 0.01


def test_turn_rate_scales_with_torque_and_respects_its_limits():
    slow = _run_twist(Admittance(Q, tcp_offset=TCP), [0, 0, 2.5], 0.5).turned()
    fast = _run_twist(Admittance(Q, tcp_offset=TCP), [0, 0, 4.5], 0.5).turned()
    assert 2.5 < fast / slow < 3.5
    arm = Admittance(Q, tcp_offset=TCP, max_turn_speed=0.6, max_turn=0.5)
    for _ in range(300):
        before = arm.turned()
        arm.step(np.zeros(3), DT, torque=np.array([0.0, 0.0, 30.0]))
        assert arm.turned() - before <= 0.6 * DT * 1.2 + 1e-6
    assert arm.turned() <= 0.5 + 0.02
