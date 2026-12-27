"""How the simulated arms and jaws follow their commands (``dfc_sim_world.drive``)."""

import importlib.util
from pathlib import Path

import numpy as np

_PATH = Path(__file__).resolve().parents[1] / "clients/dfc_sim_world/src/dfc_sim_world/drive.py"
_SPEC = importlib.util.spec_from_file_location("dfc_sim_drive", _PATH)
drive = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(drive)


def _run(d, arms, gaps, steps, tables=None):
    path = []
    for _ in range(steps):
        d.step(arms, gaps, tables)
        path.append((d.arms.copy(), d.gaps.copy()))
    return np.array([a for a, _ in path]), np.array([g for _, g in path])


def test_an_arm_runs_its_joints_on_one_profile_and_stops_on_the_target():
    for dt in (.004, .01):
        d = drive.Drive(np.zeros((1, 2, 7)), np.zeros((1, 1)), dt)
        goal = np.zeros((1, 2, 7))
        goal[0, 1] = np.linspace(-.4, .4, 7)
        arms, _ = _run(d, goal, np.zeros((1, 1)), round(2. / dt))
        moved = arms[:, 0, 1]
        assert np.allclose(moved[-1], goal[0, 1], atol=1e-4) and not arms[:, 0, 0].any()
        assert np.allclose(moved / .4, moved[:, -1:] / .4 * goal[0, 1] / .4, atol=1e-6)     # a straight line
        speed = np.diff(moved[:, -1]) / dt
        assert np.abs(np.diff(speed)).max() / dt < 1.05 * drive.ARM_ACC
        assert moved[:, -1].max() < .4 + 2e-4


def test_a_jaw_waits_then_runs_at_an_even_speed():
    d = drive.Drive(np.zeros((1, 1, 7)), np.full((1, 1), .08), .01)
    _, gaps = _run(d, np.zeros((1, 1, 7)), np.zeros((1, 1)), 100)
    still = int(np.argmax(gaps[:, 0, 0] < .08))
    assert abs(still * .01 - drive.JAW_WAIT_S) <= .011
    assert np.isclose(np.argmax(gaps[:, 0, 0] <= 0) * .01, drive.JAW_WAIT_S + .08 / drive.JAW_SPEED, atol=.02)


def test_a_held_table_does_not_move_on():
    d = drive.Drive(np.zeros((2, 1, 7)), np.full((2, 1), .08), .01)
    arms, gaps = _run(d, np.ones((2, 1, 7)), np.zeros((2, 1)), 60, tables=[1])
    assert not arms[:, 0].any() and (gaps[:, 0] == .08).all()
    assert arms[-1, 1].min() > .1 and gaps[-1, 1, 0] < .08


def test_no_limits_send_everything_at_once():
    d = drive.Drive(np.zeros((1, 1, 7)), np.full((1, 1), .08), .01, arm_acc=0., jaw_speed=0.)
    d.step(np.ones((1, 1, 7)), np.zeros((1, 1)))
    assert (d.arms == 1).all() and (d.gaps == 0).all()
