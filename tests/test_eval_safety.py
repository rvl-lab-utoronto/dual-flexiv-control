"""Eval rollout safety: EEF workspace box, policy-gripper toggle, closed-gripper lock."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.action_execution import ActionExecutor
from dual_flexiv_control.configs import ArmCfg
from dual_flexiv_control.configs import EvalCfg
from dual_flexiv_control.policy import DFCStateActionLayout
from dual_flexiv_control.policy import EvalLoop
from dual_flexiv_control.streams.ring import Samples

_QPOS = SimpleNamespace(kind="qpos", command={"q_d": 7, "dq_d": 7}, streamed=["q_d", "dq_d"])


class _Brain:
    def __init__(self, eef_positions=()):
        self.commands = []
        self.gripper_commands = []
        self._eef = list(eef_positions)

    def observe(self):
        return {}

    def latest(self, name):
        assert name == "left/eef"
        if not self._eef:
            return Samples(np.zeros((0, 7)), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
        pose = np.zeros(7)
        pose[:3] = self._eef.pop(0) if len(self._eef) > 1 else self._eef[0]
        return Samples(pose[None], np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64))

    def command(self, side, setpoint):
        self.commands.append((side, setpoint.copy()))

    def command_gripper(self, side, value):
        self.gripper_commands.append((side, float(value)))


class _Observer:
    def build(self, snapshot):
        return {"observation.state": np.zeros(14), "task": "test"}

    def missing(self, snapshot):
        return []


class _Policy:
    def __init__(self, dim, gripper=0.0):
        self.dim, self.gripper = dim, gripper

    def infer(self, observation):
        chunk = np.zeros((4, self.dim))
        chunk[:, 7] = self.gripper
        chunk[:, 15] = self.gripper
        return chunk


class _StopAfter:
    def __init__(self, n):
        self._n = n

    def is_set(self):
        self._n -= 1
        return self._n < 0

    def set(self):
        self._n = 0


def _loop(brain, **kwargs):
    layout = DFCStateActionLayout.bimanual_qpos()
    return EvalLoop(
        brain, _Observer(), _Policy(layout.dim, kwargs.pop("gripper", 0.0)), layout,
        control_arms={"left": SimpleNamespace(control=_QPOS)}, horizon_arms={},
        frequency_hz=1000.0, num_timesteps=kwargs.pop("num_timesteps", 6), **kwargs,
    )


def test_rollout_ends_when_the_eef_leaves_the_workspace_box():
    inside, outside = (0.4, 0.0, 0.3), (0.4, 0.0, 0.01)
    brain = _Brain([inside, inside, outside])
    loop = _loop(brain, eef_bounds={"left": ([0.1, -0.5, 0.05], [0.8, 0.5, 0.7])})
    loop.run(_StopAfter(100))
    assert loop.timesteps_done == 2
    assert loop.stop_reason.startswith("eef_out_of_bounds: left EEF")
    assert "z=0.010 m < 0.050" in loop.stop_reason


def test_unbounded_rollout_runs_its_horizon():
    loop = _loop(_Brain())
    loop.run(_StopAfter(100))
    assert loop.timesteps_done == 6 and loop.stop_reason is None


def test_ignoring_the_policy_gripper_sends_no_gripper_commands():
    brain = _Brain()
    _loop(brain, gripper=1.0, gripper_sides=set()).run(_StopAfter(100))
    assert brain.commands and not brain.gripper_commands


def test_closed_gripper_lock_holds_the_first_steps_closed():
    layout = DFCStateActionLayout.bimanual_qpos()
    brain = _Brain()
    executor = ActionExecutor(
        brain, layout, {"left": SimpleNamespace(control=_QPOS)},
        gripper_closed_lock_steps=2,
    )
    for _ in range(4):
        executor.step(np.zeros(layout.dim))
    assert [value for _, value in brain.gripper_commands] == [1.0, 1.0, 0.0, 0.0]


def test_closed_gripper_lock_lasts_its_seconds_whatever_the_step_rate():
    """The interpolating eval loops step the executor at the 200 Hz command rate;
    a lock counted in policy steps released ~14x early there."""
    layout = DFCStateActionLayout.bimanual_qpos()
    for step_hz in (15.0, 200.0):
        now = [100.0]
        brain = _Brain()
        executor = ActionExecutor(
            brain, layout, {"left": SimpleNamespace(control=_QPOS)},
            gripper_closed_lock_s=2.0, clock=lambda: now[0],
        )
        closed_until = None
        for i in range(int(4.0 * step_hz)):
            now[0] = 100.0 + i / step_hz
            executor.step(np.zeros(layout.dim))  # the policy says "open" throughout
            if brain.gripper_commands[-1][1] == 1.0:
                closed_until = i / step_hz
        assert closed_until == pytest.approx(2.0, abs=1.5 / step_hz), step_hz
        assert brain.gripper_commands[-1][1] == 0.0


def test_closed_gripper_lock_can_be_restarted_and_is_off_by_default():
    layout = DFCStateActionLayout.bimanual_qpos()
    now = [0.0]
    brain = _Brain()
    executor = ActionExecutor(
        brain, layout, {"left": SimpleNamespace(control=_QPOS)},
        gripper_closed_lock_s=1.0, clock=lambda: now[0],
    )

    def step_at(t):
        now[0] = t
        executor.step(np.zeros(layout.dim))
        return brain.gripper_commands[-1][1]

    assert step_at(0.0) == 1.0 and step_at(5.0) == 0.0  # e.g. waited for a program
    executor.restart_gripper_lock()
    assert step_at(5.5) == 1.0 and step_at(6.1) == 0.0

    plain = _Brain()
    unlocked = ActionExecutor(plain, layout, {"left": SimpleNamespace(control=_QPOS)})
    unlocked.step(np.zeros(layout.dim))
    assert plain.gripper_commands[-1][1] == 0.0


def test_interpolated_rollout_keeps_the_gripper_closed_for_the_whole_lock():
    """Through the real 200 Hz interpolating loop: a 0.4 s lock on a 20 Hz policy.
    Counted in policy steps (8) it released after ~40 ms."""
    import time

    brain = _Brain()
    stamps = []
    record = brain.command_gripper

    def stamped(side, value):
        stamps.append(time.monotonic())
        record(side, value)

    brain.command_gripper = stamped
    layout = DFCStateActionLayout.bimanual_qpos()
    loop = EvalLoop(
        brain, _Observer(), _Policy(layout.dim, 0.0), layout,
        control_arms={"left": SimpleNamespace(control=_QPOS)}, horizon_arms={},
        frequency_hz=20.0, command_frequency_hz=200.0, num_timesteps=16,
        gripper_closed_lock_s=0.4,
    )
    loop.run(_StopAfter(10**9))
    values = [value for _, value in brain.gripper_commands]
    assert len(values) > 100  # stepped at the command rate, not the policy rate
    closed = [t - stamps[0] for t, value in zip(stamps, values) if value == 1.0]
    assert 0.33 <= closed[-1] <= 0.45, closed[-1]
    assert values[-1] == 0.0 and values.index(0.0) == len(closed)  # closed, then released once


def test_eef_bounds_and_gripper_lock_are_validated():
    with pytest.raises(ValueError, match="set together"):
        ArmCfg(serial="x", eval_eef_min=[0, 0, 0])
    with pytest.raises(ValueError, match="strictly below"):
        ArmCfg(serial="x", eval_eef_min=[0, 0, 1], eval_eef_max=[1, 1, 1])
    with pytest.raises(ValueError, match="x, y, z"):
        ArmCfg(serial="x", eval_eef_min=[0, 0], eval_eef_max=[1, 1])
    ArmCfg(serial="x", eval_eef_min=[0, 0, 0], eval_eef_max=[1, 1, 1])
    with pytest.raises(ValueError, match="gripper_closed_lock_s"):
        EvalCfg(num_timesteps=1, gripper_closed_lock_s=-1.0)


def test_session_turns_the_gripper_toggle_into_an_eval_override():
    from dual_flexiv_control.session import SessionDaemon

    ok = {"cmd": "start", "phase": "eval", "task": "t", "ignore_policy_gripper": True}
    assert SessionDaemon._validate_start(ok) is None
    bad = {"cmd": "start", "phase": "collection", "task": "t", "ignore_policy_gripper": True}
    assert "ignore_policy_gripper" in SessionDaemon._validate_start(bad)
