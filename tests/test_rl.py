"""Hardware-free tests for the policy-rate RL export API."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from dual_flexiv_control.policy import DFCStateActionLayout
from dual_flexiv_control.policy import EvalLoop
from dual_flexiv_control.policy import RLStepBuilder
from dual_flexiv_control.streams.ring import Samples


def _samples(value, timestamp_ns: int) -> Samples:
    array = np.asarray(value, dtype=np.float64).reshape(1, -1)
    return Samples(
        data=array,
        t_ns=np.array([timestamp_ns], dtype=np.int64),
        seq=np.array([0], dtype=np.int64),
    )


def _snapshot(offset: float = 0.0) -> dict[str, Samples]:
    snapshot = {}
    for side_index, side in enumerate(("left", "right")):
        base = offset + 10.0 * side_index
        snapshot[f"{side}/q"] = _samples(np.arange(7) + base, 10 + side_index)
        snapshot[f"{side}/dq"] = _samples(np.arange(7) + base + 20, 12 + side_index)
        snapshot[f"{side}/tau_ext"] = _samples(
            np.arange(7) + base + 40, 14 + side_index
        )
    return snapshot


def test_rl_step_builder_exports_canonical_values_and_zero_reward():
    builder = RLStepBuilder(["right", "left"])
    source_action = np.arange(16, dtype=np.float64)

    step = builder.build(
        _snapshot(),
        source_action,
        inference_index=3,
        chunk_step=2,
        step_index=7,
        truncated=True,
        timestamp_ns=99,
    )

    assert builder.sides == ("left", "right")
    assert builder.stream_names == (
        "left/q", "left/dq", "right/q", "right/dq",
        "left/tau_ext", "right/tau_ext",
    )
    np.testing.assert_array_equal(step.proprio["left"]["q"], np.arange(7))
    np.testing.assert_array_equal(
        step.external_torque["right"], np.arange(7) + 50
    )
    np.testing.assert_array_equal(step.action, source_action)
    assert step.action.dtype == np.float32
    assert step.reward == np.float32(0.0)
    assert step.timestamp_ns == 99
    assert step.sensor_timestamps_ns["right/tau_ext"] == 15
    assert step.step_index == 7
    assert step.terminated is False
    assert step.truncated is True

    source_action[:] = -1
    assert step.action[0] == 0
    exported = step.to_dict()
    exported["proprio"]["left"]["q"][0] = -1
    assert step.proprio["left"]["q"][0] == 0


def test_rl_step_builder_rejects_missing_physical_data():
    snapshot = _snapshot()
    del snapshot["right/tau_ext"]

    with pytest.raises(ValueError, match="right/tau_ext"):
        RLStepBuilder(["left", "right"]).build(
            snapshot,
            np.zeros(16),
            inference_index=1,
            chunk_step=0,
            step_index=0,
        )


def test_eval_loop_emits_one_rl_step_per_exact_policy_action():
    layout = DFCStateActionLayout.bimanual_qpos()

    class Brain:
        def __init__(self):
            self.observations = 0

        def observe(self):
            snapshot = _snapshot(float(self.observations))
            self.observations += 1
            return snapshot

        def command(self, side, setpoint):
            raise AssertionError("dry-run loop must not command an arm")

    class Observer:
        def build(self, snapshot):
            return {"observation.state": np.zeros(14, dtype=np.float32)}

        def missing(self, snapshot):
            return []

    class Policy:
        def infer(self, observation):
            first = np.arange(layout.dim, dtype=np.float64)
            return np.stack([first, first + 100])

    steps = []
    loop = EvalLoop(
        Brain(),
        Observer(),
        Policy(),
        layout,
        control_arms={},
        frequency_hz=10_000,
        num_timesteps=2,
        horizon_arms={},
        on_rl_step=steps.append,
    )

    loop.run(threading.Event())

    assert len(steps) == 2
    assert [step.step_index for step in steps] == [0, 1]
    assert [step.chunk_step for step in steps] == [0, 1]
    assert [step.truncated for step in steps] == [False, True]
    np.testing.assert_array_equal(
        steps[0].action,
        np.array([*range(7), 1, *range(8, 15), 1], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        steps[1].action,
        np.array([*range(100, 107), 1, *range(108, 115), 1], dtype=np.float32),
    )
    np.testing.assert_array_equal(steps[0].proprio["left"]["q"], np.arange(7))
    np.testing.assert_array_equal(
        steps[1].proprio["left"]["q"], np.arange(7) + 1
    )
    assert all(step.reward == 0.0 for step in steps)
