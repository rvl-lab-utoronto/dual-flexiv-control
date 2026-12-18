"""Exercise release geometry with no sensor, robot or customer skill dependencies."""

import numpy as np
import pytest

pytest.importorskip("mujoco")
from dual_flexiv_control.real2sim import reset_design as reset

SCENE = {
    "config": {"block_size": [.15, .05, .03], "block_mass_kg": .12,
               "finger_size": [.009, .0145, .035]},
    "model": {"friction": .10, "by_slot": {}},
}


def _target(slot):
    return {"layer": 1, "slot": slot, "center": np.array([slot * .05, 0., .015]),
            "yaw": np.pi / 2}


def test_sequential_plan_receives_previous_actual_positions():
    calls = []

    def plan(observation, size, layers):
        occupied = [s for (k, s), block in observation["slots"].items() if block]
        calls.append(occupied)
        if occupied:
            assert observation["layers"] == 1
            # The first block has fallen from its initial 17 mm release offset.
            assert observation["slots"][1, 0]["center"][2] == pytest.approx(.015, abs=.0001)
        if len(occupied) == 3:
            return {"status": "built"}
        return {"status": "place", "target": _target([0, 1, -1][len(occupied)])}

    result = reset.trial(SCENE, plan, 1, xy_mm=0, yaw_deg=0, seed=1)
    assert calls == [[], [0], [0, 1], [-1, 0, 1]]
    assert result["passed"] and result["releases"] == 3
    assert [e["slot"] for e in result["events"]] == [0, 1, -1]
    assert np.diff([e["release_s"] for e in result["events"]]) == pytest.approx([.8, .8])


def test_new_body_only_and_initial_collision():
    sim = reset._parked(SCENE, 1)
    assert reset._release(sim, _target(0), 0., 0., 0.) == 0
    assert sim.data.qpos.reshape(-1, 7)[1, 2] == pytest.approx(.032)
    reset._advance(sim, .8)
    old = sim.data.qpos.reshape(-1, 7)[1].copy()
    velocity = sim.data.qvel.reshape(-1, 6)[1]
    velocity[0] = .001
    # A 1 mm inward error exceeds the simulated 0.3 mm lateral seam.
    overlap = reset._release(sim, _target(1), -1., 0., 0.)
    assert overlap == pytest.approx(.7, abs=.01)
    assert reset._release(sim, _target(1), -1., 0., 0., height_m=.034) == 0
    np.testing.assert_array_equal(old, sim.data.qpos.reshape(-1, 7)[1])
    assert velocity[0] == .001


def test_planner_cannot_relocate_a_previously_seated_block():
    with pytest.raises(ValueError, match="occupied"):
        reset.trial(SCENE, lambda *_: {"status": "place", "target": _target(0)}, 1, 0, 0, 0)
