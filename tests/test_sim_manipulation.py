"""Free contact dynamics with a scripted TCP, independent of any real robot."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from dual_flexiv_control.real2sim.manipulation import TAU_S, Manipulation, Simulation
from dual_flexiv_control.real2sim.preview import preview

PARAMETERS = {"table": {"size": [1.6, .96, .1]}, "gripper_max_open_m": .1,
              "block_size_m": [.15, .05, .03]}
BLOCK = [0., 0., .015, 0.]


def pose(height, u=0., v=0., side="right"):
    tcp = np.eye(4)
    tcp[:3, :3] = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
    tcp[:3, 3] = u, v, height
    return {side: tcp}


@pytest.mark.parametrize("release,retained", [(.55, True), (.30, False)])
def test_loaded_gap_and_release_change_the_outcome(release, retained):
    world = Manipulation(PARAMETERS, [BLOCK], pose(.015), .1, .01)
    for _ in range(80):
        world.advance(pose(.015), 1.)
    assert world.width == pytest.approx(.05, abs=.001)
    for height in np.linspace(.015, .105, 90):
        world.advance(pose(height), 1.)
    assert world.blocks[0, 2] > .10
    for _ in range(50):
        world.advance(pose(.105), release)
    for height in np.linspace(.105, .155, 50):
        world.advance(pose(height), release)
    metrics = world.metrics()
    assert metrics["contacts"]["right/block0"]["pinched_at_end"] is retained
    assert metrics["peak_lift_mm"][0] > 85
    assert metrics["final"][0][2] == pytest.approx(.155 if retained else .015, abs=.003)
    assert metrics["final_gap_m"]["right"] == pytest.approx(.05 if retained else .07, abs=.001)
    rgb = preview(PARAMETERS, None, world.initial, world.blocks, world.paths)
    assert rgb.dtype == np.uint8 and max(rgb.shape) <= 960


def test_initial_loaded_gripper_vs_invalid_interpenetration():
    world = Manipulation(PARAMETERS, [[0, 0, .1, 0]], pose(.1), .0455, .01)
    assert world.metrics()["initial_gap_adjustment_mm"] == pytest.approx(4.2, abs=.01)
    for _ in range(10):
        world.advance(pose(.1), .55)
    assert world.metrics()["contacts"]["right/block0"]["pinched_at_end"]
    for blocks in ([BLOCK, BLOCK], [BLOCK]):
        with pytest.raises(ValueError, match="initial overlap"):
            Manipulation(PARAMETERS, blocks, pose(.015), .035, .01)
    with pytest.raises(ValueError, match="gripper width"):
        Manipulation(PARAMETERS, [BLOCK], pose(.1), None, .01)


def test_left_closed_pad_push_and_stationary_neighbors():
    def left(v):
        return pose(.015, v=v, side="left")

    world = Manipulation(PARAMETERS, [BLOCK, [.2, 0, .015, 0]], left(-.055), None, .01)
    for v in np.linspace(-.055, -.005, 100):
        world.advance(left(v))
    metrics = world.metrics()
    assert metrics["contacts"]["left/block0"]["first_s"] > 0
    assert metrics["final_gap_m"]["left"] == 0.
    assert metrics["final"][0][1] > .02 and metrics["peak_shift_mm"][1] < 1.


def test_side_resting_piece_preserves_full_orientation():
    c = np.sqrt(.5)
    on_edge = [.22, 0., .02485, c, c, 0., 0.]
    world = Manipulation(PARAMETERS, [BLOCK, on_edge], pose(.25), .1, .01)
    np.testing.assert_allclose(world.blocks[1], on_edge)
    for _ in range(100):
        world.advance(pose(.25))
    np.testing.assert_allclose(world.blocks[1], on_edge, atol=.0001)
    with pytest.raises(ValueError, match="unit quaternion"):
        Manipulation(PARAMETERS, [[0, 0, .03, 0., 0., 0., 0.]], pose(.25), .1, .01)
    with pytest.raises(ValueError, match="initial overlap"):
        Manipulation(PARAMETERS, [[0., 0., .015, c, c, 0., 0.]], pose(.25), .1, .01)


@pytest.mark.parametrize("count", [0, 23, 54])
def test_variable_inventory_preserves_block_rows_and_preview(count):
    # Empty table, partial course beyond seven layers, and a full Jenga set.
    blocks = [[.19 * (i % 7 - 3), .08 * (i // 7 - 4), .015, 1., 0., 0., 0.]
              for i in range(count)]
    hands = pose(.25)
    world = Manipulation(PARAMETERS, blocks, hands, .1, .01)
    for _ in range(10):
        world.advance(hands)
    assert world.blocks.shape == (count, 7)
    np.testing.assert_allclose(world.blocks, np.asarray(blocks).reshape(-1, 7), atol=.0001)
    metrics = world.metrics()
    for key in ("initial", "final", "peak_shift_mm", "peak_lift_mm", "final_tilt_deg"):
        assert len(metrics[key]) == count
    rgb = preview(PARAMETERS, None, world.initial, world.blocks, world.paths)
    assert rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8


def test_seven_layer_tower_stays_registered_under_gravity():
    blocks = [[0 if k % 2 else slot * .05, slot * .05 if k % 2 else 0,
               .015 + k * .03, 0 if k % 2 else np.pi/2] for k in range(7) for slot in (-1, 0, 1)]
    hands = {**pose(.4, side="left"), **pose(.4, u=.3)}
    world = Manipulation(PARAMETERS, blocks, hands, .1, .01)
    for _ in range(100):
        world.advance(hands)
    assert not world.contacts
    assert max(world.metrics()["peak_shift_mm"]) < 1.
    np.testing.assert_allclose(world.blocks[:, :2], world.initial[:, :2], atol=.0001)
    np.testing.assert_allclose(world.blocks[:, 2], world.initial[:, 2], atol=.0005)


def test_feedback_starts_from_measurement_and_integrates_to_last_row():
    rig = SimpleNamespace(sides=["right"], q_slices={"right": slice(7)}, rate_hz=100,
                          layout=SimpleNamespace(field=lambda side: "q"),
                          pack_q=lambda q: q["right"].copy())
    table = np.eye(4)
    table[2, 3] = -.5
    rig.parameters = {**PARAMETERS, "table": {**PARAMETERS["table"], "pose": table},
                      "T_flange_tcp": np.eye(4), "side": "right"}
    obs = {"observation.state": np.zeros(7), "observation.gripper.right": .043}
    sim = Simulation(rig, obs, {"q": {"right": np.full(7, .001)}}, [])
    robot = SimpleNamespace(commanded_grippers=set(), grip_force_limits={})
    for _ in range(10):
        sim.advance({"right": {"q": np.full(7, .001), "gripper": 0.}}, robot, obs)
    np.testing.assert_allclose(obs["observation.state"], .001 * (1 - np.exp(-.1 / TAU_S)))
    assert obs["observation.gripper.right"] == pytest.approx(.043, abs=1e-5)
