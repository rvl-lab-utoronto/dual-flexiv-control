"""The tower task's scorer for towers of any number of layers."""
import numpy as np

from dual_flexiv_control.real2sim import tower_world

PARAMETERS = {"block_size_m": [0.1, 0.05, 0.03]}
CENTER = np.array([0.1, 0.2])


def _poses(layers):
    return [[u, v, z, *tower_world._yaw_quat(yaw)] for u, v, z, yaw in tower_world.tower(PARAMETERS, CENTER, layers=layers)]


def test_a_five_layer_tower_passes_as_five_layers_and_not_as_three():
    five = _poses(5)
    report = tower_world.score(PARAMETERS, five, center=CENTER, layers=5)
    assert report["tower"] and report["per_layer"] == [3, 3, 3, 3, 3]
    assert len(report["turn_from_right_angle_deg"]) == 4
    assert not tower_world.score(PARAMETERS, five[:-1], center=CENTER, layers=5)["tower"]
    assert not tower_world.score(PARAMETERS, _poses(3), center=CENTER, layers=5)["tower"]


def test_the_three_layer_score_is_as_before():
    report = tower_world.score(PARAMETERS, _poses(3), center=CENTER)
    assert report["tower"] and report["per_layer"] == [3, 3, 3]
    assert len(report["turn_from_right_angle_deg"]) == 2


def test_a_layer_turned_the_same_way_as_the_one_below_fails_at_any_height():
    five = _poses(5)
    for index in (12, 13, 14):          # the top layer, laid along the fourth instead of across it
        five[index] = [*five[index - 3][:2], five[index][2], *five[index - 3][3:]]
    assert not tower_world.score(PARAMETERS, five, center=CENTER, layers=5)["tower"]
