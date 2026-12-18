"""Small CPU tests for static calibration. No recordings are required."""

import runpy
from pathlib import Path

import numpy as np

scene = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/build_pusht_december_scene.py")
)


def test_pusher_localization():
    frame = np.full((252, 448, 3), 255, dtype=np.uint8)
    assert scene["tip_center"](frame, [220, 150]) is None
    frame[90:153, 216:225] = 0
    center = scene["tip_center"](frame, [220, 150])
    np.testing.assert_allclose(center, [220, 150], atol=0.5)
    assert scene["tip_center"](frame, [220, 247]) is None


def test_exclude_light_transitions():
    classes = scene["classify"](np.array([[0, 52, 170], [64, 20, 25], [32, 40, 94]]))
    np.testing.assert_array_equal(classes, [0, 2, -1])


def test_composite_preserves_pusher_and_replaces_table():
    raw = np.full((252, 448, 3), 37, dtype=np.uint8)
    board = np.full_like(raw, 210)
    image = scene["remove"](raw, board, scene["table_mask"](), [220, 150])
    np.testing.assert_array_equal(image[140, 220], raw[140, 220])
    np.testing.assert_array_equal(image[200, 220], board[200, 220])
    np.testing.assert_array_equal(image[20, 20], raw[20, 20])


def test_painted_goal_projects_to_table_height():
    camera, render = scene["camera"], scene["render"]
    top, ground = camera.planes("hard")
    goal = scene["read_goal"](top)
    projected = camera.polygon(ground, render.world(goal) - camera.ORIGIN)
    expected = np.array([[280, 143], [204, 135], [220, 187]])
    np.testing.assert_allclose(projected[[0, 3, 6]], expected, atol=2)
