"""The photographs the simulator's pictures are drawn with (``real2sim.look``)."""

import cv2
import numpy as np
import pytest

from dual_flexiv_control.real2sim import look, tower_world

K = np.array([[700., 0., 640.], [0., 700., 360.], [0., 0., 1.]])
PARAMETERS = {"K": K.tolist(), "block_size_m": [.15, .05, .03], "image_size": [1280, 720]}


def test_the_empty_table_is_found_under_what_stands_on_it():
    rng = np.random.default_rng(0)
    table = np.full((720, 1280, 3), 100., dtype=np.float32)
    table += np.linspace(-15, 25, 720)[:, None, None]
    table[:80] = 20.
    pictures = []
    for i in range(40):
        picture = table + rng.normal(0, 2, table.shape)
        x = 100 + 25 * i
        picture[300:400, x:x + 200] = (230, 210, 170)         # a block, somewhere else every time
        picture[400:415, x:x + 200] = 50                      # and its shadow
        picture[450:520, 600:700] = (230, 210, 170)           # and one that never leaves
        pictures.append(picture.clip(0, 255).astype(np.uint8))
    plate, on_table = look.empty_table(np.stack(pictures))
    assert not on_table[:78].any() and on_table[84:].all()
    assert np.abs(plate[100:].astype(float) - table[100:]).max() < 8
    assert np.abs(plate[:75].astype(float) - 20).max() < 3


def test_a_face_is_straightened_with_its_writing_the_right_way_round():
    # The camera looks straight down from .6 m; the picture shows a mark at the block's +x, +y corner.
    camera = np.diag([1., -1., -1., 1.])
    camera[2, 3] = .6
    pose = [0., 0., .015, 1., 0., 0., 0.]
    depth = np.full((720, 1280), .6)
    picture = np.full((720, 1280, 3), 200, np.uint8)
    px = lambda x, y: (int(640 + 700 * x / .57), int(360 - 700 * y / .57))    # noqa: E731
    (a, b), (c, d) = px(-.075, .025), px(.075, -.025)
    depth[b:d, a:c] = .57
    (a, b), (c, d) = px(.04, .02), px(.07, .005)
    picture[b:d, a:c] = 10
    kinds = look.faces(PARAMETERS, camera, [pose], picture, depth)
    assert [kind for kind, *_ in kinds] == ["top"]
    flat = kinds[0][2]
    y, x = np.argwhere(flat[..., 0] < 100).mean(axis=0) / flat.shape[:2]
    # Seen from above with +y up the page, +x runs right: the straightened face is that page, turned half round.
    assert (x < .5) == (y > .5)


def test_a_hidden_face_is_not_photographed():
    camera = np.diag([1., -1., -1., 1.])
    camera[2, 3] = .6
    depth = np.full((720, 1280), .5)        # something is above the block
    assert not look.faces(PARAMETERS, camera, [[0., 0., .015, 1., 0., 0., 0.]], np.zeros((720, 1280, 3), np.uint8), depth)


def test_a_world_is_drawn_with_the_photographs_there_are(tmp_path, monkeypatch):
    kept = tmp_path / "look.npz"
    monkeypatch.setenv("DFC_SIM_LOOK", str(kept))
    assert tower_world.look() is None
    kept.touch()
    assert tower_world.look() == kept
    monkeypatch.setenv("DFC_SIM_LOOK", "")
    assert tower_world.look() is None


def test_no_face_in_view_is_an_error():
    with pytest.raises(ValueError):
        look.choose([], "top")


def test_the_same_face_twice_is_kept_once():
    face = np.random.default_rng(1).integers(100, 200, (70, 210, 3)).astype(np.uint8)
    face = cv2.GaussianBlur(face, (0, 0), 8)
    assert len(look.choose([("top", 5., face), ("top", 4., face[::-1, ::-1].copy())], "top")) == 1
