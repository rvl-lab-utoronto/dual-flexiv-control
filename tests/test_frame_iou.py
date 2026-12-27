"""The overlap of two videos' object masks (``scripts/frame_iou.py``), without SAM 3."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
SPEC = importlib.util.spec_from_file_location("frame_iou", Path(__file__).parents[1] / "scripts" / "frame_iou.py")
frame_iou = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(frame_iou)


def test_overlap_is_one_in_place_and_falls_as_the_object_moves():
    real = np.zeros((4, *frame_iou.MASK), dtype=bool)
    sim = real.copy()
    real[:3, 100:200, 100:200] = True
    sim[0, 100:200, 100:200] = True         # in place
    sim[1, 100:200, 150:250] = True         # half of it off
    np.testing.assert_allclose(frame_iou.iou(real, sim), [1., 1 / 3, 0., 1.], atol=1e-6)   # gone; none in either


def test_kept_masks_are_used_for_the_same_question_and_fewer_frames(tmp_path):
    masks = np.random.default_rng(0).random((3, *frame_iou.MASK)) > .5
    asked = {"objects": "wooden block", "frames": 24, "every": 8}
    path = tmp_path / "masks_real.npz"
    frame_iou.save(path, masks, asked)
    np.testing.assert_array_equal(frame_iou.load(path, asked), masks)
    np.testing.assert_array_equal(frame_iou.load(path, {**asked, "frames": 9}), masks[:2])
    np.testing.assert_array_equal(frame_iou.load(path, {**asked, "every": 2 * asked["every"]}), masks[::2])      # fewer of them
    assert frame_iou.load(path, {**asked, "every": asked["every"] + 1}) is None
    assert frame_iou.load(path, {**asked, "frames": 32}) is None
    assert frame_iou.load(path, {**asked, "objects": "cup"}) is None
    assert frame_iou.load(tmp_path / "none.npz", asked) is None
