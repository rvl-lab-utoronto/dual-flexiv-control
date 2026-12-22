"""Exact block masks from the simulator's own poses: the development stand-in for the segmenter."""
from types import SimpleNamespace

import pytest
import numpy as np

from dual_flexiv_control.real2sim import tower_world
from dual_flexiv_control.tools import transport
from dfc_skill_server import sim_trials

HEIGHT = 0.5      # the camera looks straight down from this far above the table top
SIZE = (0.15, 0.05, 0.03)


def _parameters():
    table = np.eye(4)
    table[2, 3] = -0.01                                  # a 2 cm slab whose top is the base frame's z = 0
    camera = np.diag([1., -1., -1., 1.])                 # x right, y toward -y of the table, z down
    camera[2, 3] = HEIGHT
    return {"K": [[400., 0., 160.], [0., 400., 120.], [0., 0., 1.]], "block_size_m": list(SIZE),
            "table": {"pose": table.tolist(), "size": [1., 1., 0.02]}, "T_base_camera": camera.tolist()}


def _depth(blocks):
    """What that camera would measure: the table, and each flat block's top where it lies."""
    v, u = np.indices((240, 320))
    x, y = (u - 160.) / 400., -(v - 120.) / 400.          # table metres per metre of depth
    depth = np.full((240, 320), HEIGHT)
    for cx, cy, yaw in blocks:
        d = HEIGHT - SIZE[2]
        px, py = x * d - cx, y * d - cy
        along, across = px * np.cos(yaw) + py * np.sin(yaw), -px * np.sin(yaw) + py * np.cos(yaw)
        depth[(np.abs(along) < SIZE[0] / 2) & (np.abs(across) < SIZE[1] / 2)] = d
    return depth


def _pose(cx, cy, yaw):
    return [cx, cy, SIZE[2] / 2, np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]


def test_each_block_gets_its_own_pixels_and_the_table_none():
    lying = [(-0.05, 0.02, 0.3), (0.0, 0.02 + 0.0, 0.3)]
    lying[1] = (-0.05 - 0.05 * np.sin(0.3), 0.02 + 0.05 * np.cos(0.3), 0.3)   # flush against the first
    depth = _depth(lying)
    masks = tower_world.block_masks(_parameters(), [_pose(*b) for b in lying], depth)
    assert masks.shape == (2, 240, 320) and masks.dtype == bool
    raised = depth < HEIGHT - 0.001
    assert not (masks[0] & masks[1]).any()                # two flush blocks stay two masks
    assert (masks[0] | masks[1])[raised].mean() > 0.97    # all but the shared edge's pixels
    # Table pixels are taken only within the margin of a block's foot: a thin rim, nothing further out.
    assert (masks[0] | masks[1])[~raised].sum() < 0.1 * raised.sum()
    assert not tower_world.block_masks(_parameters(), [_pose(*b) for b in lying], depth, margin_m=0.)[:, ~raised].any()
    assert abs(int(masks[0].sum()) - int(masks[1].sum())) < 0.05 * masks[0].sum()


def test_a_pixel_with_no_depth_is_in_no_mask():
    depth = _depth([(0., 0., 0.)])
    depth[100:140, 150:170] = np.nan
    masks = tower_world.block_masks(_parameters(), [_pose(0., 0., 0.)], depth)
    assert masks[0].any() and not masks[0, 100:140, 150:170].any()


class _Table:
    def __init__(self, blocks, left, depth):
        self.blocks, self._pictures = blocks, {"cam/static/left": left, "cam/static/depth": depth}

    def picture(self, name):
        return self._pictures[name]


def _ask(setup, table, image, **options):
    message = {"name": "sam3", "data": transport.encode({"image": image}, {"prompt": "wooden block", **options})}
    return sim_trials._tool(setup, [], message, table)


def test_the_switch_answers_sam3_from_the_table_without_a_server():
    blocks = [(-0.06, 0.0, 0.0), (0.06, 0.03, 1.2)]
    left = np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    table = _Table([_pose(*b) for b in blocks], left, _depth(blocks).astype(np.float32))
    setup = SimpleNamespace(job={"parameters": _parameters()}, tools={}, test="preliminary")
    arrays, _ = transport.decode(_ask(setup, table, left)["data"])
    assert arrays["masks"].shape == (2, 240, 320) and arrays["scores"].tolist() == [1., 1.]
    for mask, box in zip(arrays["masks"], arrays["boxes"]):
        rows, columns = np.nonzero(mask)
        assert box.tolist() == [columns.min(), rows.min(), columns.max() + 1, rows.max() + 1]


def test_the_switch_refuses_a_picture_that_is_not_the_cameras_newest():
    left = np.zeros((240, 320, 3), np.uint8)
    table = _Table([_pose(0., 0., 0.)], left, _depth([(0., 0., 0.)]).astype(np.float32))
    setup = SimpleNamespace(job={"parameters": _parameters()}, tools={}, test="preliminary")
    assert "newest left picture" in _ask(setup, table, left + 1)["tool_error"]
    assert "text prompt only" in _ask(setup, table, left, op="point")["tool_error"]


def test_stereo_depth_replaces_the_exact_depth_of_every_frame_fetched():
    from dual_flexiv_control.real2sim.table_backend import stereo_depth

    arrays = {"left": np.zeros((2, 4, 6, 3), np.uint8), "right": np.ones((2, 4, 6, 3), np.uint8),
              "depth": np.full((2, 4, 6), 0.5, np.float32)}
    arrays["left"][1] += 7
    made = stereo_depth(arrays, lambda left, right: np.full((4, 6), float(left.max()) + float(right.max())))
    assert made["depth"].dtype == np.float32 and made["depth"][:, 0, 0].tolist() == [1., 8.]
    assert made["left"] is arrays["left"] and arrays["depth"][0, 0, 0] == 0.5      # the fetch itself is untouched
    try:
        stereo_depth(arrays, lambda left, right: np.zeros((2, 2)))
    except RuntimeError as exc:
        assert "not the size" in str(exc)
    else:
        raise AssertionError("a depth of the wrong size was accepted")


def test_a_set_says_which_test_it_is_and_only_the_final_one_needs_the_stereo_model():
    setup = SimpleNamespace(tools={}, test=None, interface={"depth": {"static": {"model": "foundationstereo_fast"}}})
    with pytest.raises(ValueError, match="say which test"):   # no default: nobody chose
        sim_trials._stereo(setup, _parameters())
    setup.test = "preliminary"
    assert sim_trials._stereo(setup, _parameters()) is None
    setup.test, setup.tools = "final", {"foundationstereo_fast_url": "http://127.0.0.1:9"}
    stereo = sim_trials._stereo(setup, {**_parameters(), "baseline_m": 0.12})
    # Through the real client, with its server stood in for: 8 px of disparity at 400 px and 0.12 m is 6 m.
    asked = []
    endpoint = stereo.__closure__[[cell.cell_contents.__class__.__name__ for cell in stereo.__closure__].index("FastFoundationStereo")]
    endpoint.cell_contents._endpoint.infer = lambda arrays, **kw: asked.append(sorted(arrays)) or {
        "disparity": np.full(arrays["left"].shape[:2], 8., np.float32)}
    depth = stereo(np.zeros((4, 20, 3), np.uint8), np.zeros((4, 20, 3), np.uint8))
    assert asked == [["left", "right"]] and depth.shape == (4, 20)
    assert np.allclose(depth[:, 8:], 6.) and np.isnan(depth[:, :8]).all()   # no match left of the right image's edge
