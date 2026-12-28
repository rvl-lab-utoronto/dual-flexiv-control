"""Blocks placed on their own pixels (``real2sim/blocks_from_masks.py``), with masks made from known poses."""

import numpy as np

from dual_flexiv_control.real2sim import blocks_from_depth, blocks_from_masks, start_layout
from test_sim_fidelity import depth_picture, flat, off
from test_table_backend import PARAMETERS


def masks_of(blocks):
    """The pixels each block is seen in."""
    view = blocks_from_depth.View(PARAMETERS, depth_picture([]), stride=1)
    near, owner = np.full(view.depth.shape, np.inf), np.full(view.depth.shape, -1)
    for index, block in enumerate(blocks):
        part, shown = view.cast(*start_layout._box(block))
        closer = shown < near[part]
        near[part][closer], owner[part][closer] = shown[closer], index
    return np.array([owner == index for index in range(len(blocks))])


def fitted(depth, masks, count):
    layout = start_layout.Layout(PARAMETERS, depth)
    each = blocks_from_masks.labels(masks, np.linspace(.9, .8, len(masks)), layout.view.depth.shape)
    return layout, blocks_from_masks.fit(layout, each, count)


def test_blocks_of_a_heap_are_placed_on_their_own_pixels_with_and_without_depth():
    heap = [flat(-.05, .0, .1), flat(-.05, -.055, 0.), flat(-.05, -.025, np.pi / 2, layer=1)]
    for hide in (False, True):
        depth = depth_picture(heap)
        if hide:
            depth[masks_of(heap)[2]] = np.nan       # the stereo pair made nothing of the one on top
        layout, _ = fitted(depth, masks_of(heap), 3)
        found = [start_layout._pose(box) for box in layout.boxes]
        assert len(found) == 3 and blocks_from_masks.believable(layout)
        for block in heap[:2] if hide else heap:
            assert off(found, block)[0] < .006 and off(found, block)[1] < np.radians(5.)
        assert off(found, heap[2])[0] < .015        # without depth its outline alone says where, less exactly


def test_a_block_seen_on_both_sides_of_another_is_one_block():
    heap = [flat(.0, .0, 0.), flat(.0, .0, np.pi / 2, layer=1)]
    under, over = masks_of(heap)
    columns = np.arange(under.shape[1]) < np.argwhere(under)[:, 1].mean()
    layout, seen = fitted(depth_picture(heap), np.array([under & columns, over, under & ~columns]), 9)
    assert len(seen.masks) == 2
    assert all(off([start_layout._pose(box) for box in layout.boxes], block)[0] < .006 for block in heap)


def test_masks_cut_across_blocks_are_not_believed():
    slab = [flat(.0, .05 * row, 0.) for row in (-1, 0, 1)]
    layout = start_layout.Layout(PARAMETERS, depth_picture(slab))
    layout.boxes = [start_layout._box(block) for block in slab]
    assert blocks_from_masks.believable(layout)
    layout.boxes[1] = start_layout._box(flat(.0, .0, np.pi / 2))    # a block across the other two
    assert not blocks_from_masks.believable(layout)


def test_a_block_that_settling_moves_goes_back_to_its_own_pixels():
    heap = [flat(-.1, .0, 0.), flat(.12, .0, .5)]
    layout, seen = fitted(depth_picture(heap), masks_of(heap), 2)
    drops = []

    def drop(poses):                                # the first time everything slides a centimetre
        drops.append(poses)
        return [[pose[0] + (.01 if len(drops) == 1 else 0.), *pose[1:]] for pose in poses]

    report = blocks_from_masks.settle(layout, seen, drop, rounds=2)
    assert len(drops) > 1 and report["moved_mm"] == 0.
    assert all(off([start_layout._pose(box) for box in layout.boxes], block)[0] < .004 for block in heap)
