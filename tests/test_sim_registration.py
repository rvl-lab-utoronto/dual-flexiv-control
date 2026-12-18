"""Synthetic calibrated views for loose block registration."""

import numpy as np
import pytest

pytest.importorskip("cv2")
from dual_flexiv_control.real2sim.registration import _separate, detect_blocks


@pytest.fixture
def view():
    # Optical axis hits the center of the tabletop from 1 m away. Intrinsics
    # describe a camera running at twice the supplied image resolution.
    c, s = np.cos(.45), np.sin(.45)
    parameters = {
        "side": "right",
        "image_size": [1280, 960],
        "K": [[3200, 0, 640], [0, 3200, 480], [0, 0, 1]],
        "T_base_camera": [[1, 0, 0, 0], [0, -c, s, -s], [0, -s, -c, c], [0, 0, 0, 1]],
        "table": {"pose": np.diag([1., 1., 1., 1.]), "size": [1.6, .96, .10]},
        "block_size_m": [.15, .05, .03],
    }
    parameters["table"]["pose"][2, 3] = -.05
    rows, cols = np.indices((480, 640))
    x, y = (cols - 320) / 1600, (rows - 240) / 1600
    depth = (c - .03) / (c + s * y)
    u, v = depth * x, depth * (s - c * y) - s
    du, dv = u - .045, v + .025
    a, b = np.cos(-.73), np.sin(-.73)
    face = (abs(du * a + dv * b) < .075) & (abs(-du * b + dv * a) < .025)
    rgb = np.zeros((480, 640, 3), np.uint8)
    rgb[face] = (220, 200, 190)
    depth[~face] = np.nan
    return parameters, rgb, depth


def test_metrically_register_visible_top(view):
    parameters, rgb, depth = view
    for d in (None, depth):
        rows = detect_blocks(parameters, rgb, d)
        assert rows.shape == (1, 4)
        np.testing.assert_allclose(rows[0, :3], [.045, -.025, .015], atol=.001)
        assert rows[0, 3] == pytest.approx(-.73, abs=.01)


def test_reject_unsupported_faces_and_bad_inputs(view):
    parameters, rgb, depth = view
    for d in (depth - .03, depth + .03, np.full_like(depth, np.nan)):
        assert detect_blocks(parameters, rgb, d).shape == (0, 4)
    assert detect_blocks(parameters, np.zeros_like(rgb)).shape == (0, 4)
    with pytest.raises(ValueError, match="aligned depth"):
        detect_blocks(parameters, rgb, depth[::2])
    with pytest.raises(ValueError, match="RGB"):
        detect_blocks(parameters, rgb[:, :, 0])


def test_contact_snap_never_creates_overlap():
    axes = np.eye(2)
    half = np.array([.075, .025])
    neighbors = [(np.zeros(2), axes)]
    center = np.array([0, .049])
    adjusted = _separate(center, axes, half, neighbors)
    assert .05 < adjusted[1] < .051
    assert _separate(center / 2, axes, half, neighbors) is None
    neighbors.append((np.array([0., .0995]), axes))
    assert _separate(center, axes, half, neighbors) is None
