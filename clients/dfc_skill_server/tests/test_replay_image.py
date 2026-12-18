"""Disk replay rendering using only synthetic images."""

import base64

import cv2
import numpy as np
import pytest

from dfc_skill_server.replay_image import render_frames


def bgr(color, width=320, height=180):
    return np.full((height, width, 3), color, np.uint8)


def decode(value):
    data = base64.b64decode(value, validate=True)
    assert len(data) <= 1 << 20
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def test_still_preserves_detail_and_scales_down_in_proportion():
    original = bgr((220, 10, 50), 1280, 720)
    still = decode(render_frames([(1.0, original)]))
    assert still.shape == original.shape
    np.testing.assert_allclose(still[1, 1], original[1, 1], atol=3)
    landscape = bgr(0, 1920, 1080)
    landscape[:, :64] = 250
    landscape[:, -64:] = 250
    resized = decode(render_frames([(1.0, landscape)]))
    assert resized.shape == (720, 1280, 3)
    assert resized[:, [0, -1]].min() > 240
    assert decode(render_frames([(1.0, bgr(215, 1200, 1600))])).shape == (960, 720, 3)


def test_sheet_encodes_only_the_completed_image(monkeypatch):
    encode = cv2.imencode
    encoded = []

    def capture(ext, image, params):
        encoded.append(image.shape)
        return encode(ext, image, params)

    monkeypatch.setattr(cv2, "imencode", capture)
    sheet = decode(render_frames([(0, bgr(100)), (1, bgr(200))]))
    assert encoded == [sheet.shape]


def test_sheet_labels_follow_input_order_and_stay_outside_frames(monkeypatch):
    put_text = cv2.putText
    labels = []

    def capture(image, text, position, *args):
        labels.append((text, position))
        return put_text(image, text, position, *args)

    monkeypatch.setattr(cv2, "putText", capture)
    colors = [(232, 70, 50), (50, 238, 70), (70, 50, 232), (245, 245, 245)]
    times = [10.1238, 0, 0.12, 1.123]
    sheet = decode(render_frames([(t, bgr(color)) for t, color in zip(times, colors)]))
    assert [label for label, _ in labels] == [
        "1    10.124 s", "2    0.000 s", "3    0.120 s", "4    1.123 s"]
    positions = [(y, x) for _, (x, y) in labels]
    assert positions == sorted(positions)
    for (y, x), color in zip(positions, colors):
        assert sheet[y - 16:y, x:x + 100].max() > 180
        np.testing.assert_allclose(sheet[y + 20, x + 80], color, atol=5)
    np.testing.assert_allclose(sheet[-10, -10], colors[-1], atol=5)


@pytest.mark.parametrize("n", range(2, 9))
def test_sheet_size_and_last_row(n):
    frame = bgr(180, 1280, 720)
    image = decode(render_frames([(i, frame) for i in range(n)]))
    assert max(image.shape) <= 1560
    assert image[-8].max() > 160


@pytest.mark.parametrize("frames", [
    [], [(0, bgr(0))] * 9, [(1, b"encoded")], [(0, bgr(0)), (1, bgr(1)[:, :, 0])],
    [(0, bgr(0).astype(np.float32))], [(0, bgr(0, width=0))], [(float("nan"), bgr(0))],
])
def test_invalid_replay_frames(frames):
    with pytest.raises(ValueError):
        render_frames(frames)
