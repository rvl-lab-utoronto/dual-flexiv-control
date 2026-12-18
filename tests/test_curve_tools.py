"""Metric cable perception on synthetic RGB-D frames. No camera or robot needed."""

import numpy as np
import pytest

from dual_flexiv_control.tools.curve import RobotCurve
from dual_flexiv_control.tools.kinematics import KinematicsError

curve = RobotCurve()
K = np.array([[500., 0, 120], [0, 500., 90], [0, 0, 1]])
T = np.eye(4)
depth = np.ones((180, 240))
v, u = np.indices(depth.shape)


def arc(shift=0):
    return np.abs(np.hypot(u - shift, v) - 140) <= 3


def cable(shift=0):
    return (np.abs(v - 90 - shift) <= 3) & (u >= 20) & (u <= 220)


def test_quarter_circle_fits_metric_axis_and_uniform_spacing():
    fit = curve.fit_centerline(arc().astype(np.uint8) * 255, depth, K, T, nodes=60)
    assert fit["ordered"] and fit["nodes"] == 60
    assert fit["arclength_m"] == pytest.approx(np.pi * .14, rel=.045)
    assert fit["radius_m"] == pytest.approx(.006, abs=.0005)
    pts = fit["points"]
    assert pts.shape == (60, 3)
    assert np.allclose(pts[:, 2], 1.006, atol=.0005)
    xy = pts[:, :2] / pts[:, 2:] + K[:2, 2] / 500
    angles = np.diff(np.arctan2(xy[:, 1], xy[:, 0]))
    assert np.all(angles < 0) or np.all(angles > 0)
    lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert np.ptp(lengths) < .0001
    assert lengths.sum() == pytest.approx(fit["arclength_m"])


def test_rotated_camera_and_invalid_depth():
    pose = np.array([[0, 0, 1, .4], [1, 0, 0, .2], [0, 1, 0, -.7], [0, 0, 0, 1]])
    d = depth.copy()
    d[:, 80:120] = np.nan
    d[:, 45:60] = 0.
    fit = curve.fit_centerline(cable(), d, K, pose)
    assert np.allclose(fit["points"][:, 0], 1.407, atol=.001)
    assert np.allclose(fit["points"][:, 2], -.7)
    assert np.ptp(fit["points"][:, 1]) == pytest.approx(.4, abs=.02)


def test_gap_and_self_crossing():
    import cv2

    broken = cable() & (np.abs(u - 120) > 15)
    fit = curve.fit_centerline(broken, depth, K, T)
    assert fit["arclength_m"] == pytest.approx(.4, abs=.02)
    # Both ends on the left, with a loop on the right of the crossing.
    mask = np.zeros(depth.shape, np.uint8)
    path = np.array([[10, 10], [170, 170], [220, 90], [170, 10], [10, 170]], np.int32)
    cv2.polylines(mask, [path], False, 1, 5)
    fit = curve.fit_centerline(mask, depth, K, T, nodes=80)
    assert fit["arclength_m"] == pytest.approx(1.28, abs=.08)
    assert np.all(fit["points"][[0, -1], 0] < -.2)
    assert fit["points"][:, 0].max() > .18


def test_follow_shifted_arc_with_raw_prior():
    prior = curve.fit_centerline(arc(), depth, K, T)
    follow = curve.track_centerline(prior["points"].tolist(), arc(10), depth, K, T)
    assert follow["tracked"] and follow["nodes"] == 40
    assert follow["arclength_m"] == pytest.approx(prior["arclength_m"], abs=1e-9)
    pts = follow["points"]
    xy = pts[:, :2] / pts[:, 2:] + [110 / 500, 90 / 500]
    assert np.allclose(np.linalg.norm(xy, axis=1), .28, atol=.003)
    assert np.all(pts[:, 0] > prior["points"][:, 0])


def test_tracking_occlusion_and_recovery():
    prior = curve.fit_centerline(cable(), depth, K, T)
    original = prior["points"].copy()
    masked = cable(8) & (np.abs(u - 120) > 30)
    follow = curve.track_centerline(prior, masked, depth, K, T)
    np.testing.assert_array_equal(prior["points"], original)
    assert follow["radius_m"] == prior["radius_m"]
    assert follow["arclength_m"] == pytest.approx(prior["arclength_m"], abs=1e-9)
    assert np.allclose(follow["points"][:, 1], .016, atol=.001)
    assert follow["visibility"][20] == 0
    assert np.all((follow["visibility"] >= 0) & (follow["visibility"] <= 1))
    assert follow["visibility"][0] > 0
    for hidden in [np.zeros_like(masked), cable(60)]:
        lost = curve.track_centerline(follow, hidden, depth, K, T)
        np.testing.assert_array_equal(lost["points"], follow["points"])
        assert not lost["visibility"].any()
    seen = curve.track_centerline(lost, cable(10), depth, K, T, radius=.008)
    assert seen["radius_m"] == .008
    assert seen["visibility"].min() > 0
    assert np.allclose(seen["points"][:, 1], .020, atol=.001)


def test_empty_and_short_priors():
    for mask, d in [(u < 0, depth), (u + v < 2, depth), (arc(), depth * np.nan)]:
        empty = curve.fit_centerline(mask, d, K, T)
        assert not empty["ordered"] and empty["nodes"] == 0
        assert empty["points"].shape == (0, 3)
        assert empty["arclength_m"] == empty["radius_m"] == 0
    for prior in (empty, [], np.zeros((2, 3))):
        fit = curve.track_centerline(prior, cable(), depth, K, T)
        assert fit["ordered"] and fit["nodes"] == 40 and "visibility" not in fit


def test_reject_bad_inputs():
    with pytest.raises(ValueError, match="aligned"):
        curve.fit_centerline(arc(), depth[:-1], K, T)
    with pytest.raises(KinematicsError):
        curve.fit_centerline(arc(), depth, K, K)
    with pytest.raises(ValueError, match="pinhole"):
        curve.fit_centerline(arc(), depth, np.zeros_like(K), T)
    with pytest.raises(ValueError):
        curve.fit_centerline(arc(), depth, K, T, nodes=1)
    with pytest.raises(ValueError):
        curve.fit_centerline(arc(), depth, K, T, smooth=-1)
    with pytest.raises(ValueError):
        curve.track_centerline(np.zeros((4, 2)), arc(), depth, K, T)
    with pytest.raises(ValueError):
        curve.track_centerline(np.zeros((4, 3)), arc(), depth, K, T)
