"""Offline tests for training-only counterfactual Jeju branches."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

for pkg in ("cv2", "numba", "pyarrow"):
    pytest.importorskip(pkg)

probe = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/probe_pusht_return.py")
)
ctrl = probe["loop"].controller
rule = {"iou_threshold": 0.59, "min_eef_y_m": 0.17}


def test_trigger_at_request_excludes_earlier_success():
    iou = np.zeros(50)
    y = np.zeros(50)
    iou[24:] = 0.6
    iou[36:] = 0.9
    index = np.repeat([1, 2, 3], [27, 12, 11])
    step = np.r_[np.arange(27) - 12, np.arange(12) + 3, np.arange(11) + 3]
    assert probe["first_request"](iou, y, rule, index, step) == (24, 27)
    assert probe["first_request"](iou, y, rule, index, step, 0.8) == (36, 39)
    y[25] = 0.2
    assert (
        probe["first_request"](iou, y, rule, index, step, 0.8) == "no_aligned_request"
    )
    step[26] = 13
    assert probe["first_request"](iou, y, rule, index, step) == "missing_prefix"


def test_held_out_trials_rejected_before_loading():
    with pytest.raises(ValueError, match="training episodes"):
        probe["prepare"](None, None, {"split": "val"}, rule, 150)
    with pytest.raises(ValueError, match="training episodes"):
        probe["restart"](None, {"case": {"split": "test"}}, 0, 2, None, False)


def test_camera_censoring_and_alignment():
    measure = probe["metrics"]
    row = measure([0.75, 0.1, 0.4], [0.01, 0.2, 0.23], rule, 8)
    assert row["censored"] and row["crossing"] == 1 and row["hit"] is None
    row = measure([0.75, 0.8, 0.3], [0.01, 0.2, 0.23], rule, 8)
    assert not row["censored"] and row["hit"] == 1 and row["peak_iou"] == 0.8
    assert measure([0.7, 0.5, 0.8], [0.05, 0.06, 0.2], rule, 1)["hit"] is None


def test_warm_restart_uses_previous_chunk_only(monkeypatch):
    n = 40
    q = np.tile(ctrl.HOME, (n, 1))
    goal = np.array([0.45, 0.05, 0.0])
    pose = np.tile(goal, (n, 1))
    history = q + np.arange(n)[:, None] * 1e-4
    obs = {
        "pose": pose,
        "q": q,
        "target": history,
        "confidence": np.ones(n),
        "eef_y_m": np.zeros(n),
    }
    index = np.repeat([1, 2], [27, 13])
    step = np.r_[np.arange(27) - 12, np.arange(13) + 3]
    actions = np.zeros((n, 8))
    actions[24:27] = 0.1
    actions[27:] = 999
    raw = np.full((n, 8), 0.2)
    raw[27:] = 999
    monkeypatch.setattr(probe["identify"], "load", lambda *_: obs)
    monkeypatch.setitem(
        probe["prepare"].__globals__,
        "log_fields",
        lambda *_: (index, step, actions, raw),
    )
    case = {
        "split": "train",
        "at": "2026-11-24",
        "condition": "default",
        "goal": goal,
        "source": "static",
        "position": 3,
        "budget": 1500,
    }
    record = probe["prepare"](None, None, case, rule, 24)
    np.testing.assert_allclose(record["prefix"][:3], 0.1)
    np.testing.assert_allclose(record["prefix"][3], 0.2)
    np.testing.assert_allclose(record["history"], history[5:24])
    np.testing.assert_allclose(record["pending"], history[24:27])
    m = {
        "config": {
            "fps": 15,
            "calibration": {"tool_extension_m": 0.25},
            "rig_starts": ["2026"],
        },
        "model": {
            "parameters": probe["identify"].NOMINAL,
            "servo": np.zeros((7, 18)),
            "registration": {"2026_static": {"correction": [0] * 5}},
        },
        "scoring": {"rules": {"calibrated": rule}},
    }
    net = SimpleNamespace(lo=-np.ones((2, 8)), hi=np.ones((2, 8)))
    a = probe["restart"](m, record, 42, 24, net, True)
    b = probe["restart"](m, record, 42, 24, net, False)
    np.testing.assert_allclose(a.previous, record["prefix"], atol=1e-6)
    np.testing.assert_array_equal(a.env.history, b.env.history)
    assert b.previous is b.pending is None
    a.advance(np.zeros((16, 8)), np.zeros((16, 8)))
    np.testing.assert_allclose(a.q[1:4], history[24:27])
