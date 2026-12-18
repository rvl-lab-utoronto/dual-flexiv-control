"""Regression tests for family separation, censoring and transfer scoring."""

import numpy as np
import pytest

from dual_flexiv_control.real2sim.pusht import physics
from dual_flexiv_control.real2sim.pusht.transfer import Transfer, landmark
from scripts.pusht_family_fit import family


def donor(name, peaks):
    return ({"episode": name + "/1", "family": name}, np.zeros(5), np.array(peaks))


def test_same_family_variants():
    assert (
        family("all327-ours-perdemo1to1-noaux")
        == family("all327-ours-new122")
        == family("all327-ours-perdemo1to1-relit-bgroom")
    )
    assert family("all327-roboengine-1to1-from-all327hr") == family(
        "all327-roboengine-1to1-from-droid"
    )
    assert family("all327-viaugft-1to1-from-all327hr") == family(
        "all327-viaugft-1to1-from-droid"
    )
    assert family("pusht_bw_eval_pi05-droid-pusht") == family(
        "wrist-all327-from-droid-bs32"
    )
    assert family("all327-perclip09-progress-high") == "Curriculum"
    with pytest.raises(ValueError):
        family("mystery")


def test_exclusion_and_serialization(tmp_path):
    donors = [donor("Ours", [0.9]), donor("Uniform", [0.1]), donor("other", [0.8])]
    t = Transfer(donors, ["Ours"])
    assert t.ids == ["Uniform/1", "other/1"]
    path = tmp_path / "transfer.npz"
    t.save(path)
    io, y = np.full(51, 0.64), np.zeros(51)
    for model in [t, Transfer.load(path)]:
        assert model.estimate(io, y, 50) == pytest.approx((0.45, 0.50))
    with pytest.raises(ValueError):
        Transfer(donors, ["Ours", "Uniform", "other"])


def test_same_frame_required_and_early_stop():
    t = Transfer([donor("A", [0.93])], [])
    assert t.estimate([0.01, 0.59, 0.2], [0.17, 0.16, 0.20], 2) == (0.20, 0.0)
    assert t.estimate([0.01, 0.59, 0.2], [0.17, 0.17, 0.20], 2) == (0.59, 1.0)
    assert t.estimate([0.01, 0.64], [0.17, 0.18], 100) == (0.64, 1.0)
    assert t.estimate([0.58, 0.20], [0.18, 0.17], 1) == (0.58, 0.0)
    with pytest.raises(ValueError):
        t.estimate([0.01, 0.64], [0.17, 0.10], 100)
    with pytest.raises(ValueError):
        t.estimate([0.01, np.nan], [0.17, 0.10], 1)


def test_only_remaining_time_and_no_lookahead():
    t = Transfer([donor("A", [0.22, 0.71])], [])
    iou = np.full(33, 0.7)
    y = np.zeros(33)
    assert t.estimate(iou[:-1], y[:-1], 31) == (0.22, 0.0)
    assert t.estimate(iou, y, 32) == (0.71, 1.0)
    x, at, _ = landmark(iou, y)
    assert at == 30
    iou[31:] = 0.99
    y[31:] = 0.20
    np.testing.assert_array_equal(x, landmark(iou, y)[0])


def test_branch_reproduces_frozen_rollout(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from scripts.pusht_family_replay import branch

    tip = np.column_stack((np.linspace(0.2, 0.6, 98), np.zeros(98)))
    params = np.array([0.012, 0.25, 0.07, 0.0])
    pose = physics.rollout([0.48, 0.0, 0.0], tip, params)
    assert np.linalg.norm(pose[-1] - pose[0]) > 0.05
    np.testing.assert_allclose(branch(pose, tip, params), pose)
