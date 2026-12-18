"""Curve calculations on synthetic simulated trajectories."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plot_pusht_iou import metrics, rescored, return_score, roc, survival


def test_joint_score_keeps_any_simultaneous_frame():
    iou = [0.08, 0.96, 0.61, 0.15]
    assert return_score(iou, [0.2, 0.16, 0.17, 0.21], 0.17) == 0.61
    assert return_score(iou, [0.15] * 4, 0.17) == 0
    with pytest.raises(ValueError):
        return_score(iou, [0.2], 0.17)


@pytest.mark.parametrize("end", [1.0, 0.59])
def test_exact_area_with_ties(end):
    a = np.array([0, 0.23, 0.23, 0.59, 0.91, 1])
    x, y = survival(a, end).T
    assert np.all(np.diff(x) >= 0) and np.all(np.diff(y) <= 0)
    assert np.sum(np.diff(x) * y[:-1]) == pytest.approx(np.minimum(a, end).mean())
    assert y[x == 0.23][0] == pytest.approx(5 / 6)


def test_auc_is_pairwise_concordance():
    values = np.array([0.1, 0.3, 0.3, 0.4, 0.4, 0.6, 0.8])
    positive = np.array([False, True, False, False, True, True, False])
    pts, auc = roc(values, positive)
    gaps = values[positive, None] - values[~positive]
    assert auc == pytest.approx(((gaps > 0) + 0.5 * (gaps == 0)).mean())
    assert np.all(pts[0] == 0) and np.all(pts[-1] == 1)
    assert roc([0.2, 0.8], [True, True]) == (None, None)
    assert roc([0.5, 0.5], [True, False])[1] == 0.5


def test_differentiate_alignment_area_and_prediction():
    row, _ = metrics(
        [
            {"return_iou": x, "early_iou": y, "stopped": int(x >= 0.59)}
            for x, y in [(0.59, 0.1), (0.05, 0.7)]
        ],
        0.59,
    )
    assert row["strict_hits"] == 1 and row["auc"] == pytest.approx(0.32)
    assert row["early_roc_auc"] == 0


def test_full_horizon_uses_best_simultaneous_frame_even_after_hit():
    rule = {"iou_threshold": 0.59, "min_eef_y_m": 0.17}
    y = np.full(1501, 0.22)
    y[800] = 0.16
    iou = np.zeros_like(y)
    iou[[155, 700, 800, 1500]] = [0.61, 0.82, 0.99, 0.1]
    first = rescored({"return_iou": 0.44, "strict": 0}, iou, y, rule, True)
    assert (first["first_hit"], first["best_frame"]) == (155, 700)
    assert (first["if_stopped_iou"], first["return_iou"]) == (0.61, 0.82)
    second = rescored({"return_iou": 0.41, "strict": 0}, iou / 2, y, rule, True)
    assert second["first_hit"] is None
    assert second["if_stopped_iou"] == second["return_iou"] == 0.41
    result, _ = metrics([first, second], 0.59)
    assert result["strict_outcomes_changed"] == 1
    assert result["auc_gain"] == pytest.approx(0.105)
    assert result["auc"] == pytest.approx(0.615)
    assert result["auc_if_stopped"] == pytest.approx(0.51)
    assert result["auc_to_stop"] == pytest.approx(0.50)
    assert result["early_stops"] == 0
    with pytest.raises(ValueError, match="below the cutoff"):
        metrics([{**first, "if_stopped_iou": 0.37}, second], 0.59)
