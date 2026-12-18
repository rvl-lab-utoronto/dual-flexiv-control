"""Policy ranking from synthetic closed-loop traces and independent hardware labels."""

from collections import Counter

import numpy as np
import pytest

from dual_flexiv_control.real2sim.pusht import ranking

RULE = {"iou_threshold": 0.59, "min_eef_y_m": 0.17}


def trace(iou, y):
    values = ranking.features(np.array(iou), np.array(y), RULE, budget=10)
    return dict(zip(ranking.FEATURES, values, strict=True))


def binary(hits):
    return (np.arange(20) < hits).astype(int)


def cell(hits, placed=None):
    """Two seeds and 20 starts. Reverse the start order on the second draw."""
    x = np.zeros((2, 20, len(ranking.FEATURES)))
    for col, n in (("sim_sr", hits), ("placement", hits if placed is None else placed)):
        x[..., ranking.FEATURES.index(col)] = np.stack([binary(n), binary(n)[::-1]])
    return x


def test_gain_and_early_alignment_do_not_count_as_success():
    # Both thresholds are crossed, but on different frames.
    f = trace([0.2, 0.59, 0.4, 0.75], [0.3, 0.01, 0.3, 0.11])
    assert f == pytest.approx(
        {
            "sim_sr": 0.0,
            "placement": 1.0,
            "aligned_gain": 0.5,
            "early_placement": 0.9,
            "peak_iou": 0.75,
            "tight": 0,
            "mean_peak_iou": (0.2 + 0.59 * 2 + 0.75 * 8) / 11,
        }
    )
    hit = trace([0.1, 0.59, 0.1], [0.0, 0.17, 0.0])
    assert hit["sim_sr"] == 1
    assert hit["aligned_gain"] == 0
    assert trace([0.7, 0.7], [-0.2, 0.3])["aligned_gain"] == 1
    missing = trace([0.1, 0.2], [0.3, 0.4])
    assert missing == pytest.approx(
        {
            "sim_sr": 0.0,
            "placement": 0.0,
            "aligned_gain": 0.0,
            "early_placement": 0.0,
            "peak_iou": 0.2,
            "tight": 0,
            "mean_peak_iou": 2.1 / 11,
        }
    )


def test_easy_robustness_is_policy_specific_and_only_affects_nominal():
    a, b = ("A", "nominal"), ("B", "nominal")
    panel = {
        a: cell(10),
        b: cell(10),
        ("A", "easy"): cell(2, 4),
        ("B", "easy"): cell(2, 14),
    }
    np.testing.assert_array_equal(
        ranking.design(panel, a, "return"), ranking.design(panel, b, "return")
    )
    for key, n in [(a, 4), (b, 14)]:
        x = ranking.design(panel, key, "stress")
        np.testing.assert_array_equal(x[..., :-1], ranking.design(panel, key, "return"))
        assert x[..., -1].mean() == pytest.approx(n / 20)
        np.testing.assert_array_equal(
            ranking.design(panel, (key[0], "easy"), "stress")[..., -1], 0
        )
    model = {"recipe": "stress", "intercept": -1.0, "weights": [0, 0, 0, 0, 2]}
    assert ranking.predict(panel, a, model) < ranking.predict(panel, b, model)


def test_fit_nonnegative_and_repeated_seeds_do_not_multiply_evidence():
    a, b, c = ((name, "easy") for name in "ABC")
    panel = {a: cell(0), b: cell(10), c: cell(20)}
    labels = {a: binary(2), b: binary(10), c: binary(18)}
    fit = ranking.fit(panel, labels, "strict")
    assert fit["features"] == ["sim_sr"]
    assert fit["weights"][0] > 0
    scores = [ranking.predict({k: v}, k, fit) for k, v in panel.items()]
    assert 0 < scores[0] < scores[1] < scores[2] < 1
    assert scores[1] == pytest.approx(0.5, abs=1e-5)
    repeated = ranking.fit(
        {k: np.tile(v, (4, 1, 1)) for k, v in panel.items()}, labels, "strict"
    )
    assert repeated["weights"] == pytest.approx(fit["weights"])
    assert repeated["intercept"] == pytest.approx(fit["intercept"])
    reversed_labels = {a: labels[c], b: labels[b], c: labels[a]}
    reverse = ranking.fit(panel, reversed_labels, "strict")
    assert reverse["weights"] == pytest.approx([0.0])


@pytest.mark.parametrize(
    "invalid", [np.ones(19), np.ones(21), np.full(20, 0.5), np.full(20, 2)]
)
def test_calibration_requires_twenty_binary_observations(invalid):
    key = ("candidate", "easy")
    with pytest.raises(ValueError, match="20 binary"):
        ranking.fit({key: cell(10)}, {key: invalid}, "strict")


def test_paired_resampling_selects_seed_by_position_cartesian_products():
    a, b = ("A", "easy"), ("B", "easy")
    panel = {a: cell(1), b: cell(1)}
    model = {"recipe": "strict", "intercept": 0.0, "weights": [1.0]}
    seeds = np.array([[0, 0], [1, 1], [0, 1]])
    positions = np.array([[0, 0, 1], [19, 19, 19], [0, 0, 0]])
    # Conditional fractions are 2/3, 1 and 1/2 across the six selected values.
    expected = 1 / (1 + np.exp(-np.array([2 / 3, 1, 0.5])))
    np.testing.assert_allclose(
        ranking.predict(panel, a, model, (seeds, positions)), expected
    )
    support, intervals = ranking.stability(panel, [a, b], model, repeats=100, seed=91)
    np.testing.assert_allclose(support, [0.5, 0.5])
    np.testing.assert_array_equal(intervals[0], intervals[1])
    assert intervals[0, 1] > intervals[0, 0]


def test_tied_winners_share_exactly_one_vote_per_draw():
    scores = np.array([[0.8, 0.8, 0.2], [0.3, 0.1, 0.4], [0.7, 0.7, 0.7]])
    np.testing.assert_allclose(ranking.winner_support(scores), [5 / 18, 5 / 18, 4 / 9])


def test_cross_validation_omits_every_condition_of_each_scored_policy(monkeypatch):
    # A and B tie on easy. All simulated predictions tie so no hardware
    # ranking can be inferred even where the human counts differ.
    labels = {
        (name, cond): binary(hits)
        for name, counts in zip("ABC", [(18, 6), (13, 6), (11, 1)], strict=True)
        for cond, hits in zip(("nominal", "easy"), counts, strict=True)
    }
    panel = {k: cell(10) for k in labels}
    trained = []
    calls = []
    fit, predict = ranking.fit, ranking.predict

    def fit_spy(panel, subset, recipe):
        omitted = frozenset("ABC").difference(k[0] for k in subset)
        assert set(subset) == {k for k in labels if k[0] not in omitted}
        model = fit(panel, subset, recipe)
        model["omitted"] = omitted
        trained.append(omitted)
        return model

    def predict_spy(panel, key, model):
        assert key[0] in model["omitted"]
        calls.append((key, model))
        return predict(panel, key, model)

    monkeypatch.setattr(ranking, "fit", fit_spy)
    monkeypatch.setattr(ranking, "predict", predict_spy)
    scores = ranking.cross_validate(panel, labels, "strict")
    assert Counter(trained) == Counter(
        map(frozenset, ("A", "B", "C", "AB", "AC", "BC"))
    )
    assert scores["pairs"] == scores["ties"] == 5
    assert scores["correct"] == 0
    assert len(scores["leave_policy_out"]) == len(labels)
    for key, model in calls[: len(labels)]:
        assert model["omitted"] == {key[0]}
    pair_calls = calls[len(labels) :]
    assert len(pair_calls) == 2 * scores["pairs"]
    for i, row in enumerate(scores["leave_pair_out"]):
        (a, m1), (b, m2) = pair_calls[2 * i : 2 * i + 2]
        assert m1 is m2 and m1["omitted"] == {a[0], b[0]}
        assert a[1] == b[1] == row["condition"]
        assert a[0] == row["better"] and b[0] == row["worse"]
        assert row["human_gap"] == pytest.approx(
            np.mean(labels[a]) - np.mean(labels[b])
        )
        assert row["human_gap"] > 0


def test_tight_is_a_predictor_only_and_early_success_retains_its_peak():
    trace1 = trace([0.1, 0.8, 0.7], [0, 0, 0])
    assert trace1["tight"] == 1 and trace1["sim_sr"] == 0
    trace2 = trace([0.1, 0.6], [0, 0.17])
    assert trace2["tight"] == 0 and trace2["sim_sr"] == 1
    assert trace2["mean_peak_iou"] == pytest.approx((0.1 + 0.6 * 10) / 11)
