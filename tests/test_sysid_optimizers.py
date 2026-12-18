"""The optimizer can request bounded evaluations, independent of the simulator."""

import pytest

from dual_flexiv_control.real2sim.sysid.core import Knob
from dual_flexiv_control.real2sim.sysid.optimizers import OPTIMIZERS, search

KNOBS = {
    "x": Knob(-190.0, -200.0, 200.0, "large range"),
    "y": Knob(0.007, 0.005, 0.025, "small range"),
}
START = {"y": 0.007, "x": -190.0}


def loss(p):
    return ((p["x"] - 70) / 400)**2 + ((p["y"] - 0.020) / 0.020)**2


@pytest.mark.parametrize("method", ["pattern", "de", "cmaes"])
@pytest.mark.parametrize("budget", [1, 2, 7, 160])
def test_budget_order_bounds_and_reproducibility(method, budget):
    def run():
        seen = []

        def evaluate(params):
            assert len(seen) < budget
            assert params.keys() == KNOBS.keys()
            for name, knob in KNOBS.items():
                assert knob.low <= params[name] <= knob.high
            seen.append(params)
            return loss(params)

        best = search(method, evaluate, START, KNOBS, budget=budget)
        assert len(seen) == budget
        assert seen[0] == START
        assert best == min(seen, key=loss)
        if budget == 160:
            assert loss(best) < 0.001
        return seen

    assert run() == run()


def test_pattern_reaches_opposite_bounds_in_one_sweep():
    initial = {"x": -200.0, "y": 0.025}
    best = search("pattern", lambda p: -p["x"] + p["y"], initial, KNOBS, budget=3)
    assert best == {"x": 200.0, "y": 0.005}


@pytest.mark.parametrize("method", ["de", "cmaes"])
def test_seed_changes_candidates_in_one_dimension(method):
    def run(seed):
        points = []
        search(method, lambda p: points.append(p["x"]) or 1, {"x": 0.0},
               {"x": KNOBS["x"]}, budget=40, seed=seed)
        return points

    assert run(22) != run(23)


def test_custom_backend_receives_unit_box_and_cannot_exceed_budget(monkeypatch):
    def custom(score, start, cost, rng):
        assert cost == loss(START)
        assert start == pytest.approx([0.025, 0.1])
        score([2.0, -1.0])
        score([0.5, 0.5])

    monkeypatch.setitem(OPTIMIZERS, "custom", custom)
    seen = []
    search("custom", lambda p: seen.append(p) or loss(p), START, KNOBS, budget=2)
    assert seen == [START, {"x": 200.0, "y": 0.005}]


@pytest.mark.parametrize("budget", [0, -1, 0.5, True])
def test_bad_budget_never_evaluates(budget):
    with pytest.raises(ValueError, match="budget"):
        search("de", pytest.fail, START, KNOBS, budget=budget)


def test_reject_invalid_configuration_and_objective():
    with pytest.raises(ValueError, match="unknown optimizer"):
        search("missing", pytest.fail, START, KNOBS, budget=1)
    with pytest.raises(ValueError, match="match"):
        search("de", pytest.fail, {"x": 1}, KNOBS, budget=2)
    with pytest.raises(ValueError, match="bounds"):
        search("de", pytest.fail, {"x": 0}, {"x": Knob(0, 0, 0, "")}, budget=2)
    with pytest.raises(ValueError, match="finite"):
        search("pattern", lambda p: float("nan"), START, KNOBS, budget=1)
