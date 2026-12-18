"""Exercise the study lifecycle without a simulator or an external proposer."""

import json
from typing import ClassVar

import numpy as np
import pytest

from dual_flexiv_control.real2sim.sysid.core import Knob, score, study


class LinearProblem:
    title = "Linear response"
    unit = "mm"
    knobs: ClassVar = {"gain": Knob(1, 0, 4, "Response multiplier")}
    fingerprint = "private-dataset"

    def __init__(self):
        self.calls = []
        self.targets = {"train": [2, 4], "val": [2, 4]}

    def evaluate(self, parameters, split):
        assert split in ("train", "val")
        k = parameters["gain"]
        self.calls.append((split, k))
        return np.array([self.targets[split]]), np.array([[k, 2 * k]])

    def export(self, parameters, folder):
        (folder / "model.json").write_text(json.dumps(parameters))


def test_fit_export_restart_and_new_data(tmp_path):
    problem = LinearProblem()
    with study(problem, tmp_path) as run:
        best = run.fit(["gain"], rounds=2)
        assert best["parameters"] == {"gain": 2}
        assert best["train"]["mae"] == 0
        assert all(split == "train" for split, _ in problem.calls)
        folder = run.folder / best["id"]
        assert json.loads((folder / "model.json").read_text()) == best["parameters"]
        with np.load(folder / "train.npz") as replay:
            np.testing.assert_array_equal(replay["predicted"], [[2, 4]])
        result = run.validate()
        assert result["improved"] and result["recommended"] == best["id"]
        assert [k for split, k in problem.calls if split == "val"] == [1, 2]

    problem.calls.clear()
    with study(problem, tmp_path) as resumed:
        assert resumed.trial({"gain": 2}, "Repeat") == best
        assert resumed.validate() == result
        assert not problem.calls
    problem.fingerprint = "different"
    with study(problem, tmp_path) as fresh:
        assert not fresh.trials


def test_proposer_only_receives_training_summary(tmp_path):
    problem = LinearProblem()
    with study(problem, tmp_path) as run:
        run.trial({"gain": 1.5}, "private-note")
        run.validate()

        def propose(context, schema):
            rows = [{"parameters": t["parameters"], "train": t["train"]} for t in run.trials]
            assert context["best"] == rows[1] and context["recent"] == rows
            assert "private" not in json.dumps([context, schema])
            assert "val" not in context
            return {"parameters": {"gain": 2}, "reason": "Remove negative bias"}

        assert run.ask(propose)["train"]["bias"] == 0
        assert problem.calls[-1] == ("train", 2)


@pytest.mark.parametrize("params", [
    {}, {"gain": -1}, {"gain": 5}, {"gain": True}, {"gain": "2"}, {"gain": np.nan},
    {"gain": 2, "split": "test"}, {"gain": {"train": {"mae": 0}}},
])
def test_reject_invalid_proposal_before_replay(tmp_path, params):
    problem = LinearProblem()
    with study(problem, tmp_path) as run:
        with pytest.raises(ValueError):
            run.ask(lambda *_: {"parameters": params, "reason": "Invalid"})
        assert problem.calls == [("train", 1)]


@pytest.mark.parametrize(("actual", "predicted"), [
    ([], []), (1, 1), ([1], [[1]]), ([[[1]]], [[[1]]]), ([np.nan], [1]), ([1], [np.inf]),
])
def test_malformed_scores(actual, predicted):
    with pytest.raises(ValueError):
        score(actual, predicted)


def test_reject_changed_observations(tmp_path):
    problem = LinearProblem()
    with study(problem, tmp_path) as run:
        run.trial({}, "Baseline")
        problem.targets["train"] = [3, 6]
        with pytest.raises(ValueError, match="observations changed"):
            run.trial({"gain": 3}, "Changing the target must not improve the fit")
        assert len(run.trials) == 1


# Each target regresses exactly one validation metric while improving the other two.
@pytest.mark.parametrize("target", [[1.125, 3.25], [-1, 4], [2, 2.8]], ids=["mae", "rmse", "peak"])
def test_reject_validation_regression(tmp_path, target):
    problem = LinearProblem()
    problem.targets["val"] = target
    with study(problem, tmp_path) as run:
        winner = run.trial({"gain": 2}, "Exact training fit")
        result = run.validate()
        assert run.best == winner
        assert not result["improved"]
        assert result["recommended"] == run.trials[0]["id"]
