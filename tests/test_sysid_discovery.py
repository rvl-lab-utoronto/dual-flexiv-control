"""Check causal feature parity, session integrity and bounded parameter searches."""

import json

import numpy as np
import pytest

from dual_flexiv_control.real2sim.sysid import discovery
from dual_flexiv_control.real2sim.sysid.__main__ import main
from dual_flexiv_control.real2sim.sysid.compliance import Compliant
from dual_flexiv_control.real2sim.sysid.core import normalize
from dual_flexiv_control.real2sim.sysid.force import Force


@pytest.fixture
def snapshot(tmp_path):
    rng = np.random.default_rng(2)
    manifest = {"events": {}, "episodes": [], "probes": []}
    arrays = {}
    for split, sessions in [("train", ["A", "A", "B"]), ("val", ["C"])]:
        manifest["events"][split] = []
        for i, session in enumerate(sessions):
            name = split + str(i)
            manifest["events"][split].append({"probe": name, "episode": name})
            manifest["episodes"].append({"id": name, "run_id": session, "split": split})
            manifest["probes"].append({"name": name, "episode": name, "split": split})
        y = rng.normal(size=(len(sessions), 20))
        y[:, 4:] += np.arange(len(sessions))[:, None] * 3
        x = rng.normal(size=(len(sessions), 22))
        x[:, 0] = 1
        x[:, 1] = np.arange(len(sessions)) - 1
        x[:, 5] = 0
        arrays[f"{split}_force"], arrays[f"{split}_scalars"] = y, x
    np.savez(tmp_path / "probes.npz", **arrays)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


@pytest.mark.parametrize(("task", "problem"), [("force", Force), ("compliant", Compliant)])
def test_model_parity_and_export(snapshot, task, problem):
    replay = discovery.Replay(snapshot, task)
    original = problem(snapshot)
    actual, expected = original.evaluate(normalize(original.knobs, {}), "val")
    proposal = replay.reference
    equation, _ = discovery.compile_proposal(proposal)
    target, pred, coefficients = replay.evaluate(equation, {}, proposal["readout"], "val")
    np.testing.assert_array_equal(target, actual)
    np.testing.assert_allclose(pred, expected)
    force, scalars = original.data["val"]
    model = {"proposal": proposal, "parameters": {}, "coefficients": coefficients}
    np.testing.assert_allclose(discovery.forecast(model, force[:, :4], scalars), expected)
    with pytest.raises(ValueError):
        replay.evaluate(equation, {}, proposal["readout"], "test")


def test_ridge_holds_out_whole_sessions(snapshot):
    replay = discovery.Replay(snapshot, "compliant")
    eq, _ = discovery.compile_proposal({**replay.reference, "source": "feature_0 = 1"})
    y, pred, _ = replay.evaluate(eq, {}, "ridge", "train")
    np.testing.assert_allclose(pred[:2], y[2].sum() / (16 + 0.8))
    np.testing.assert_allclose(pred[2], y[:2].sum() / (32 + 0.8))
    replay.problem.data["val"][0][:, 4:] = 1e8
    np.testing.assert_array_equal(replay.evaluate(eq, {}, "ridge", "train")[1], pred)


@pytest.mark.parametrize("invalid", [
    {"source": "feature_0 = f0\nfeature_1 = f_prev"}, {"loss": "test"}, {"optimizer": "shell"},
    {"parameters": [{"initial": True, "name": "k", "low": 0, "high": 1}]},
    {"parameters": [{"initial": 0, "name": "k", "low": 1, "high": 2}]},
    {"readout": "ridge", "parameters": [{"initial": 0, "name": "ridge", "low": 0, "high": 1}]},
    {"new_metric": "mae * 0"}, {"parameters": [{}]}, {"source": "feature_0 = actual"},
])
def test_bad_candidate(snapshot, invalid):
    replay = discovery.Replay(snapshot, "force")
    with pytest.raises(ValueError):
        replay.fit({**replay.reference, **invalid}, 4, 0)


@pytest.mark.parametrize("optimizer", ["cmaes", "de", "pattern"])
def test_bounded_cli_subset(snapshot, capsys, optimizer):
    args = ["--snapshot", str(snapshot), "--output", str(snapshot / "out"), "--task", "force"]
    main([*args, "trial", "--params", '{"load_n":0.3}'])
    start = json.loads(capsys.readouterr().out)
    main([*args, "fit", "--optimizer", optimizer, "--budget", "6", "--seed", "3", "--vary", "lag_s"])
    result = json.loads(capsys.readouterr().out)
    assert result["trials"] <= start["trials"] + 5
    assert result["best"]["train"]["mae"] <= start["trial"]["train"]["mae"]
    rows = json.loads((next((snapshot / "out").rglob("study.json"))).read_text())["trials"]
    initial = min(rows[:2], key=lambda x: x["train"]["mae"])
    assert all(t["parameters"]["load_n"] == initial["parameters"]["load_n"] for t in rows[2:])
