"""CPU checks for full-horizon rollouts against the frozen Push T runner."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import eval_pusht_full_horizon as horizon


def test_early_hit_keeps_full_trace_and_original_score(tmp_path):
    calibrated = {"iou_threshold": 0.59, "min_eef_y_m": 0.17}
    rule = horizon.horizon_rule(calibrated)
    assert calibrated == {"iou_threshold": 0.59, "min_eef_y_m": 0.17}
    assert rule == {**calibrated, "iou_threshold": float("inf")}

    # A perfect hit on frame one followed by loss of alignment.
    trial = SimpleNamespace(
        rule=rule,
        case={"id": "example"},
        limit=2,
        env=SimpleNamespace(goal=np.zeros(3)),
        q=np.zeros((3, 7)),
        pose=np.zeros((3, 3)),
        tip=np.zeros((3, 2)),
        eef=[0.2, 0.2, 0.2],
        ious=[0.1, 1.0, 0.3],
    )
    success = horizon.loop.success
    assert success.passed(trial.ious, trial.eef, calibrated)
    assert not success.passed(trial.ious, trial.eef, rule)
    path = tmp_path / "trace.npz"
    horizon.loop.Trial.save(trial, path)
    with np.load(path, allow_pickle=False) as data:
        assert len(data["q"]) == trial.limit + 1
        np.testing.assert_array_equal(data["ious"], trial.ious)
        score = success.evidence(data["ious"], data["eef"], calibrated)
        assert score["first_success_frame"] == 1


def test_batch_only_resumes_complete_matching_outputs(tmp_path, monkeypatch):
    key = ("example", "easy")
    opts = SimpleNamespace(seed=571)
    cases = [{"id": f"example/easy/{i:02d}.npz", "budget": 2} for i in range(20)]
    target = horizon.batch_path(tmp_path, *key, opts.seed)
    calls = []

    def simulate(options, model, key, group, net, assets, work):
        calls.append(work)
        for i, case in enumerate(group["cases"]):
            path = work / case["id"]
            path.parent.mkdir(parents=True, exist_ok=True)
            # First attempt has a truncated last rollout.
            length = 2 if len(calls) == 1 and i == 19 else 3
            np.savez(path, q=np.zeros((length, 7)))

    monkeypatch.setattr(horizon.loop, "run_group", simulate)
    args = (opts, {}, {"cases": cases}, key, None, tmp_path, tmp_path)
    record = {"horizon": 2, "seed": opts.seed}
    with pytest.raises(ValueError, match="truncated trial"):
        horizon.run_batch(*args, record)
    assert not target.exists()
    horizon.run_batch(*args, record)
    assert len(list(target.glob("*.npz"))) == 20
    horizon.run_batch(*args, record)
    with pytest.raises(ValueError, match="invalid completed batch"):
        horizon.run_batch(*args, {**record, "horizon": 3})
    assert len(calls) == 2
