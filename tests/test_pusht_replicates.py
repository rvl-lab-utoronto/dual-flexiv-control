"""Exercise matched-seed evaluation without a policy or GPU."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import eval_pusht_replicates as replicates


@pytest.mark.parametrize(
    "seeds", [[], [17, 17], [17, 571], [9901], [-1], [True], [1.0], ["17"]]
)
def test_reject_invalid_or_original_seeds(seeds):
    with pytest.raises(ValueError, match="distinct new nonnegative integer seeds"):
        replicates.check_seeds(seeds, [571, 9901])


def test_accept_new_seeds_including_zero():
    replicates.check_seeds([0, 17, 23], [571, 9901])


def test_publish_only_valid_first_hit_batches(tmp_path, monkeypatch):
    opts = SimpleNamespace(seed=17)
    calibrated = {"iou_threshold": 0.59, "min_eef_y_m": 0.17}
    model = {"scoring": {"rules": {"calibrated": calibrated}}}
    job = {"checkpoint": "example", "sha256": {"weights": "test"}}
    goal = np.zeros(3)
    initial = np.array([0.3, 0.0, 0.0])
    q = np.tile(replicates.loop.controller.HOME, (3, 1))
    cases = [
        {
            "id": f"example/easy/{i:02d}.npz",
            "position": i,
            "budget": 1500,
            "q0": q[0],
            "initial": initial,
            "goal": goal,
        }
        for i in range(20)
    ]
    attempts = []

    def simulate(opt, model, key, group, net, assets, work):
        attempts.append(work)
        rule = model["scoring"]["rules"]["calibrated"]
        for case in group["cases"]:
            # Hit at frame 1 and then drift. On the first attempt the last
            # case ends after two steps without a hit, so it is incomplete.
            incomplete = len(attempts) == 1 and case["position"] == 19
            pose = np.array([initial, initial if incomplete else goal, initial])
            trial = SimpleNamespace(
                rule=rule,
                case=case,
                limit=case["budget"],
                env=SimpleNamespace(goal=goal),
                q=q,
                pose=pose,
                tip=np.zeros((3, 2)),
                eef=replicates.rank.score.geometry.forward(q, 0.0)[:, 1],
                ious=replicates.loop.success.overlaps(pose, goal),
            )
            replicates.loop.Trial.save(trial, work / case["id"])

    monkeypatch.setattr(replicates.loop, "run_group", simulate)
    args = (opts, model, {"cases": cases}, job, "easy", None, tmp_path, tmp_path)
    target = tmp_path / "17/example/easy"
    with pytest.raises(ValueError, match=r"unexpected stopping time .*19\.npz"):
        replicates.evaluate(*args, "benchmark")
    assert not target.exists()

    replicates.evaluate(*args, "benchmark")
    record = json.loads((target / "run.json").read_text())
    assert record["early_stop"] is True
    assert record["seed"] == opts.seed
    assert record["horizon"] == 1500
    with np.load(target / "00.npz", allow_pickle=False) as data:
        np.testing.assert_allclose(data["ious"], [0.0, 1.0])

    replicates.evaluate(*args, "benchmark")
    with pytest.raises(ValueError, match="incomplete or mismatched batch"):
        replicates.evaluate(*args, "changed")
    assert len(attempts) == 2
