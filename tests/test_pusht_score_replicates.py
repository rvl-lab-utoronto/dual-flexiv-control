"""Balance and alignment across extra seeds, methods and task conditions."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_pusht_replicates as scorer


def inputs():
    sources = {}
    names = {"example": ["example"] * 4, "second": ["second"] * 4}
    for key, ids in names.items():
        sources[key] = {
            cond: [f"group/{seed}/{ck}" for seed in [7, 8]]
            for cond, ck in zip(scorer.LEVELS, ids, strict=True)
        }
    report = {
        "sources": sources,
        "checkpoints": scorer.CHECKPOINTS,
        "seeds": [7, 8],
        "december": {},
        "december_hashes": {k: {} for k in names},
    }
    jobs = [
        {"checkpoint": k, "conditions": list(scorer.LEVELS), "sha256": {}}
        for k in names
    ]
    plan = {"benchmark": {}, "seeds": [9, 10, 11], "jobs": jobs}
    return report, plan


def batch(cond, seed):
    for pos in range(20):
        yield {
            "condition": scorer.LEVELS[cond],
            "seed": seed,
            "position": pos,
            "return_iou": 0.1 * pos / 20,
        }


def test_join_aligned_seeds(monkeypatch, tmp_path):
    report, plan = inputs()
    panel = {
        name: [r for c in scorer.LEVELS for seed in (7, 8) for r in batch(c, seed)]
        for name in report["sources"]
    }
    monkeypatch.setattr(
        scorer, "fetch_batch", lambda f, m, j, c, s, cases, rule: batch(c, s)
    )
    cases = {c: [] for c in scorer.LEVELS}
    seeds = scorer.merge(panel, report, plan, tmp_path, cases, {})
    assert seeds == [7, 8, 9, 10, 11]
    for group in panel.values():
        assert len(group) == 400
        for i, level in enumerate(scorer.LEVELS.values()):
            rows = group[i * 100 : (i + 1) * 100]
            assert {r["condition"] for r in rows} == {level}
            assert [(r["seed"], r["position"]) for r in rows] == [
                (s, i) for s in seeds for i in range(20)
            ]
    assert scorer.plot.bootstrap(panel)["delta_ci"] == [0, 0]


def test_reject_omissions_and_duplicates():
    report, plan = inputs()
    plan["jobs"][0]["conditions"].pop()
    with pytest.raises(ValueError, match="missing"):
        scorer.validate_plan(report, plan)
    plan["jobs"][0]["conditions"].append("easy")
    with pytest.raises(ValueError, match="duplicate"):
        scorer.validate_plan(report, plan)


def test_roboengine_checkpoint_is_condition_specific():
    report, _plan = inputs()
    ids = scorer.CHECKPOINTS["RoboEngine"]
    report["sources"]["RoboEngine"] = {
        c: [ck] * 2 for c, ck in zip(scorer.LEVELS, ids, strict=True)
    }
    cells = scorer.assignments(report)
    assert cells[ids[0], "nominal"] == cells[ids[-1], "hard"] == "RoboEngine"
    report["sources"]["RoboEngine"]["medium"] = [ids[0]] * 2
    with pytest.raises(ValueError, match="wrong checkpoint"):
        scorer.assignments(report)
