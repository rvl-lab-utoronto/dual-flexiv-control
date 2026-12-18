"""Synthetic candidate panels with no policy weights or hardware observations."""

import csv
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
from test_pusht_candidates import rank, save, synthesize

script = Path(__file__).resolve().parents[1] / "scripts/summarize_pusht_candidates.py"
summary = runpy.run_path(str(script))
candidate = summary["candidates"]
conditions = summary["CONDITIONS"]
seeds = [571, 9901]


def traces(path, name, cond, hit=False):
    q = np.zeros((2, 7))
    pose = np.zeros((2, 3))
    goal = [1.0, 1.0, 0.0]
    if hit:
        pose[1] = goal
    values = {
        "budget": 1,
        "goal": goal,
        "q": q,
        "pose": pose,
        "tip": np.zeros((2, 2)),
        "ious": [0.0, float(hit)],
        "eef": rank.score.geometry.forward(q, 0.0)[:, 1],
    }
    (path / name / cond).mkdir(parents=True)
    for i in range(20):
        key = f"{name}/{cond}/{i:02d}.npz"
        np.savez(path / key, case=key, **values)


@pytest.fixture
def panel(tmp_path):
    base = synthesize(tmp_path)
    stable = base / "ranking/stable.json"
    frozen = json.loads(stable.read_text())
    blank = np.zeros((2, 20, len(rank.ranking.FEATURES)))
    frozen.update(
        fit="stable",
        training_panel=[
            {"checkpoint": "bf71demo", "condition": c, "features": blank.tolist()}
            for c in conditions
            if c != "hard"
        ],
    )
    save(stable, frozen)
    template = json.loads((base / "panels/train-571/panel.json").read_text())
    root = base / "candidates"

    def add(run, name):
        config = {
            "revision": base.name,
            "partition": "prospective",
            "frozen": rank.digest(frozen),
            "wrapper_sha256": candidate.loop.hash_file(Path(candidate.__file__)),
            "panel": frozen["settings"]["panel"],
            "prompt": "push",
            "candidates": {
                name: {
                    "input": {"name": name, "checkpoint": "/remote/only"},
                    "sha256": {
                        "weights": "a" * 64,
                        "tokenizer": "b" * 64,
                        "normalization": "c" * 64,
                    },
                }
            },
        }
        paths = []
        for seed in seeds:
            path = root / f"{run}-{seed}"
            save(path / "panel.json", dict(config, seed=seed))
            for c in conditions:
                traces(path, name, c, hit=seed == 571 and c == "easy")
            paths.append(path)
        report = candidate.forecasts(
            paths,
            config,
            [(name, c) for c in conditions],
            frozen,
            template["cases"],
            template["rule"],
        )
        save(root / f"{run}.json", report)

    add("perclip-01", "01_diff")
    return base, add


def test_cli_uses_paired_bootstrap_and_only_complete_ours(panel, tmp_path, monkeypatch):
    base, _ = panel
    stable = base / "ranking/stable.json"
    before = stable.read_bytes()
    incomplete = summary["summarize"](tmp_path, ["perclip-01"])
    assert incomplete["reference"]["hard_source"] == "missing"
    for r in incomplete["rows"]:
        if r["condition"] in ("hard", "mean"):
            assert r["policy"] == "01_diff"
            assert r["p_ahead_ours"] is None
    for seed in seeds:
        traces(base / f"panels/train-{seed}", "bf71demo", "hard")
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--root",
            str(tmp_path),
            "--output",
            str(out),
            "--runs",
            "perclip-01",
        ],
    )
    summary["main"]()
    report = json.loads((out / "summary.json").read_text())
    assert report["reference"]["hard_source"] == "trajectories"
    with (out / "summary.csv").open() as f:
        assert len(list(csv.DictReader(f))) == len(report["rows"]) == 30
    rows = {
        (r["seed"], r["condition"]): r
        for r in report["rows"]
        if r["policy"] == "01_diff"
    }
    assert rows[571, "mean"]["p_ahead_ours"] == 1
    assert rows[9901, "mean"]["p_ahead_ours"] == 0
    # Pooled draws tie exactly when both resampled seeds are 9901.
    avg = rows["pooled", "mean"]
    assert avg["predicted_sr"] == pytest.approx(
        np.mean([rows["pooled", c]["predicted_sr"] for c in conditions])
    )
    assert avg["p_ahead_ours"] == pytest.approx(0.75, abs=0.025)
    assert avg["win_support"] == pytest.approx(
        avg["p_ahead_ours"] + avg["p_tie_ours"] / 2
    )
    assert stable.read_bytes() == before


def test_rejects_mixed_inputs_and_incomplete_evidence(panel, tmp_path):
    base, add = panel
    root = base / "candidates"
    add("perclip-02", "02_other")
    with pytest.raises(ValueError, match="duplicate"):
        summary["summarize"](tmp_path, ["perclip-01", "perclip-02"])
    path = root / "perclip-01.json"
    original = json.loads(path.read_text())
    for change, match in [
        ({"seeds": seeds[::-1]}, "seed order"),
        ({"frozen": "other"}, "signature"),
        ({"cells": original["cells"][:-1]}, "mixed forecasts"),
        (
            {"cells": [dict(r, predicted_sr=0) for r in original["cells"]]},
            "does not match",
        ),
    ]:
        save(path, {**original, **change})
        with pytest.raises(ValueError, match=match):
            summary["summarize"](tmp_path, ["perclip-01"])
    save(path, original)
    (root / "perclip-01-571/01_diff/easy/00.npz").unlink()
    with pytest.raises(ValueError, match="incomplete or mixed trajectories"):
        summary["summarize"](tmp_path, ["perclip-01"])


def test_identical_position_responses_always_tie():
    blank = np.zeros((2, 20, len(rank.ranking.FEATURES)))
    blank[:, ::2, 0] = 1
    panel = {(p, c): blank for p in ["A", "B", "Ours"] for c in conditions}
    model = {"recipe": "strict", "intercept": -1.0, "weights": [2.0]}
    rows = list(summary["comparisons"](panel, model, ["A", "B"], "pooled", repeats=50))
    for row in rows:
        assert row["interval_low"] < row["interval_high"]
        assert row["p_tie_ours"] == 1
        assert row["sim_delta_low"] == row["sim_delta_high"] == 0
        assert row["delta_interval_low"] == row["delta_interval_high"] == 0
        assert row["win_support"] == pytest.approx(1 / 3)
        if row["policy"] != "Ours":
            assert row["candidate_win_support"] == 0.5


def test_audit_rejects_post_exit_return_but_keeps_prior_alignment():
    audit = runpy.run_path(str(script.with_name("audit_pusht_candidates.py")))
    bounds = (np.array([0.2, -0.4]), np.array([0.7, 0.4]))
    xy = np.array([[0.4, 0.1], [0.7, 0.1], [0.71, 0.1], [0.6, 0.2]])
    overlap = np.array([0.1, 0.8, 0.85, 0.9])
    y = np.array([0.1, 0.1, 0.1, 0.2])
    a, left, exited = audit["before_exit"](overlap, y, xy, *bounds)
    assert exited and len(a) == len(left) == 2
    rule = {"iou_threshold": 0.59, "min_eef_y_m": 0.17}
    cut = rank.ranking.features(a, left, rule, 3)
    assert cut[0] == 0 and cut[1] == 1
    assert cut[-1] == pytest.approx((0.1 + 0.8 * 3) / 4)
    assert rank.ranking.features(overlap, y, rule, 3)[0] == 1
    assert not audit["before_exit"](a, left, xy[:2], *bounds)[2]
    with pytest.raises(ValueError, match="start"):
        audit["before_exit"](overlap, y, xy[2:], *bounds)
