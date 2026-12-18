"""Guards for the policy-level holdout in Jeju tuning."""

import runpy
from pathlib import Path

import pytest

from dual_flexiv_control.real2sim.pusht.closed_loop.partition import partition


def fixture():
    return {
        "revision": "rev",
        "config": {"val": ["b"], "test": ["c"]},
        "episodes": [
            {"id": f"{d}/ep{i}.npz", "condition": "default", "split": s, "position": i}
            for d, s in [("a", "train"), ("b", "val"), ("c", "test")]
            for i in range(20)
        ],
        "model": {
            "parameters": [0.01],
            "fitted": [0.01],
            "registration": {},
            "servo": [],
            "winner": "fitted",
        },
        "scoring": {"rules": {"calibrated": {}}, "metrics": {"val": {"tp": 99}}},
    }


def test_partition_does_not_forward_validation_metrics_or_model_selection():
    m = fixture()
    training = partition(m, "train")
    assert "metrics" not in training["scoring"] and "winner" not in training["model"]
    assert len(training["episodes"]) == 20
    reserved = partition(m, "holdout")
    assert {e["id"][0] for e in reserved["episodes"]} == {"b", "c"}
    assert len(reserved["episodes"]) == 40
    for e in m["episodes"][20:]:
        e["success"] = True
        e["goal"] = [999] * 3
    assert partition(m, "train") == training


def test_reject_mixed_policy_incomplete_cells_and_validation_parameters():
    m = fixture()
    m["episodes"][-1]["split"] = "train"
    with pytest.raises(ValueError, match="split"):
        partition(m, "train")
    m = fixture()
    m["episodes"].pop()
    with pytest.raises(ValueError, match="complete"):
        partition(m, "train")
    m = fixture()
    m["model"]["parameters"] = [0.99]
    with pytest.raises(ValueError, match="training-only"):
        partition(m, "train")


def test_common_resets_ignore_outcomes_and_holdout():
    pytest.importorskip("numba")
    pytest.importorskip("cv2")
    panel = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/eval_pusht_panel.py")
    )
    data = {}
    for d, split, day, x in [
        ("a", "train", "2026-11-25", 0.5),
        ("b", "val", "2026-11-25", 1.0),
        ("c", "train", "2026-11-19", 0.55),
    ]:
        cases = [
            {
                "id": f"{d}/ep{i}.npz",
                "position": i,
                "condition": "default",
                "split": split,
                "at": day,
                "initial": [x, 0, 0],
                "goal": [0, 0, 0],
                "source": "static",
                "initial_source": "camera",
                "home": None,
                "q0": [0] * 7,
                "success": True,
            }
            for i in range(20)
        ]
        data[d, "nominal"] = {
            "cases": cases,
            "settings": {"camera": "high_right", "checkpoint": d, "prompt": "push"},
            "server": None,
        }
    rows = panel["reference_resets"](data, "nominal")
    assert len(rows) == 20
    assert all(r["initial"][0] == 0.5 and "success" not in r for r in rows)
    groups = panel["panel_groups"](data, {"nominal": rows})
    assert (
        groups["a", "nominal"]["cases"][0]["initial"]
        == groups["b", "nominal"]["cases"][0]["initial"]
    )
