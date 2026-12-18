"""End-to-end ranking checks with fake policies and complete synthetic cells."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("cv2")

rank = runpy.run_path(str(Path(__file__).parents[1] / "scripts/rank_pusht_panel.py"))
runner = rank["runner"]
rule = {"iou_threshold": 0.59, "min_eef_y_m": 0.17}
manifest = {
    "revision": "demo",
    "scoring": {"rules": {"calibrated": rule}},
    "config": {"val": ["D"], "test": ["E"]},
}


def plan(policy_names):
    groups = {}
    for ck in policy_names:
        for cond in runner.CONDITIONS:
            cases = [
                {
                    "id": f"{ck}/{cond}/{p}.npz",
                    "at": "2026-11-24",
                    "condition": "default" if cond == "nominal" else cond,
                    "position": p,
                    "initial": [0, 0, 0],
                    "q0": [0] * 7,
                    "goal": [1, 0, 0],
                    "home": None,
                    "initial_source": "camera",
                    "source": "static",
                    "split": "train" if ck in "ABC" else "test",
                    "budget": 1500,
                    "success": p < (ord(ck) - 64) * 3,
                }
                for p in range(20)
            ]
            settings = {
                "checkpoint": ck,
                "camera": runner.SLOTS[cond],
                "prompt": "push",
            }
            groups[ck, cond] = {"settings": settings, "cases": cases}
    return groups


def panels(tmp_path, part, policies):
    training = plan("ABC")
    cases = {c: runner.reference_resets(training, c) for c in runner.CONDITIONS}
    paths = []
    for seed in (17, 83):
        path = tmp_path / f"{part}-{seed}"
        path.mkdir()
        meta = {
            "revision": "demo",
            "rule": rule,
            "partition": part,
            "seed": seed,
            "policy_settings": {p: "push" for p in policies},
            "cases": cases,
            "source": {"runner": "ABC"},
        }
        (path / "panel.json").write_text(json.dumps(meta))
        paths.append(path)
    return paths


def test_panel_signature_requires_same_controller_independent_seeds_and_new_checkpoints(
    tmp_path,
):
    paths = panels(tmp_path, "holdout", "DE")
    inputs = rank["panel_inputs"]
    inputs(paths, "holdout", plan("ABC"), manifest)
    with pytest.raises(ValueError, match="distinct seeds"):
        inputs([paths[0], paths[0]], "holdout", plan("ABC"), manifest)
    path = paths[0] / "panel.json"
    cfg = json.loads(path.read_text())
    cfg["source"]["runner"] = "changed"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="same simulator"):
        inputs(paths, "holdout", plan("ABC"), manifest)
    cfg["policy_settings"]["A"] = "push"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="overlap"):
        inputs(paths, "holdout", plan("ABC"), manifest)


@pytest.mark.parametrize(
    ("method", "metric"),
    [("select", "pair_regret"), ("stable", "resampled_pair_regret")],
)
def test_validation_never_refits_or_uses_labels_for_predictions(
    tmp_path, monkeypatch, method, metric
):
    train, hold = plan("ABC"), plan("DE")
    paths = panels(tmp_path, "train", "ABC")
    reserved = panels(tmp_path, "holdout", "DE")

    def fake_read(path, case, rule, limit):
        reached = case["position"] < (ord(case["id"][0]) - 64) * 3
        return (
            np.array([0.0, 0.8 if reached else 0.1]),
            np.array([0.3, 0.2]),
            None,
            None,
            1500,
        )

    monkeypatch.setattr(rank["score"], "read_trajectory", fake_read)
    dest = tmp_path / "frozen.json"
    rank["freeze"](paths, train, manifest, method, dest)
    frozen = json.loads(dest.read_text())
    assert frozen["fit"] == method
    scores = frozen["validation_on_training"]
    assert scores[frozen["model"]["recipe"]][metric] == min(
        r[metric] for r in scores.values()
    )

    def fail(*args):
        raise AssertionError("no label fitting on holdout")

    monkeypatch.setattr(rank["ranking"], "fit", fail)

    def validate(suffix):
        return rank["validate"](
            reserved, train, manifest, hold, frozen, tmp_path / f"{suffix}.json"
        )

    forecast = rank["forecast"](
        reserved,
        train,
        manifest,
        frozen,
        tmp_path / "forecast.json",
        ["D/easy", "E/easy"],
    )
    assert len(forecast["cells"]) == 2
    assert all(
        "human_sr" not in row and "win_support" in row for row in forecast["cells"]
    )
    first = validate("first")
    assert first["by_condition"]["nominal"]["calibrated"]["picked"] == ["E"]
    assert first["calibrated"]["pairs"] == 40
    for case in hold["E", "nominal"]["cases"]:
        case["success"] = False
    second = validate("second")
    assert second["by_condition"]["nominal"]["calibrated"]["hardware_best"] == ["D"]
    assert (tmp_path / "first.predictions.json").read_bytes() == (
        tmp_path / "second.predictions.json"
    ).read_bytes()
    with pytest.raises(ValueError, match="frozen artifact"):
        validate("first")
    frozen["settings"]["seeds"][1] += 1
    with pytest.raises(ValueError, match="panels differ"):
        validate("third")


def test_hardware_and_model_ties_do_not_produce_false_wins():
    keys = [("A", "easy"), ("B", "easy"), ("C", "easy")]
    labels = dict(zip(keys, [[True] * 20, [False] * 20, [True] * 20], strict=True))
    values = {k: 0.5 for k in keys}
    stat = rank["condition_metrics"](labels, values)
    assert stat["r"] is None and stat["pairs"] == stat["ties"] == 2
    assert stat["correct"] == 0
    assert stat["regret"] == pytest.approx(1 / 3)
    np.testing.assert_allclose(rank["hardware_support"](labels), [0.5, 0, 0.5])


def test_nominal_robustness_requires_the_auxiliary_view():
    keys = [("A", "nominal"), ("B", "hard")]
    assert rank["requirements"](keys, "robust") == set(keys) | {("A", "easy")}
    assert rank["requirements"](keys, "precision") == set(keys)
