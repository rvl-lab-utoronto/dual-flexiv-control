"""Synthetic replay tests with an optional isolated MuJoCo check."""

import json
import os
from functools import partial
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")

from dual_flexiv_control.real2sim.candidates import compliant
from dual_flexiv_control.real2sim.sysid.code_replay import CodeReplay
from dual_flexiv_control.real2sim.sysid.discovery import Replay, compile_proposal


@pytest.fixture
def contacts(tmp_path):
    manifest = {"episodes": [], "events": {}, "probes": []}
    arrays = {}
    rng = np.random.default_rng(5)
    for split, groups in (("train", ["A", "B", "A"]), ("val", ["C"])):
        manifest["events"][split] = []
        for i, group in enumerate(groups):
            name = f"private-{split}-{i}"
            manifest["events"][split].append({"probe": name, "episode": name})
            manifest["episodes"].append({"id": name, "run_id": "private-" + group, "split": split})
            manifest["probes"].append({"name": name, "split": split, "episode": name})
        scalars = rng.normal(size=(len(groups), 22))
        scalars[:, 0] = 1
        scalars[:, 1] = np.arange(len(groups)) - 1
        force = rng.normal(size=(len(groups), 20))
        if split == "val":
            force[:, 4:] = 12345.0
        arrays[f"{split}_scalars"] = scalars
        arrays[f"{split}_force"] = force
    np.savez(tmp_path / "probes.npz", **arrays)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


def test_force_disjoint_session_workers_and_validation(contacts):
    replay = CodeReplay(contacts, "compliant")
    assert replay.unit == "N"
    assert replay.sources == {"compliant.py": Path(compliant.__file__).read_text()}
    data = replay.experiment_inputs()
    assert data["folds"] == [[0, 2], [1]]
    assert "12345.0" not in json.dumps(data) and "private" not in json.dumps(data)
    data["train"][0]["data_out"][0] = [-999]
    assert replay.experiment_inputs()["train"][0]["data_out"][0] != [-999]
    calls = []
    edits = {"compliant.py": "raise AssertionError('never import on host')"}

    def worker(sources, program, inputs):
        assert sources == edits
        assert "import compliant" in program
        assert set(inputs) == {"train", "queries"}
        assert "private" not in json.dumps(inputs) and "12345.0" not in json.dumps(inputs)
        assert all(set(r) == {"dt", "scalars", "data_in"} for r in inputs["queries"])
        assert all(len(r["data_in"]) == 4 and len(r["scalars"]) == 22 for r in inputs["queries"])
        fit = [row["scalars"][1] for row in inputs["train"]]
        query = [row["scalars"][1] for row in inputs["queries"]]
        calls.append((fit, query))
        return {"predictions": [[x] * 16 for x in query]}

    y, pred, diagnostics = replay.evaluate(edits, "train", worker)
    assert calls == [([0], [-1, 1]), ([-1, 1], [0])]
    np.testing.assert_array_equal(pred[:, 0], [-1, 0, 1])
    assert y.shape == pred.shape == (3, 16)
    assert diagnostics["impact"]["samples"] == 6
    y, _, _ = replay.evaluate(edits, "val", worker)
    assert calls[-1] == ([-1, 0, 1], [-1])
    assert np.all(y == 12345)
    with pytest.raises(ValueError, match="train or val"):
        replay.evaluate(edits, "test", worker)
    assert len(calls) == 3


def test_force_same_baseline_as_equation_match(contacts, monkeypatch):
    editable = CodeReplay(contacts, "compliant")
    reference = Replay(contacts, "compliant")
    equation, _ = compile_proposal(reference.reference)
    monkeypatch.setattr(compliant, "coefficients", None)

    # Exercise the original simulator against the adapter's data. Never import edits.
    def original(sources, program, inputs):
        compliant.fit([{k: np.asarray(v) for k, v in row.items()} for row in inputs["train"]])
        return {"predictions": [
            compliant.rollout(np.asarray(row["data_in"]), np.asarray(row["scalars"]), row["dt"], 16)
            .ravel().tolist() for row in inputs["queries"]]}

    for split in ("train", "val"):
        expected = reference.evaluate(equation, {}, "ridge", split)
        actual = editable.evaluate(editable.sources, split, original)
        for result, baseline in zip(actual[:2], expected[:2], strict=True):
            np.testing.assert_allclose(result, baseline, atol=1e-10)


@pytest.mark.parametrize("bad", [
    None, {"mae": 0}, {"predictions": []}, {"predictions": [[1] * 15]},
    {"predictions": [[None] * 16]}, {"predictions": [["0.1"] * 16]},
    {"predictions": [[float("nan")] * 16]}, {"predictions": [[1] * 16], "mae": 0},
])
def test_reject_invalid_worker_outputs(contacts, bad):
    replay = CodeReplay(contacts, "compliant")
    with pytest.raises(ValueError):
        replay.evaluate(replay.sources, "val", lambda *args: bad)


@pytest.fixture
def tower(tmp_path):
    pytest.importorskip("mujoco")
    manifest = {
        "config": {"block_mass_kg": 0.12, "finger_size": [0.009, 0.0145, 0.035],
                   "block_size": [0.15, 0.05, 0.03], "private": "private"},
        "model": {"friction": 0.1, "by_slot": {"1:0": 0.3, "private": 9.8}},
        "probes": [],
    }
    for i, split in enumerate(("train", "val", "test")):
        name = f"probe_{i:03d}"
        camera = {"out_mm": 10.5 + i, "layer": 2, "slot": 0, "private": "private"}
        manifest["probes"].append({"name": name, "split": split, "episode": f"private-{i}",
                                   "layers": 3, "camera": camera})
        if split != "test":
            tip = [[-0.075, 0, 0.045], [-0.065, 0, 0.045]]
            np.savez(tmp_path / f"{name}.npz", tip=tip, times=[0, 0.1])
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return CodeReplay(tmp_path, "tower")


def test_tower_pose_measurement_outside_worker(tower):
    from dual_flexiv_control.real2sim import scene

    assert tower.sources == {"scene.py": Path(scene.__file__).read_text()}
    assert tower.unit == "mm"
    experiment = tower.experiment_inputs()
    assert "private" not in json.dumps(experiment)
    assert len(experiment["probes"]) == 1
    assert experiment["probes"][0]["camera"] == {"out_mm": 10.5, "layer": 2, "slot": 0}

    def worker(sources, program, inputs):
        assert "import scene" in program and "private" not in json.dumps(inputs)
        assert set(inputs["probes"][0]) == {"layers", "gap_m", "times", "tip"}
        assert inputs["by_slot"] == {"1:0": 0.3}
        poses = np.zeros((9, 7))
        poses[:, 3] = 1
        poses[[2, 8], 0] = 0.05
        poses[4, 0] = 0.012
        return {"poses": [poses.tolist()]}

    y, pred, diagnostics = tower.evaluate(tower.sources, "train", worker)
    np.testing.assert_allclose(pred, [12])
    np.testing.assert_allclose(y, [10.5])
    assert diagnostics["center"]["bias"] == pytest.approx(1.5)
    val, _, _ = tower.evaluate(tower.sources, "val", worker)
    np.testing.assert_allclose(val, [11.5])


@pytest.mark.parametrize("shape", [(1, 8, 7), (1, 9, 7), (1, 9, 3)])
def test_tower_rejects_wrong_shape_or_zero_quaternions(tower, shape):
    with pytest.raises(ValueError):
        tower.evaluate(tower.sources, "val", lambda *args: {"poses": np.zeros(shape).tolist()})


@pytest.mark.skipif(os.getenv("DFC_TEST_SYSID_DOCKER") != "1", reason="requires local Docker")
def test_direct_scene_replay_inside_container(tower):
    from dual_flexiv_control.real2sim.sysid import codebox

    run = partial(codebox.execute, codebox.resolve_image())
    original = tower.sources["scene.py"]
    revised = original.replace('solref=".010 1"', 'solref=".022 1.4"')
    y, pred, _ = tower.evaluate(tower.sources, "train", run)
    actual, candidate, _ = tower.evaluate({"scene.py": revised}, "train", run)
    np.testing.assert_array_equal(actual, y)
    assert not np.allclose(candidate, pred)
