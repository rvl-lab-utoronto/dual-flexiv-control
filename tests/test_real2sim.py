"""Hardware-free tests for the DFC real-to-sim boundary."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("mujoco")
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq

from dual_flexiv_control.datasets import EpisodeRef
from dual_flexiv_control.real2sim import (
    contacts,
    experiments,
    pipeline,
    records,
    scene,
    servo,
    validation,
)
from dual_flexiv_control.real2sim.candidates import compliant, sliding

CONFIG = yaml.safe_load((pipeline.HERE.parent / "conf/real2sim_jenga.yaml").read_text())


def test_splits_are_by_session_and_stable_for_new_runs():
    assert records.split_for("2720403_19911135", CONFIG) == "val"
    assert records.split_for("2535343_1a85caa4", CONFIG) == "test"
    assert records.split_for("later", CONFIG) == "train"
    with pytest.raises(ValueError, match="overlap"):
        records.split_for("later", dict(CONFIG, test=CONFIG["val"]))


def test_shared_parquet_and_missing_frames(tmp_path):
    ref = EpisodeRef(tmp_path, "dfc/jenga", 12)
    row = {"data/chunk_index": 2, "data/file_index": 7, "length": 2}
    info = {
        "data_path": "{chunk_index}-{file_index}.parquet",
        "features": {"observation.state": {"names": []}},
    }
    pq.write_table(
        pa.table(
            {
                "episode_index": [10, 12, 12],
                "frame_index": [0, 0, 1],
                "observation.state": [[1], [2], [3]],
                "action": [[3], [2], [1]],
                "viz.tick_timestamp_ns": [11, 12, 13],
            }
        ),
        tmp_path / "2-7.parquet",
    )
    assert records.read_rows(ref, row, info)["action"].ravel().tolist() == [2, 1]
    with pytest.raises(ValueError, match="incomplete"):
        records.read_rows(ref, dict(row, length=3), info)


def test_tracks_ignore_gripper_and_split_on_stale_data():
    n = 60
    time = np.arange(n) * 66666667
    q = np.linspace(0, 0.5, n)[:, None] * np.arange(1, 8)
    features = {
        "action": {"names": ["right.gripper"] + [f"right.q_d.{i}" for i in reversed(range(7))]},
        "observation.state": {"names": [f"right.q.{i}" for i in range(7)]},
    }
    data = {
        "viz.tick_timestamp_ns": time,
        "action": np.column_stack([np.ones(n), q[:, ::-1]]),
        "observation.state": q,
        "viz_meta.right.q.timestamp_ns": time.copy(),
        "viz_meta.right.q.valid": np.ones(n),
        "eval.commanded.right": np.ones(n),
    }
    data["viz_meta.right.q.timestamp_ns"][30] -= 200000000
    tracks = list(records.motions(data, features))
    assert [(t.start, len(t.q)) for t in tracks] == [(0, 30), (31, 29)]
    for track in tracks:
        np.testing.assert_array_equal(track.target, track.q)
        assert np.isnan(track.axial).all()


def test_joint_model_generalizes_without_future_targets():
    u = np.random.default_rng(42).normal(size=(120, 7))
    q = np.vstack([u[0], u[:-1]])
    track = records.Motion("left", 0, q, u, None, None)
    weights = servo.fit([track])
    np.testing.assert_allclose(servo.predict(weights, u[:70]), q[:70], atol=1e-10)


@pytest.mark.parametrize("side,sign", [("left", 1), ("right", -1)])
def test_first_contact_anchors_replay_without_future_load(monkeypatch, side, sign):
    def tip_path(model, tool, track, center, joints):
        return joints[:, :3].copy(), np.tile([float(sign), 0, 0], (len(joints), 1))

    monkeypatch.setattr(contacts, "tip_path", tip_path)
    target = np.zeros((60, 7))
    target[:, 0] = sign * (np.arange(60) - 115) * 0.001
    target[:, 1] = sign * 0.05
    target[:, 2] = 0.165
    load = np.full(60, 1.5)
    load[39:] += 0.5
    track = records.Motion(side, 100, target, target, load, np.arange(60) / 15)
    result = {
        "approach": "left_arm_handoff" if side == "left" else "right_arm",
        "poker": side,
        "top": {"felt": True, "offset_m": 0},
        "tower": {"center_base": [0, 0, 0], "layers": 7, "end_on_layers": [4, 6]},
    }

    def register():
        return contacts.register(track, result, None, None, CONFIG, np.zeros((7, servo.TAPS)))

    (event,), probe = register()
    assert (event["frame"], event["layer"], event["slot"]) == (139, 6, 1)
    np.testing.assert_allclose(event["force"][:4], [0, 0, 0, 0.5])
    np.testing.assert_allclose(event["travel"], np.arange(-3, 17))
    np.testing.assert_allclose(probe["tip"][0], [-0.075, 0.05, 0.165])
    load[40:] += 3.0
    (other,), replay = register()
    assert other["force"][-1] != event["force"][-1]
    np.testing.assert_array_equal(probe["tip"], replay["tip"])
    result["top"] = {"felt": False, "reference": "calibrated_table", "height_m": 0.21,
                     "offset_m": 0.0}
    result["tower"]["gap_m"] = 0.002
    _, spaced = register()
    assert spaced["gap_m"] == 0.002
    np.testing.assert_allclose(spaced["tip"][0], [-0.075, 0.052, 0.165])
    result["top"]["height_m"] = 0.16
    assert register() == ([], None)
    result["top"]["height_m"] = 0.21
    load[45] = np.nan
    assert register() == ([], None)


@pytest.mark.parametrize("model", [sliding, compliant])
def test_force_candidate_is_causal(model):
    x = np.linspace(-1.5, 8, 20)
    train = [
        {
            "data_in": np.linspace(0, 0.4, 4)[:, None],
            "data_out": np.full((16, 1), 0.6),
            "scalars": np.r_[1, 0, x],
            "dt": 1 / 15,
        }
    ]
    model.fit(train)
    before = model.rollout(train[0]["data_in"], train[0]["scalars"], 1 / 15, 16)
    assert before.shape == (16, 1) and np.isfinite(before).all()
    other = train[0]["scalars"].copy()
    other[-7:] = -8
    after = model.rollout(train[0]["data_in"], other, 1 / 15, 16)
    np.testing.assert_allclose(before[:9], after[:9])
    assert after[-1, 0] < before[-1, 0]


def test_invalid_or_regressing_candidate_cannot_win():
    base = {
        "revision": "first",
        "split": "val",
        "ok": True,
        "mae_n": 1.0,
        "rmse_n": 1.0,
        "peak_mae_n": 1.0,
    }
    assert experiments.better(dict(base, mae_n=0.9), base)
    assert not experiments.better(dict(base, mae_n=0.9, peak_mae_n=1.1), base)
    assert not experiments.better(dict(base, ok=False), base)
    for change in ({"revision": "next"}, {"split": "test"}):
        with pytest.raises(ValueError):
            experiments.better({**base, **change}, base)


def test_camera_labels_must_be_independent():
    result = {"block": {"layer": 4, "slot": 1}, "take": {"slot": 1, "out_m": 0.03}}
    assert pipeline.observation(result) is None
    result["take"]["measured"] = True
    result["take_attempts"] = [{"slot": 1, "out_m": 0.018}]
    assert pipeline.observation(result)["out_mm"] == 18


def test_reset_geometry_keeps_separate_replay_files():
    assert scene.tower_file(7) == "tower_7.xml"
    assert scene.tower_file(7, .002) != scene.tower_file(7)
    tower = scene.Tower(scene.build_xml(CONFIG, 7, .12, gap_m=.002), CONFIG)
    assert tower.data.body(scene.block_name(4, 1)).xpos[1] == pytest.approx(.052, abs=.0001)


def test_free_tower_stays_up_then_slides():
    xml = scene.build_xml(CONFIG, 3, 0.12)
    probe = {
        "tip": np.array([[-0.082, 0, 0.045], [-0.077, 0, 0.045], [-0.064, 0, 0.045]]),
        "times": np.array([0, 0.15, 0.7]),
    }
    poses = scene.replay(xml, CONFIG, probe)
    assert poses.shape == (3, 9, 7)
    assert np.abs(poses[1, :, :3] - poses[0, :, :3]).max() < 0.001
    assert poses[2, 4, 0] > 0.005
    assert validation.protrusion_mm(poses, {"layer": 2, "slot": 0}, CONFIG["block_size"]) > 3
    assert poses[2, -1, 2] > 0.07


def test_previous_fit_sees_only_old_training_rows(tmp_path, monkeypatch):
    for key, ids in (("a", ["old"]), ("b", ["old", "new"])):
        folder = tmp_path / "snapshots" / key
        folder.mkdir(parents=True)
        evs = [{"episode": i} for i in ids]
        pipeline.save_json(
            folder / "manifest.json",
            {
                "episodes": [{"id": i} for i in ids],
                "events": {"train": evs},
                "contact_counts": {"train": len(evs)},
            },
        )
        np.savez(
            folder / "probes.npz", train_force=np.arange(len(evs)), train_scalars=np.arange(len(evs))
        )

    def check_data(engine, data, *args):
        with np.load(data / "probes.npz") as z:
            assert z["train_force"].tolist() == [0]
            assert z["val_force"].tolist() == [1]
            assert "test_force" not in z
        return True

    monkeypatch.setattr(experiments, "evaluate", check_data)
    assert experiments.incoming(None, folder, None, {"revision": "a", "winner": {"id": "old"}}, None)


@pytest.mark.slow
def test_native_autosim_evaluation_and_rejection(tmp_path):
    engine = Path("outputs/real2sim/upstream/AutoSim")
    if not engine.is_dir():
        pytest.skip("optional AutoSim checkout not staged")
    snapshot = tmp_path / "snapshots" / "case"
    snapshot.mkdir(parents=True)
    pipeline.save_json(
        snapshot / "manifest.json",
        {"events": {"val": [{}, {}]}, "contact_counts": {"train": 2, "val": 2, "test": 0}},
    )
    np.savez(
        snapshot / "probes.npz",
        train_force=np.zeros((2, 20)),
        val_force=np.ones((2, 20)),
        train_scalars=np.zeros((2, 22)),
        val_scalars=np.zeros((2, 22)),
    )
    baseline = experiments.evaluate(engine, snapshot, tmp_path, experiments.BASELINE, "val")
    assert baseline["ok"] and baseline["mae_n"] == 0
    bad = tmp_path / "bad.py"
    bad.write_text("def rollout(data, scalars, dt, n_steps): return data[:1]")
    outcome = experiments.evaluate(engine, snapshot, tmp_path, bad, "val")
    assert not outcome["ok"]
    saved = tmp_path / "experiments" / outcome["id"] / "score.json"
    assert json.loads(saved.read_text())["error"]


@pytest.mark.slow
def test_agent_program_is_archived_and_scored_before_refit(tmp_path):
    engine = Path("outputs/real2sim/upstream/AutoSim")
    if not engine.is_dir():
        pytest.skip("optional AutoSim checkout not staged")

    def snapshot(name, levels):
        path = tmp_path / "snapshots" / name
        path.mkdir(parents=True)
        events = [{"episode": str(i)} for i in range(len(levels))]
        pipeline.save_json(
            path / "manifest.json",
            {
                "episodes": [{"id": e["episode"]} for e in events],
                "events": {"train": events, "val": [{}, {}]},
                "contact_counts": {"train": len(events), "val": 2, "test": 0},
                "servo": {},
            },
        )
        train = np.zeros((len(levels), 20))
        train[:, 4:] = np.array(levels)[:, None]
        np.savez(
            path / "probes.npz",
            train_force=train,
            val_force=train[:2],
            train_scalars=np.zeros((len(train), 22)),
            val_scalars=np.zeros((2, 22)),
        )
        return path

    program = tmp_path / "constant.py"
    program.write_text(
        "import numpy as np\n"
        "def fit(train):\n"
        "    global level\n"
        "    level = float(np.mean([s['data_out'] for s in train]))\n"
        "    return {'level': level}\n"
        "def rollout(data, scalars, dt, n_steps):\n"
        "    return np.full((n_steps, 1), level)\n"
    )
    raw = tmp_path / "raw"
    raw.mkdir()
    first = experiments.select(engine, snapshot("a", [1, 1]), raw, program, "constant load")
    assert first["winner"]["note"] == "constant load"
    program.write_text("# The editable file can change independently of the archived winner.")
    second = snapshot("b", [1, 1, 0.4])
    updated = experiments.select(engine, second, raw)
    assert updated["changed"] == ["2"]
    assert updated["incoming"]["mae_n"] == pytest.approx(0.6)
    assert updated["incoming"]["program"] == first["winner"]["program"]
    assert updated["results"][1]["mae_n"] == pytest.approx(0.2)
    assert experiments.select(engine, second, raw) == updated
