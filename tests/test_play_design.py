"""Synthetic geometry and split checks for the offline Jenga push study."""

import json
import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("pyarrow")
from dual_flexiv_control.real2sim import play_design as play
from dual_flexiv_control.real2sim import play_spacing

CONFIG = {"block_size": [.15, .05, .03], "block_mass_kg": .12, "finger_size": [.009, .0145, .035]}
CHOICE = {"layers": 7, "layer": 4, "slot": 1, "travel_m": .028}


def test_closed_finger_profile_uses_mean_speed_and_withdraws():
    start = np.array([-.083, .05, .105])
    path = play.stroke(start, -.047)
    np.testing.assert_allclose(path[[0, -1]], np.tile(start, (2, 1)))
    np.testing.assert_allclose(path[:, 1:], np.tile(start[1:], (len(path), 1)))
    assert path[:, 0].max() == pytest.approx(-.047)
    assert np.argmax(path[:, 0]) / 100 == pytest.approx(.036 / .006, abs=.011)


def test_neighbor_motion_excludes_target_and_includes_transient_shift():
    poses = np.zeros((3, 21, 7))
    poses[:, :, 3] = 1.0
    poses[:, [8, 14], 0] = .05  # exterior faces in layers 3 and 5
    poses[1:, 11, 0] = .028
    poses[1, -1, 1] = .004
    metrics = play._metrics(poses, 4, 1, CONFIG["block_size"])
    assert metrics["in_band"] and metrics["out_mm"] == pytest.approx(28)
    assert metrics["neighbor_mm"] == metrics["top_mm"] == 4
    assert metrics["settled_neighbor_mm"] == 0
    assert not metrics["passed"]


def test_assess_steps_real_tower_with_slot_friction(tmp_path):
    manifest = {"config": CONFIG, "model": {"friction": .102, "by_slot": {"3:1": .036}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    result = play.assess(tmp_path, **CHOICE)
    assert result["fitted_slot"] and result["friction"] == .036
    assert result["passed"] and 25 <= result["out_mm"] <= 30
    assert 0 < result["neighbor_mm"] < 2
    assert result["before_out_mm"] == pytest.approx(0, abs=.2)
    assert not any(d["layer"] >= d["layers"] or d["layer"] < 4 for d in play._grid())
    with pytest.raises(ValueError):
        play.assess(tmp_path, 6, 6, 1, .028)


def test_wider_pitch_accounts_for_surface_shift_independently_from_axial_displacement():
    model = {"friction": .102, "by_slot": {"3:1": .036}}
    result = play_spacing._run((CONFIG, model, CHOICE, [0, 0, 0], 1.0))
    assert result["starting_surface_mm"] == pytest.approx(77., abs=.1)
    assert result["axial_displacement_mm"] == pytest.approx(28., abs=.1)
    assert 25 < result["out_mm"] < 26.2


def test_context_ends_before_first_visit_without_future_tip_or_outcome(tmp_path):
    info = {"name": "probe", "layers": 7}
    events = [{"probe": "probe", "layer": 4, "slot": 1, "frame": frame}
              for frame in (106, 103)]
    tip = np.array([[-.10, .05, .105], [-.084, .05, .105], [-.082, .05, .105],
                    [-.075, .05, .105], [-.084, .05, .105], [-.075, .05, .105]])
    np.savez(tmp_path / "probe.npz", tip=tip, times=np.arange(len(tip)) / 15,
             frame=100, poker="left")
    prefix, error = play._prefix(tmp_path, info, events, CHOICE, CONFIG)
    assert error is None
    np.testing.assert_array_equal(prefix["tip"], tip[:2])
    assert play._prefix(tmp_path, info, [], CHOICE, CONFIG)[0] is None


def test_held_out_evaluation_requires_matching_selection(tmp_path, monkeypatch):
    snapshot, out = tmp_path / "snapshot", tmp_path / "experiment"
    snapshot.mkdir()
    manifest = {"config": CONFIG, "model": {"friction": .1, "by_slot": {}}}
    (snapshot / "tower_7.xml").write_text(play.scene.build_xml(CONFIG, 7, .1))
    (snapshot / "manifest.json").write_text(json.dumps(manifest))
    calls = []

    def evaluate(snapshot, manifest, split, choice, pool):
        calls.append(split)
        return {"passes": 0, "n": 0}

    monkeypatch.setattr(play, "_evaluate", evaluate)
    monkeypatch.setattr(play, "_screen", lambda *args: {"ranking": [CHOICE]})
    argv = ["--snapshot", str(snapshot), "--output", str(out)]
    play.main(["select", *argv])
    assert calls == ["train", "val"]
    assert not (out / "test.json").exists()
    (snapshot / "manifest.json").write_text(json.dumps({**manifest, "changed": True}))
    with pytest.raises(SystemExit):
        play.main(["test", *argv])
    assert calls == ["train", "val"]
    (snapshot / "manifest.json").write_text(json.dumps(manifest))
    play.main(["test", *argv])
    assert calls == ["train", "val", "test"]
    assert json.loads((out / "test.json").read_text())["choice"] == CHOICE
