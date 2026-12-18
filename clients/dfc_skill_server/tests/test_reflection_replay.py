"""Synthetic archived launch. No Docker, service, camera or policy execution."""

import hashlib
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from dfc_skill_server import reflection_replay as replay


@pytest.fixture
def trial(tmp_path, monkeypatch):
    runtime, repo, root = tmp_path / "runtime", tmp_path / "repo", tmp_path / "dataset"
    launch, commit = "a" * 32, "b" * 40
    source = b"raise AssertionError('never load this on the host')"
    folder = runtime / "skill_runs" / launch
    folder.mkdir(parents=True)
    (folder / "transfer-r4.source.py").write_bytes(source)
    profile = {"task": "blocks", "sides": ["right"], "cameras": ["static/left"]}
    scope = {"rig": "bimanual", "profile": "reset", **profile}
    monkeypatch.setattr(replay.library, "repo_root", lambda path: repo)
    monkeypatch.setattr(replay.library, "profiles_at", Mock(return_value={"reset": profile}))
    monkeypatch.setattr(replay.library, "files_at", Mock(return_value={"skills/helper.py": source.decode()}))
    monkeypatch.setattr(replay, "_default_calibration_file", lambda *args: None)
    identity = {"launch_id": launch, "profile": "reset", "commit": commit,
                "parameters_sha256": hashlib.sha256(b"{}").hexdigest(),
                "library_sha": hashlib.sha256(b"helper.py\0" + source + b"\0").hexdigest()[:12]}
    report = {**identity, "agent_image": "sha256:" + "c" * 64, "task": "blocks", "memory_scope": scope,
              "home": {"right": [0., 0.]}, "q_before": {"right": [1., 2.]},
              "attempts": [{"source_file": "transfer-r4.source.py", "started_ns": 1_000_000_000,
                            "program_sha256": hashlib.sha256(source).hexdigest()}],
              "decisions": [{"status": "accepted", "context": {"attempt": 0, "target": {
                  "q": {"right": [2., 3.]}, "gripper": {"right": .5}, "gripper_force": None}}}],
              "rollout": {"skills": ["built_in", "transfer"]}, "designs": {"transfer": {}}}
    server = {"skill": identity, "stream": {"lookahead": {"period_ms": 20}}}
    meta = root / "meta"
    meta.mkdir(parents=True)
    (meta / "dfc.json").write_text(json.dumps({"episodes": {"3": {"policy": {"server": server}}}}))
    (meta / "info.json").write_text(json.dumps({"features": {
        "observation.state": {"names": ["left.q.0", "right.q.1", "right.q.0"]}}}))
    frame = {"frame_index": 10, "viz.tick_timestamp_ns": 990_000_000, "observation.state": [1., 4., 3.],
             "viz.right.gripper": [.03, 4., 0.]}
    streams = SimpleNamespace(root=root, index=3, launch=launch, fps=20., sample_at=Mock(return_value=frame),
                              rgb=Mock(return_value=np.full((2, 3, 3), 42, dtype=np.uint8)))
    return runtime, repo, report, streams


def test_trial_uses_verified_sources_and_distinguishes_measured_state_from_handoff(trial):
    _, repo, report, streams = trial
    inputs, image, reserved = replay.frozen_trial(*trial, 1)
    replay.library.files_at.assert_called_once_with(repo, report["commit"])
    replay.library.profiles_at.assert_called_once_with(repo, report["commit"])
    assert inputs["program.py"] == inputs["skills/helper.py"]
    assert reserved == {"built_in"} and image == report["agent_image"]
    job = json.loads(inputs["check.json"])
    assert job["rate_hz"] == 50 and job["sides"] == ["right"]
    assert job["seed"] == report["decisions"][0]["context"]["target"]
    assert job["actions"] == ["right.q_d.0", "right.q_d.1", "right.gripper"]
    assert streams.sample_at.call_args.args[0] == 1_000_000_000
    streams.rgb.assert_called_once_with("observation.images.static_left", 10)
    with np.load(io.BytesIO(inputs["observation.npz"]), allow_pickle=False) as obs:
        assert obs["observation.state"].tolist() == [3., 4.]
        assert obs["observation.gripper.right"] == .03
        assert "observation.gripper_force.right" not in obs
        assert np.array_equal(obs["observation.images.static_left"], streams.rgb.return_value)


def test_replay_restores_depth_and_camera_sensor_clock(trial):
    from dfc_skill_server.frozen_sensors import load_sensors
    from dfc_skill_server.sim_sensors import SimSensors

    _, _, report, streams = trial
    profile = replay.library.profiles_at.return_value["reset"]
    profile["cameras"] = ["static/left", "static/depth", "wrist_right/depth"]
    report["memory_scope"]["cameras"] = sorted(profile["cameras"])
    streams.catalog = Mock(return_value={"depth_mm": {"cam/static/depth": [2, 3], "cam/wrist_right/depth": [2, 3]}})
    mm = np.array([[0, 500, 65535], [1, 200, 1234]], np.uint16)
    streams.depth_mm = Mock(return_value=(mm, 950_000_000))
    inputs, _, _ = replay.frozen_trial(*trial, 1)
    assert streams.depth_mm.call_count == 2
    streams.depth_mm.assert_called_with("cam/wrist_right/depth", 10, tick=990_000_000)
    with np.load(io.BytesIO(inputs["observation.npz"]), allow_pickle=False) as obs:
        streams = SimSensors(100, load_sensors(obs)).streams
        for name in ("cam/static/depth", "cam/wrist_right/depth"):
            image = streams.image(name)
            assert image.dtype == np.float32
            assert np.isnan(image[0, 0]) and image[1, 2] == pytest.approx(1.234)
            assert streams.latest(name).age_s() == pytest.approx(.05)
        assert streams.image("cam/static/left").shape == (2, 3, 3)
        assert obs["stream_age_s.wrist_depth"] == pytest.approx(.05)
        np.testing.assert_equal(obs["stream.wrist_right_depth"], obs["stream.wrist_depth"])
        assert "scene.t_ns" not in obs  # No matched RGB capture timestamp.


def test_legacy_attempt_clock_uses_only_recorded_anchors(trial):
    _, _, report, streams = trial
    report.update(started=1000., decisions=[], attempts=[{"skill": "built_in", "started": 1000.5}])
    meta = streams.root / "meta/dfc.json"
    data = json.loads(meta.read_text())
    data["episodes"]["3"]["control"] = {"arms": {"right": {"applied": {"timestamp_ns": 500_000_000, "ts": 1000.}}}}
    meta.write_text(json.dumps(data))
    folder = streams.root / "full_rate_proprio/episode_000003"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"episode_start_monotonic_ns": 500_000_000}))
    inputs, _, _ = replay.frozen_trial(*trial, 1)
    assert "program.py" not in inputs and streams.sample_at.call_args.args[0] == 1_000_000_000
    assert json.loads(inputs["check.json"])["seed"]["q"] == report["q_before"]
    report["started"] = 100.
    with pytest.raises(ValueError, match="clock alignment"):
        replay.frozen_trial(*trial, 1)


@pytest.mark.parametrize("fault", ["launch", "image", "episode", "source", "path", "commit", "parameters",
                                    "library", "scope", "future", "stale", "empty"])
def test_no_trial_on_mismatched_or_missing_artifacts(trial, fault, monkeypatch):
    _, _, report, streams = trial
    row = report["attempts"][0]
    if fault == "launch":
        streams.launch = "f" * 32
    elif fault == "image":
        report["agent_image"] = "mutable:latest"
    elif fault == "episode":
        report["profile"] = "different"
    elif fault == "source":
        row["program_sha256"] = "0" * 64
    elif fault == "path":
        row["source_file"] = "../transfer-r4.source.py"
    elif fault == "commit":
        report["commit"] = "HEAD"
    elif fault == "parameters":
        monkeypatch.setattr(replay, "load_parameters", lambda *args: ({"changed": True}, None))
    elif fault == "library":
        replay.library.files_at.return_value = {}
    elif fault == "scope":
        report["memory_scope"]["sides"] = ["left"]
    elif fault == "future":
        streams.sample_at.return_value["viz.tick_timestamp_ns"] = row["started_ns"] + 1
    elif fault == "stale":
        streams.sample_at.return_value["viz.tick_timestamp_ns"] = 1
    else:
        report["attempts"] = []
    with pytest.raises(ValueError):
        replay.frozen_trial(*trial, 1)
    streams.rgb.assert_not_called()
