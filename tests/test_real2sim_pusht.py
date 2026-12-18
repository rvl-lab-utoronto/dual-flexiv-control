"""Hardware-free checks for the Jeju export, contact, and policy interfaces."""

import io
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("mujoco")
pytest.importorskip("cv2")

from dual_flexiv_control.real2sim.pusht import (
    benchmark,
    dataset,
    geometry,
    identify,
    physics,
    policy,
    render,
    success,
    vision,
)


def test_jeju_index_preserves_conditions_and_groups(tmp_path):
    group = "pusht_test"
    path = tmp_path / "ex" / group
    path.mkdir(parents=True)
    (path / "ep0001.npz").touch()
    record = {
        "ep": 1,
        "cond": ["novel_view", "relighting"],
        "pos": 11,
        "metric_success": False,
        "ann_success": None,
        "steps": 5,
        "at": "2026-11-17T22:22",
    }
    sidecar = tmp_path / "jeju_outcomes.json"
    sidecar.write_text(json.dumps({group: {"eps": [record]}}))
    config = {"val": [], "test": [group]}
    ((_, e),) = dataset.index(tmp_path, config)
    assert e["condition"] == "novel_view+relighting" and e["position"] == 11
    assert not e["success"] and e["split"] == "test"
    with pytest.raises(ValueError, match="overlap"):
        list(dataset.index(tmp_path, dict(config, val=[group])))
    (path / "ep0002.npz").touch()
    with pytest.raises(ValueError, match="missing"):
        list(dataset.index(tmp_path, config))


def test_ingest_rejects_gaps_and_nonfinite():
    def data(index, cmd):
        file = io.BytesIO()
        np.savez(
            file,
            q=np.zeros((3, 7)),
            q_cmd=np.full((3, 14), cmd),
            eef=np.zeros((3, 7)),
            t=np.zeros((0, 2)),
            t_len=np.zeros(3, int),
            frame_index=index,
            first=[],
            src="live",
            n_missing=0,
        )
        return file.getvalue()

    assert dataset.load_export(data([0, 1, 2], 1))["q_cmd"].shape == (3, 7)
    with pytest.raises(ValueError, match="misaligned"):
        dataset.load_export(data([0, 2, 3], 1))
    with pytest.raises(ValueError, match="non-finite"):
        dataset.load_export(data([0, 1, 2], np.nan))


@pytest.mark.parametrize("angle", [-3.1, -1.4, 0, 0.3, 2.1])
def test_track_uses_only_shape(angle):
    x, y = np.mgrid[0:1280:6, 0:720:6].reshape(2, -1)
    plane = np.array([[0.001, 0, 0], [0, 0.001, -0.36], [0, 0, 1.0]])
    center = np.array([0.43, 0.08, angle])
    local = render.world([0, 0, -angle], np.c_[x * 0.001 - 0.43, y * 0.001 - 0.44])
    dx = local[:, 0] - geometry.BACK
    dy = abs(local[:, 1])
    region = (dx >= 0) & (((dx <= 0.05) & (dy <= 0.1)) | ((dx <= 0.20) & (dy <= 0.025)))
    pts = np.c_[x, y][region]
    track = vision.track(pts, np.array([len(pts), 0]), plane)
    assert track[0, 3] > 0.78 and track[1, 3] == 0
    assert physics.errors(track[0, :3], center)[2] < 0.005
    with pytest.raises(ValueError, match="lengths"):
        vision.track(pts, np.array([1]), plane)


def test_push_no_pull_torque_and_wrapping():
    params = [0.01, 0.2, 0.07, 0]
    initial = np.zeros(3)
    center = physics.rollout(initial, [[-0.15, 0], [-0.04, 0], [-0.1, 0]], params)
    np.testing.assert_allclose(center[-1], [-0.04 - geometry.BACK + 0.01, 0, 0], atol=0.001)
    np.testing.assert_array_equal(center[-1], center[1])
    offset = physics.rollout(initial, [[-0.15, 0.08], [-0.04, 0.08]], params)
    assert offset[-1, 2] < 0
    away = physics.rollout(initial, [[-0.15, 0.2], [0.18, 0.2]], params)
    assert not away.any()
    assert physics.errors(np.array([0, 0, 2 * np.pi - 0.01]), initial)[1] == pytest.approx(0.01)
    with pytest.raises(ValueError, match="finite"):
        physics.rollout(initial, [[np.nan, 1]], params)


def test_area_and_heading():
    p = np.array([0.5, 0, 0])
    assert render.coverage(p, p) == pytest.approx(1, abs=1e-5)
    assert render.coverage(p, p + [0.4, 0, 0]) == 0
    assert render.coverage(p, p + [0.05, 0, 0]) == pytest.approx(3 / 7, abs=1e-5)
    assert render.coverage(p, p + [0, 0, np.pi]) < 0.5
    assert abs(policy.median_pose([[0, 0, -3.13], [0, 0, 3.13]])[2]) == pytest.approx(np.pi)


def cases():
    base = {
        "id": "a/ep0000.npz",
        "position": 1,
        "source": "live",
        "at": "2026",
        "split": "test",
        "initial_source": "camera",
        "initial": [0.5, 0, 0],
        "goal": [0.5, 0, 0],
        "q0": [0.0] * 7,
        "conditions": [],
        "condition": "default",
        "colors": [[40, 40, 40], [210, 210, 210]],
        "success": None,
    }
    config = {
        "fps": 15,
        "rig_starts": ["2026"],
        "calibration": {"tool_extension_m": 0.25},
        "coverage_threshold": 0.9,
    }
    model = {
        "parameters": identify.NOMINAL,
        "registration": {"2026_live": {"correction": [0] * 5}},
        "servo": np.full((7, identify.TAPS), -0.01),
    }
    return {
        "model": model,
        "config": config,
        "revision": "abc",
        "scoring": {"rules": {"calibrated": {"iou_threshold": 0.45, "min_eef_y_m": 0.1}}},
        "camera": {"pixel_to_xy": [[0.001, 0, 0], [0, 0.001, -0.36], [0, 0, 1]]},
        "episodes": [
            base,
            dict(base, id="b/ep0001.npz", split="train"),
            dict(base, id="b/ep0002.npz", split="train", condition="hard", conditions=["hard"]),
        ],
    }


def test_closed_loop_reset_isolation_and_paired_rgb():
    m = cases()
    firsts = []

    def factory():
        def act(obs):
            assert "pose" not in obs and "goal" not in obs
            assert "success" not in obs and "condition" not in obs
            if obs["frame"] == 0:
                firsts.append((obs["tip"].copy(), obs["rgb"]))
                obs["tip"][:] = 0
                return [0.15, 0]
            np.testing.assert_allclose(obs["tip"], firsts[-1][0] + [0.01, 0])
            return None

        return act

    report = policy.evaluate(m, factory, positions=[1], rgb=True, variants=["default", "hard"])
    assert report["overall"]["trials"] == 2 and report["overall"]["hardware_labels"] == 0
    np.testing.assert_array_equal(firsts[0][0], firsts[1][0])
    assert not np.array_equal(firsts[0][1], firsts[1][1])
    with pytest.raises(ValueError, match="no matching"):
        policy.evaluate(m, factory, conditions=["hard"])


def test_joint_modes_match_causal_batch():
    m = cases()
    qpos = policy.Environment(m, m["episodes"][0], "qpos")
    qvel = policy.Environment(m, m["episodes"][0], "qvel")
    commands = np.arange(31)[:, None] * np.ones((1, 7)) * 0.001
    for target in commands[1:]:
        qpos.step(target)
        qvel.step(np.full(7, 0.015))
    np.testing.assert_allclose(qpos.q, identify.arm(m["model"]["servo"], commands)[-1])
    np.testing.assert_allclose(qpos.tip, qvel.tip)
    with pytest.raises(ValueError, match="invalid"):
        qpos.step([0, 0])


def test_training_and_selection_do_not_consume_test_targets(monkeypatch):
    m = cases()
    m["config"].update(horizon=3, stride=1)

    def only_train(root, entry):
        assert entry["split"] == "train"
        return {
            "pose": np.zeros((30, 3)),
            "confidence": np.ones(30),
            "tip": np.column_stack([np.linspace(-0.25, 0.12, 30), np.zeros(30)]),
        }

    monkeypatch.setattr(identify, "load", only_train)
    poses, tips, ends = identify.training_pairs(None, m, m["model"])
    assert len(tips) > 0 and len(poses) == len(ends)
    assert tips.shape[1:] == (4, 2)
    assert benchmark.summarize([])["command"] is None


def test_success_fit_keeps_placement_and_left_return_separate():
    train = [(False, 0.40, 0.3), (False, 0.92, 0.05), (True, 0.625, 0.12), (True, 0.99, 0.23)]
    validation = [(False, 0.56, 0.15), (True, 0.80, 0.11)]
    result = success.select(train, validation, 0.90)
    rule = result["rules"]["calibrated"]
    assert rule == {"iou_threshold": 0.62, "min_eef_y_m": 0.12}
    assert result["metrics"]["train"]["calibrated"]["balanced_accuracy"] == 1
    # A close validation miss must not change the trained boundary.
    assert result["metrics"]["val"]["calibrated"]["fn"] == 1
    assert success.iou(0.5) == pytest.approx(1 / 3)
    assert success.passed(0.62, 0.12, rule)
    assert not success.passed(0.61, 0.3, rule)
    assert not success.passed(1, 0.119, rule)
    assert not success.passed(1, -0.3, rule)
    for missing in ([], [(True, 0.8, 0.23)]):
        with pytest.raises(ValueError, match="both success and failure"):
            success.select(missing, validation, 0.90)
        assert success.select(train, missing, 0.90)["rules"]["calibrated"] == rule
    with pytest.raises(ValueError, match="finite"):
        success.classification([(True, 0.6, np.nan)], rule)


def test_calibration_uses_only_labeled_train_val_frames(tmp_path):
    root = tmp_path / "observations"
    root.mkdir()
    goal = np.array([0.5, 0, 0])
    episodes = []
    for split in ("train", "val"):
        for label, dx, confidence in ((True, 0.02, 0.72), (False, 0.20, 1), (True, 0, 0.71)):
            file = f"{len(episodes)}.npz"
            np.savez(
                root / file,
                pose=[goal, goal + [dx, 0, 0]],
                confidence=[confidence, confidence],
                eef_y_m=[0, 0.24],
            )
            episodes.append({"split": split, "success": label, "goal": goal, "file": file})
    # Reading either of these would raise.
    episodes.extend([{"split": "test", "success": True}, {"split": "train", "success": None}])
    result = success.calibrate(
        tmp_path, {"config": {"coverage_threshold": 0.9}, "episodes": episodes}
    )
    assert result["rules"]["calibrated"]["min_eef_y_m"] == 0.24
    for s in ("train", "val"):
        assert result["metrics"][s]["calibrated"]["n"] == 2
        assert result["metrics"][s]["calibrated"]["balanced_accuracy"] == 1


def test_closed_loop_uses_both_thresholds_and_reports_passing_resets():
    m = cases()
    m["episodes"][0]["initial"] = [0.52, 0, 0]

    def stop():
        return lambda obs: None

    stopped = policy.evaluate(m, stop)
    assert stopped["overall"]["placement_rate"] == 1
    assert stopped["overall"]["success_rate"] == 0
    assert not stopped["trials"][0]["returned_left"]

    def go_left():
        return lambda obs: [0, 0.3] if obs["frame"] < 10 else None

    default = policy.evaluate(m, go_left)
    assert default["threshold_source"] == "calibrated" and default["overall"]["success_rate"] == 1
    assert default["trials"][0]["eef_y_m"] == pytest.approx(0.2)
    assert default["overall"]["success_rate_excluding_passing_resets"] == 1
    for kwargs in ({"threshold": 0.90}, {"iou_threshold": 0.90}, {"min_eef_y_m": 0.25}):
        override = policy.evaluate(m, go_left, **kwargs)
        assert override["threshold_source"] == "override"
        assert override["overall"]["success_rate"] == 0
        assert default["overall"]["coverage"] == override["overall"]["coverage"]
    passing = policy.evaluate(m, stop, min_eef_y_m=-0.01)
    assert passing["overall"]["passing_resets"] == 1
    assert passing["overall"]["success_rate_excluding_passing_resets"] is None


def test_eef_return_axis_undoes_camera_registration_and_tool_offset():
    m = cases()
    e = m["episodes"][0]
    e["q0"] = [0.1, 0.4, 0.1, -1.9, 0.3, 1.7, -0.2]
    correction = [0.04, -0.02, 0.07, -0.03, 0.5]
    m["model"]["registration"]["2026_live"]["correction"] = correction
    env = policy.Environment(m, e, "tip")
    y = geometry.forward(np.array([e["q0"]]), 0)[0, 1]
    assert env.eef_y_m() == pytest.approx(y)
    motion = np.array([0.01, 0.025])
    d = identify.transform(motion, correction) - identify.transform(np.zeros(2), correction)
    env.step(d / env.dt)
    assert env.eef_y_m() == pytest.approx(y + motion[1])
    for mode in ("qpos", "qvel"):
        env = policy.Environment(m, e, mode)
        env.step(np.ones(7) * 0.1)
        assert env.eef_y_m() == pytest.approx(geometry.forward(env.q[None], 0)[0, 1])


@pytest.fixture(scope="module")
def audit():
    return runpy.run_path(str(Path(__file__).parents[1] / "scripts/score_pusht_real2sim.py"))


def test_success_correlation_uses_group_means_and_handles_constants(audit):
    rows = [
        {
            "dataset": "a",
            "condition": "easy",
            "hardware": True,
            "predicted_eef_y_m": 0.2,
            "iou": 0.8,
        },
        {
            "dataset": "a",
            "condition": "easy",
            "hardware": False,
            "predicted_eef_y_m": 0.2,
            "iou": 0.1,
        },
        {
            "dataset": "a",
            "condition": "hard",
            "hardware": False,
            "predicted_eef_y_m": 0.2,
            "iou": 0.3,
        },
        {
            "dataset": "b",
            "condition": "easy",
            "hardware": True,
            "predicted_eef_y_m": 0.2,
            "iou": 0.7,
        },
        {
            "dataset": "b",
            "condition": "hard",
            "hardware": False,
            "predicted_eef_y_m": 0.2,
            "iou": 0.2,
        },
    ]
    for r in rows:
        r["_replay"] = ([r["iou"]], [r["predicted_eef_y_m"]])
    keys = ["dataset", "condition"]
    rule = {"iou_threshold": 0.62, "min_eef_y_m": 0.1}
    rates = audit["group_rates"](rows, keys, rule)
    assert rates["groups"] == 4 and rates["rates"]["a / easy"]["real_sr"] == 0.5
    assert rates["pearson"] == pytest.approx(1)
    assert rates["omit_one_pearson_range"] == pytest.approx([1, 1])
    assert audit["group_rates"](rows, keys, dict(rule, min_eef_y_m=0.3))["pearson"] is None
    assert audit["group_rates"]([], keys, rule)["spearman"] is None


def test_supplemental_detector_registration_and_frame_checks(audit, tmp_path):
    track = np.random.default_rng(9).normal(size=(100, 5))
    track[-1] = [0.4, 0.0, 3.1, 0.0001, 0.8]
    pose = track[:, :3].copy()
    pose[:, 0] += 0.02 * np.cos(track[:, 2])
    pose[:, 2] = (pose[:, 2] + 0.4 + np.pi) % (2 * np.pi) - np.pi
    pose[0, 2] += np.pi
    reg = audit["fit_transform"](track, pose)
    assert reg["inliers"] == 99
    entry = {"id": "example.npz", "frames": len(track)}
    np.savez(tmp_path / entry["id"], track=track)
    predicted = audit["detector_endpoint"](tmp_path, entry, reg)
    assert physics.errors(predicted, pose[-1])[2] < 1e-8
    with pytest.raises(ValueError, match="misaligned"):
        audit["read_track"](tmp_path, dict(entry, frames=101))
    track[-1, 3] = np.nan
    np.savez(tmp_path / entry["id"], track=track)
    assert audit["detector_endpoint"](tmp_path, entry, reg) is None


def test_replay_uses_predicted_return_even_when_measured_arm_passes(audit, tmp_path):
    m = cases()
    e = m["episodes"][0]
    e.update(file="trial.npz", success=True)
    folder = tmp_path / "replays" / "abc" / "test"
    folder.mkdir(parents=True)
    np.savez(
        folder / e["file"],
        pose=[e["initial"], e["goal"]],
        valid=[True, True],
        predicted_tip=[[0, 0], [0, 0]],
        eef_y_m=[0.31, 0.0],
        predicted_eef_y_m=[-0.15, -0.15],
    )
    rows = audit["collect"](tmp_path, m, "test", None, None)
    assert len(rows) == 1 and not rows[0]["calibrated_success"]
    result = audit["summarize"](rows, m["scoring"]["rules"]["calibrated"])
    assert result["camera"]["tp"] == 1 and result["replay"]["fn"] == 1


def test_complete_jeju_groups_use_scored_positions_and_completion_month():
    cohort = {"positions": 20, "completion_months": ["2026-11", "2026-12"]}
    labels = {}
    for group in ("complete", "repeat", "partial", "no_export", "extra", "october", "bad_date"):
        for i in range(20):
            labels[group, i] = {
                "cond": [],
                "pos": i,
                "metric_success": i % 2 == 0,
                "at": "2026-10-29" if group == "october" or i == 0 else "2026-11-02",
            }
    labels["repeat", 19]["pos"] = 1
    labels["bad_date", 19]["at"] = None
    labels["partial", 19]["metric_success"] = None
    labels["extra", 20] = dict(labels["extra", 0], at="2027-01-01")
    labels["complete", 20] = dict(labels["complete", 0], metric_success=None)
    labels["complete", 21] = dict(labels["complete", 1], cond=["easy"])
    local = set(labels) - {("no_export", 1), ("extra", 20)}
    assert dataset.complete_groups(labels, local, cohort) == {("complete", i) for i in range(20)}


def test_cross_validation_merges_empty_registration_periods(audit):
    config = {"rig_starts": ["2026-11-01", "2026-11-17", "2026-11-24", "2026-12-01"]}
    entries = [
        {"split": "test", "at": "2026-11-03"},
        {"split": "train", "at": "2026-11-19"},
        {"split": "test", "at": "2026-11-26"},
        {"split": "train", "at": "2026-12-02"},
    ]
    assert audit["training_periods"](entries, config) == ["2026-11-01", "2026-12-01"]


def test_any_frame_success_requires_same_time_and_persists():
    rule = {"iou_threshold": 0.59, "min_eef_y_m": 0.09}
    a = [0.85, 0.1, 0.61, 0.4, np.nan]
    y = [-0.1, 0.32, 0.12, 0.01, 0.3]
    assert not success.passed(a[:2], y[:2], rule)
    assert success.passed(a, y, rule)
    trace = success.evidence(a, y, rule)
    assert trace["first_success_frame"] == trace["best_frame"] == 2
    assert trace["passing_frames"] == 1 and trace["observed_return_frames"] == 2
    with pytest.raises(ValueError, match="matching frame"):
        success.passed(a, y[:-1], rule)
    negative = (False, [0.85, 0.1], [-0.1, 0.32])
    positive = (True, a[:4], y[:4])
    result = success.select([positive, negative], [], 0.9)
    assert result["rules"]["calibrated"] == {"iou_threshold": 0.61, "min_eef_y_m": 0.12}


def test_policy_success_survives_return_out_of_region():
    def factory():
        return lambda obs: [0, 0.3 if obs["frame"] < 10 else -0.3]

    (trial,) = policy.evaluate(cases(), factory, steps=20)["trials"]
    assert trial["success"] and trial["eef_y_m"] == pytest.approx(0)
    assert 0 < trial["first_success_frame"] < 10


def test_iou_near_coincident_edges():
    # An almost tangent bar and stem should have a very small intersection.
    pose = np.array([0.49767519, -0.01302607, -0.06026166])
    goal = np.array([0.49847493, -0.02075522, -0.02208708])
    assert render.coverage(pose, goal) == pytest.approx(0.9046, abs=0.001)


def test_hardware_missing_frames_do_not_create_hits():
    audit = runpy.run_path(str(Path(__file__).parents[1] / "scripts/score_pusht_hardware.py"))
    rule = {"iou_threshold": 0.59, "min_eef_y_m": 0.09}
    entry = dict(cases()["episodes"][0], goal_source="training_pooled", success=True)

    def trial(a, y):
        return audit["score_trial"](entry, np.array(a), np.array(y), rule)

    assert trial([0.9, np.nan], [0.0, 0.32])["automatic"] is None
    assert trial([0.9, 0.35], [0.0, 0.32])["automatic"] is False
    assert trial([0.9, np.nan], [0.1, 0.32])["automatic"] is True
    assert trial([np.nan, np.nan], [0, 0])["automatic"] is False


def test_goal_uses_red_marking_on_table_not_the_top_plane():
    import cv2

    from dual_flexiv_control.real2sim.pusht import target

    h = np.array([[0, -1100, 640], [-1100, 0, 950], [0, 0, 1.0]])
    pose = np.array([0.482, -0.025, 0.038])
    outline = np.rint(geometry.project(h, render.world(pose)) / 2).astype("i")
    views = []
    for i in range(5):
        im = np.full((360, 640, 3), 190, np.uint8)
        cv2.polylines(im, [outline], True, (30, 40, 230), 2)
        im[:, 250 + 22 * i : 275 + 22 * i] = [170, 180, 20]
        views.append(im)
    estimate, contrast = target.outline_pose(views, h)
    assert contrast > 0.05
    assert np.linalg.norm(estimate[:2] - pose[:2]) < 0.003
    assert abs(estimate[2] - pose[2]) < 0.025
    with pytest.raises(ValueError, match="reliable"):
        target.outline_pose([np.zeros_like(im)], h)


def test_tracker_rejects_colored_floor_and_keeps_the_t():
    import cv2

    from dual_flexiv_control.real2sim.pusht import camera

    im = np.full((140, 240, 3), 215, np.uint8)
    im[:20, 120:230] = [160, 160, 35]
    im[60:72, 90:140] = [160, 160, 35]
    im[70:110, 109:121] = [160, 160, 35]
    samples = camera.samples(im)
    assert len(samples) > 700
    assert samples[:, 1].min() > 360
    np.testing.assert_allclose(samples.mean(axis=0), [620, 469], atol=12)
    assert not len(
        camera.samples(cv2.cvtColor(np.full((140, 240), 215, np.uint8), cv2.COLOR_GRAY2BGR))
    )


def test_live_matching_rejects_stale_or_repeated_camera_frames():
    from dual_flexiv_control.real2sim.pusht import recordings

    ticks = np.arange(5) * 100_000_000
    exposures = np.array([0, 90, 90, 260, 420]) * 1_000_000
    indices = recordings.pair_frames(ticks, exposures, 10)
    np.testing.assert_array_equal(indices, [0, 1, -1, 3, 4])
    duplicate = recordings.pair_frames([0, 60_000_000], [40_000_000, 40_000_000], 10)
    np.testing.assert_array_equal(duplicate, [-1, 0])
    with pytest.raises(ValueError, match="timestamps"):
        recordings.pair_frames([3, 2], [2, 4], 10)
    sparse = np.ones((5, 4))
    video = np.full((5, 4), 0.85)
    video[3, 3] = 0
    combined, used = recordings.combine(sparse, video, indices)
    np.testing.assert_array_equal(used, [False, False, False, True, False])
    np.testing.assert_array_equal(combined[:, 3], [0.85, 0.85, 0, 1, 0.85])


def test_hardware_fold_excludes_every_condition_of_held_out_policy(tmp_path):
    audit = runpy.run_path(str(Path(__file__).parents[1] / "scripts/score_pusht_hardware.py"))
    root = tmp_path / "observations"
    root.mkdir()
    entries = []
    for policy_id in ("first", "second", "third"):
        for i, condition in enumerate(("default", "easy")):
            key = f"{policy_id}_{i}.npz"
            goal = [0.5, 0.0, 0.0]
            np.savez(
                root / key,
                pose=[goal, [0.25, 0, 0]],
                confidence=[1, 1],
                eef_y_m=[0.05 if i else 0.23, 0.32],
            )
            entries.append(
                {
                    "id": f"{policy_id}/ep{i:04d}.npz",
                    "position": i,
                    "at": "2026-11-15",
                    "file": key,
                    "goal": goal,
                    "goal_source": "reset_outline",
                    "condition": condition,
                    "success": not i,
                }
            )
    m = {"episodes": entries, "config": {"coverage_threshold": 0.9}}

    def predict():
        rows = audit["score_hardware"](tmp_path, m, tmp_path / "report")["any_frame"]
        return [
            (r["condition"], r["automatic"], r["iou_threshold"], r["min_eef_y_m"])
            for r in rows
            if r["dataset"] == "first"
        ]

    initial = predict()
    assert initial == [("nominal", True, 1, 0.23), ("easy", False, 1, 0.23)]
    for e in entries[:2]:
        e["success"] = not e["success"]
    assert predict() == initial
