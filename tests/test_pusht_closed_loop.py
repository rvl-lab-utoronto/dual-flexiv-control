"""Exercise closed-loop policies and the independent Jeju score without GPU weights."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
cv2 = pytest.importorskip("cv2")

from dual_flexiv_control.real2sim.pusht import geometry, identify, policy
from dual_flexiv_control.real2sim.pusht.closed_loop import camera, controller, data

BASE = Path(__file__).parents[1]
runner = runpy.run_path(str(BASE / "scripts/eval_pusht_closed_loop.py"))
scores = runpy.run_path(str(BASE / "scripts/score_pusht_closed_loop.py"))


def trial_data():
    case = {
        "id": "policy/ep0000.npz",
        "at": "2026-11-22",
        "position": 3,
        "condition": "default",
        "source": "static",
        "goal": [0.48, 0.0, 0.0],
        "initial": [0.39, -0.14, 0.3],
        "q0": controller.HOME.tolist(),
        "budget": 35,
        "success": False,
    }
    m = {
        "config": {
            "fps": 15,
            "calibration": {"tool_extension_m": 0.25},
            "rig_starts": ["2026"],
        },
        "model": {
            "parameters": identify.NOMINAL,
            "servo": np.full((7, identify.TAPS), -0.07),
            "registration": {
                "2026_static": {"correction": [0.01, 0.01, -0.02, 0.005, 0]}
            },
        },
        "scoring": {
            "rules": {"calibrated": {"iou_threshold": 0.59, "min_eef_y_m": 0.17}}
        },
    }
    return m, case


@pytest.mark.parametrize("posture", [True, False])
def test_projection_and_fk(posture):
    raw = controller.HOME + np.linspace(-0.02, 0.02, 7)
    p, r, j = controller.forward(raw)
    expected = geometry.forward(raw[None], 0.25)[0]
    np.testing.assert_allclose(p + 0.2504 * r[:, 2], expected, atol=1e-9)
    for i, delta in enumerate(np.eye(7) * 1e-6):
        np.testing.assert_allclose(
            (controller.forward(raw + delta)[0] - p) * 1e6, j[:3, i], atol=1e-6
        )
    target, ok = controller.project(raw, posture)
    assert ok
    new_p, new_r, _ = controller.forward(target)
    pivot = 0.235 if posture else 0.0
    np.testing.assert_allclose(
        new_p[:2] + pivot * new_r[:2, 2], p[:2] + pivot * r[:2, 2], atol=1.1e-6
    )
    np.testing.assert_allclose(new_r, controller.LOCK, atol=1.1e-6)
    assert new_p[2] == pytest.approx(0.265, abs=1.1e-6)


@pytest.mark.parametrize(
    ("date", "stride", "handover"), [("2026-11-13", 11, 4), ("2026-11-28", 12, 3)]
)
def test_commanded_anchor_and_tail(date, stride, handover):
    m, e = trial_data()
    e["at"] = date
    t = runner["Trial"](m, e, 42, None)
    ref = policy.Environment(m, e, mode="qpos")
    rng = np.random.default_rng(3)
    old = None
    for _ in range(2):
        vel = rng.normal(0, 0.03, (16, 8))
        targets = controller.integrate(ref.history[-1], vel, t.posture)
        chosen = targets[:stride].copy()
        if old is not None:
            chosen[:handover] = old[stride : stride + handover]
        old = targets
        for x in chosen:
            ref.step(x)
        t.advance(vel * 2, vel)
        np.testing.assert_allclose(t.previous, vel[stride:] * 2)
        np.testing.assert_allclose(t.q[-1], ref.q)
        np.testing.assert_allclose(t.tip[-1], ref.tip)
        assert t.eef[-1] == pytest.approx(ref.eef_y_m())
        np.testing.assert_allclose(t.pose[-1], ref.pose)
    assert t.env.frame == 2 * stride


def test_human_label_duration_and_gripper_do_not_drive_trial(tmp_path):
    m, e = trial_data()
    a, b = (
        runner["Trial"](m, dict(e, success=label, steps=steps), 9, None)
        for label, steps in [(False, 4), (True, 2)]
    )
    for i, t in enumerate([a, b]):
        v = np.zeros((16, 8))
        v[:, 7] = i
        while not t.done:
            t.advance(v, v)
    np.testing.assert_allclose(a.q, b.q)
    assert len(a.q) == 36
    a.save(tmp_path / e["id"])
    rule = a.rule
    row = scores["read_trial"](tmp_path, e, rule, None)
    assert row["executed"] == 35 and not row["sim"]
    with pytest.raises(ValueError, match="mismatched trial"):
        scores["read_trial"](tmp_path, e, rule, 10)
    # A runner must never count an unfinished failure as a completed trial.
    a.pose.pop()
    a.q.pop()
    a.ious.pop()
    a.tip.pop()
    a.eef.pop()
    a.save(tmp_path / e["id"])
    with pytest.raises(ValueError, match="stopping time"):
        scores["read_trial"](tmp_path, e, rule, None)


def test_stop_at_reset_and_recompute(tmp_path):
    m, e = trial_data()
    e["initial"] = e["goal"]
    t = runner["Trial"](m, e, 0, None)
    assert t.done
    t.save(tmp_path / e["id"])
    row = scores["read_trial"](tmp_path, e, t.rule, None)
    assert row["first_success_frame"] == 0 and row["sim"] and not row["human"]


def test_camera_motion_and_view_routing(tmp_path):
    assert camera.view("easy", "aug_left") == "easy_aug_left"
    assert camera.view("easy", "aug_right") == "easy_aug_right"
    assert camera.view("nominal", "high_right") == "nominal"
    cv2.imwrite(str(tmp_path / "wrist.png"), np.zeros((252, 448, 3), np.uint8))
    pose = np.array([0.47, 0.085, 0.15])
    goal = np.array([0.48, 0.0, 0])
    tip = np.array([0.48, 0.0])
    for name in camera.TOP.keys() - {"wrist"}:
        np.savez(
            tmp_path / (name + ".npz"),
            rgb=np.full((1, 252, 448, 3), 129, np.uint8),
            goal=goal[None],
            xy=tip[None],
        )
        rig = camera.Cameras(tmp_path, name)
        imgs = rig.draw(pose, tip, goal)
        assert imgs.shape == (2, 126, 224, 3)
        assert imgs.dtype == np.uint8
        moved = rig.draw(pose + [0, 0.05, 0.4], tip, goal)
        assert all(np.any(x != y) for x, y in zip(imgs, moved, strict=True))
        assert np.any(imgs[1] != rig.draw(pose, tip + [-0.03, 0], goal)[1])
        np.testing.assert_array_equal(imgs, rig.draw(pose, tip, goal))


def test_condition_centering_exposes_confound():
    cells = []
    for k, cond in enumerate(["easy", "nominal"]):
        for i in range(3):
            cells.append(
                {
                    "dataset": str(i),
                    "policy": str(i),
                    "n": 20,
                    "human_sr": 0.5 * k + 0.1 * i,
                    "sim_sr": 0.5 * k + 0.1 * (2 - i),
                    "condition": cond,
                    "split": "test",
                    "tp": 0,
                    "fp": 0,
                    "fn": 0,
                    "tn": 20,
                    "placed": 0,
                    "human_successes": 0,
                    "sim_successes": 0,
                }
            )
    summary, pooled = scores["summarize"](cells)
    assert summary["policy_condition"]["r"] > 0.7
    assert summary["condition_centered_r"] == pytest.approx(-1.0)
    assert len(pooled) == 3 and summary["pooled_policies"]["r"] == pytest.approx(-1.0)
    assert summary["by_condition"]["hard"]["r"] is None
    assert scores["pearson"]([1, 2], [3, 3]) is None
    assert scores["pearson"]([1], [2]) is None


def test_group_join_uses_configured_timeout_and_preserves_conditions(tmp_path):
    d = tmp_path / "test_policy"
    (d / "meta").mkdir(parents=True)
    records = {}
    m = {"episodes": []}
    for i in range(20):
        records[str(i)] = {
            "policy": {
                "server": {
                    "prediction_horizon": 16,
                    "checkpoint": "missing/abc",
                    "output_space": "qvel",
                    "inference_mode": "rtc_guided",
                },
                "camera_slots": {
                    "static": "cam/high_right/color",
                    "left": "cam/wrist/color",
                },
                "rtc_qvel_anchor": "commanded",
                "action_frequency_hz": 15,
            },
            "task": {"instruction": "Push the T"},
            "rollout": {"target_timesteps": 1500 + i, "conditions": []},
        }
        m["episodes"].append(
            {
                "id": f"test_policy/ep{i:04d}.npz",
                "condition": "default",
                "position": i,
                "steps": 10,
            }
        )
    (d / "meta/dfc.json").write_text(json.dumps({"episodes": records}))
    g = data.groups(m, tmp_path)["test_policy", "nominal"]
    assert [c["budget"] for c in g["cases"]] == list(range(1500, 1520))
    assert g["settings"]["camera"] == "high_right"
    m["episodes"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        data.groups(m, tmp_path)


def test_condition_reference_moves_elbow_without_moving_tool():
    m, e = trial_data()
    alternate = np.array(
        [
            0.2168085861,
            -0.0925508936,
            0.3328538598,
            -2.3411528645,
            0.0771599489,
            2.2716745672,
            1.2694331474,
        ]
    )
    hard = runner["Trial"](
        m,
        dict(e, condition="hard", home=alternate.tolist(), q0=alternate.tolist()),
        42,
        None,
    )
    normal = runner["Trial"](m, dict(e, q0=alternate.tolist()), 42, None)
    for t in (hard, normal):
        t.advance(np.zeros((16, 8)), np.zeros((16, 8)))
    assert np.linalg.norm(hard.q[-1] - normal.q[-1]) > 0.05
    # The configured home is 3.34 mm above the locked plane. Compare to
    # the projected reference after the servo settles.
    projected, ok = controller.project(alternate, True, alternate)
    assert ok and np.linalg.norm(hard.q[-1] - projected) < 1e-3
    np.testing.assert_allclose(hard.tip[-1], normal.tip[-1], atol=1e-4)


def test_recomputed_simultaneous_success_must_match_saved_evidence(tmp_path):
    m, e = trial_data()
    e["initial"] = e["goal"]
    t = runner["Trial"](m, e, 0, None)
    t.eef[0] = 0.0
    t.save(tmp_path / e["id"])
    with pytest.raises(ValueError, match="invalid evidence"):
        scores["read_trial"](tmp_path, e, t.rule, None)


def test_rendered_wrist_has_four_luminance_levels():
    tex = camera.wrist_texture("easy_aug_right")
    # Four consecutive intersections, well away from the goal and marker.
    swatch = tex[100:175, 100:175]
    assert len(np.unique(swatch.reshape(-1, 3), axis=0)) == 4
    np.testing.assert_array_equal(swatch, tex[175:250, 100:175])


@pytest.mark.parametrize("wrist", ["raw", "color", "motion"])
def test_batch_runner_reacts_to_feedback(tmp_path, wrist):
    from types import SimpleNamespace

    m, e = trial_data()
    cv2.imwrite(str(tmp_path / "wrist.png"), np.zeros((252, 448, 3), np.uint8))
    np.savez(
        tmp_path / "nominal.npz",
        rgb=np.full((1, 252, 448, 3), 118, np.uint8),
        goal=[e["goal"]],
        xy=[[0.52, 0.30]],
    )
    observations = []

    class Fake:
        def load(self, server, prompt):
            assert server == {"checkpoint": "unit-test"} and prompt == "Push"

        def predict(self, images, states, previous, noise):
            assert np.shape(images) == (1, 2, 126, 224, 3)
            assert states.shape == (1, 8)
            assert noise.shape == (1, 16, 32)
            if observations:
                assert previous.shape == (1, 4, 8)
            else:
                assert previous is None
            observations.append((images[0], states.copy()))
            actions = np.zeros((1, 16, 8))
            actions[:, :, 0] = -0.25 * states[0, 0]
            return actions, actions

    group = {
        "settings": {
            "checkpoint": "unit-test",
            "prompt": "Push",
            "camera": "high_right",
        },
        "cases": [e],
        "server": {"checkpoint": "unit-test"},
    }

    class CameraAdapter:
        def apply_rgb(self, images, velocity):
            assert images.shape == (1, 126, 224, 3)
            if wrist == "motion":
                assert velocity.shape == (1, 4)
                if not observations:
                    np.testing.assert_array_equal(velocity, 0)
            else:
                assert velocity is None
            return 255 - images

    args = SimpleNamespace(
        positions=1,
        limit=None,
        seed=88,
        wrist=wrist,
        adapter=None if wrist == "raw" else CameraAdapter(),
    )
    runner["run_group"](
        args, m, ("policy", "nominal"), group, Fake(), tmp_path, tmp_path
    )
    assert len(observations) == 3
    assert not np.array_equal(observations[0][0][1], observations[2][0][1])
    assert not np.array_equal(observations[0][1], observations[2][1])
    assert (tmp_path / e["id"]).exists()


def test_reset_sensitivity_keeps_denominator():
    rows = [
        {"initial_source": source, "sim": hit, "human": True}
        for source in ("image_template", "camera", "training_position")
        for hit in (False, True)
    ]
    bounds = scores["reset_sensitivity"](rows)
    assert bounds["training_position_n"] == 2
    assert bounds["sim_sr_min"] == pytest.approx(2 / 6)
    assert bounds["sim_sr_max"] == pytest.approx(4 / 6)


def test_trace_diagnostics_distinguish_placement_and_failed_return():
    phase = scores["phase"]
    rule = trial_data()[0]["scoring"]["rules"]["calibrated"]
    assert phase([0.3, np.nan], [0.18, 0.18], rule) == "no_observed_placement"
    assert phase([0.3, 0.74], [0.18, 0.1], rule) == "no_return_after_placement"
    assert phase([0.7, 0.5], [0.1, 0.2], rule) == "return_without_observed_alignment"
    assert phase([0.7, 0.7, 0.1], [0.1, 0.18, 0.2], rule) == "simultaneous_hit"


def test_wrist_motion_uses_only_recent_measured_joints():
    q = controller.HOME + np.arange(5)[:, None] * np.arange(7)[None, :] * 0.001
    v = controller.wrist_motion(q, np.arange(5))
    np.testing.assert_array_equal(v[0], 0)
    np.testing.assert_array_equal(v[1:, 2:], v[:-1, :2])
    for i in range(5):
        last = q[max(0, i - 2) : i + 1]
        np.testing.assert_allclose(
            controller.wrist_motion(last, [len(last) - 1])[0], v[i]
        )


def test_sim_rank_gaps_and_ties():
    metric = scores["mmrv"]
    assert metric([0.8], [0.9]) is None
    assert metric([0.1, 0.5], [0.5, 0.8]) == 0
    assert metric([0.1, 0.5], [0.8, 0.5]) == pytest.approx(0.4)
    # The strict comparison in SIMPLER's Eq. 1 penalizes one direction of a tie.
    assert metric([0.1, 0.5], [0.8, 0.8]) == pytest.approx(0.2)
    assert metric([0.1, 0.1], [0.5, 0.8]) == 0
    assert metric([0.0, 0.2, 0.6], [0.9, 0.8, 0.7]) == pytest.approx(1.6 / 3)


def test_no_validation_episode_in_wrist_calibration(tmp_path):
    calibration = runpy.run_path(str(BASE / "scripts/fit_pusht_wrist.py"))
    pairs = tmp_path / "wrist" / "pairs"
    pairs.mkdir(parents=True)
    plan = {
        "test": {
            "cases": [{"id": "a", "split": "train"}, {"id": "b", "split": "val"}],
            "settings": {"checkpoint": "x"},
        }
    }
    np.savez(pairs / "one.npz", episode="a", checkpoint="x", check=True)
    assert not list(calibration["recordings"](tmp_path, plan, False))
    np.savez(pairs / "two.npz", episode="b", checkpoint="x", check=False)
    with pytest.raises(ValueError, match="unexpected calibration input"):
        list(calibration["recordings"](tmp_path, plan, False))


def test_tracking_nominal_wrist_preserves_calibrated_planes():
    q, ok = controller.project(controller.HOME)
    assert ok
    ref = camera.planes("wrist")
    for expected, actual in zip(ref, camera.wrist_planes(ref, q), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=0.001)
    assert not np.allclose(camera.wrist_planes(ref, q + 0.01)[1], ref[1])


def test_wrist_exposure_precedes_observation_by_one_tick(tmp_path, monkeypatch):
    from types import SimpleNamespace

    m, e = trial_data()
    observations = []

    class Rig:
        def __init__(self, *a):
            pass

        def draw(self, pose, tip, goal, *, wrist_state):
            observations.append((pose, tip, wrist_state))
            return np.zeros((2, 126, 224, 3), np.uint8)

    class Net:
        def load(self, *args):
            pass

        def predict(self, images, states, previous, noise):
            actions = np.full((1, 16, 8), 0.05)
            return actions, actions

    run = runner["run_group"]
    monkeypatch.setitem(run.__globals__, "Cameras", Rig)
    args = SimpleNamespace(positions=1, limit=None, seed=42, track_wrist=True)
    group = {
        "server": {},
        "settings": {"prompt": "push", "camera": "high_right"},
        "cases": [e],
    }
    run(args, m, ("policy", "nominal"), group, Net(), None, tmp_path)
    with np.load(tmp_path / e["id"]) as z:
        for j, (pose, tip, (past, t, q)) in enumerate(observations):
            k = 12 * j
            np.testing.assert_allclose(pose, z["pose"][k])
            np.testing.assert_allclose(tip, z["tip"][k])
            np.testing.assert_allclose(q, z["q"][max(0, k - 1)])
            np.testing.assert_allclose(past, z["pose"][max(0, k - 1)])
            np.testing.assert_allclose(t, z["tip"][max(0, k - 1)])


def test_matched_start_resampling_handles_constant_rates():
    rows = [
        {
            "dataset": str(j),
            "condition": c,
            "human": i < j,
            "sim": i < j and c == "nominal",
            "position": i,
        }
        for i in range(20)
        for j in (0, 10, 20)
        for c in ("nominal", "easy")
    ]
    report = scores["position_sensitivity"](rows, 100)
    assert report["by_condition"]["nominal"]["p025_p975"] == pytest.approx([1, 1])
    assert report["by_condition"]["easy"] == {"defined": 0, "p025_p975": None}
    with pytest.raises(ValueError, match="complete"):
        scores["position_sensitivity"](rows[:-1], 10)


def test_placement_diagnostic_keeps_human_success_separate():
    cells = [
        {
            "dataset": str(i),
            "condition": "easy",
            "n": 20,
            "placed": 10 * i,
            "sim_sr": 0.0,
            "human_sr": 0.5,
        }
        for i in (0, 1)
    ]
    trials = [
        {
            "dataset": str(i),
            "condition": "easy",
            "camera_phase": "no_return_after_placement"
            if i and j < 10
            else "no_observed_placement",
        }
        for i in (0, 1)
        for j in range(20)
    ]
    diagnostic = scores["placement_diagnostic"](cells, trials)
    assert diagnostic["condition_centered_r"] == pytest.approx(1)
    assert cells[1]["camera_placement_rate"] == cells[1]["sim_placement_rate"] == 0.5
    assert cells[1]["sim_sr"] == 0 and cells[0]["human_sr"] == 0.5
