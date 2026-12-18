"""Training-only RTC scheduling and next-observation servo fit."""

import runpy
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
fit = runpy.run_path(str(Path(__file__).parents[1] / "scripts/fit_pusht_control.py"))


def test_response_installed_after_prior_request():
    # Installations at 0, 16, 28 and 41 correspond to requests at 0, 13, 25, 37.
    steps = np.r_[0:16, 3:15, 3:16, 4:9]
    inference = np.repeat(np.arange(1, 5), [16, 12, 13, 5])
    assert fit["request_pairs"](inference, steps) == [(13, 3), (12, 3), (12, 4)]
    steps[1] = 2
    with pytest.raises(ValueError, match="RTC log"):
        fit["request_pairs"](inference, steps)


def test_schedule_keeps_reset_separate():
    report = fit["schedule"]([[(13, 3), (12, 3), (12, 4)], [(13, 3), (12, 3)]])
    assert report["first"] == [[13, 3, 2]]
    assert report["steady"] == [[12, 3, 2], [12, 4, 1]]
    assert report["conditional"] == {"13,3": [[12, 3, 2]], "12,3": [[12, 4, 1]]}
    assert report["initial_stride"] == 13 and report["handover"] == 3


def test_fir_predicts_next_measurement_without_reading_future_command():
    rng = np.random.default_rng(123)
    w = rng.normal(size=(7, 18))
    samples = []
    for pos in range(20):
        u = rng.standard_normal((60, 7))
        q = np.zeros_like(u)
        for t in range(18, 59):
            q[t + 1] = u[t] + (np.diff(u[t - 18 : t + 1], axis=0).T * w).sum(axis=1)
        obs = fit["design"](q, u)
        samples.append((pos, obs))
        u[19:] = 0
        new = fit["design"](q, u)
        for x, y in zip(obs, new, strict=True):
            np.testing.assert_allclose(x[0], y[0])
    _, recovered = fit["fit_servo"]([obs for _, obs in samples])
    np.testing.assert_allclose(recovered, w, atol=1e-10)
    errors = fit["cross_validate"](samples)
    assert errors["next_tick"]["frames"] == 20 * 41
    assert errors["next_tick"]["rmse_rad"] < 1e-10
    assert errors["same_tick"]["rmse_rad"] > 1


def test_no_held_out_cases_even_when_ids_overlap(tmp_path, monkeypatch):
    train = {"split": "train", "id": "a/ep0000.npz"}
    other = {"split": "test", "id": "b/ep0000.npz"}
    monkeypatch.setattr(fit["data"], "groups", lambda m, camera: m["episodes"])
    assert fit["training_plan"]({"episodes": [train, other]}, tmp_path) == [train]
    with pytest.raises(ValueError, match="both"):
        fit["training_plan"](
            {"episodes": [train, dict(other, id="a/ep0001.npz")]}, tmp_path
        )
    with pytest.raises(ValueError, match="held-out"):
        fit["load_training"](other, tmp_path / "missing", tmp_path)


def test_join_uses_exported_file_index_and_checks_time_alignment(tmp_path):
    meta = tmp_path / "meta/episodes/chunk-000"
    meta.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {"episode_index": [9], "data/file_index": [3], "data/chunk_index": [2]}
        ),
        meta / "file-000.parquet",
    )
    path = fit["files"](tmp_path)[9]
    assert path == tmp_path / "data/chunk-002/file-003.parquet"
    path.parent.mkdir(parents=True)
    n = 28
    q = np.zeros((n, 7))
    u = np.arange(n * 7, dtype=float).reshape(n, 7) * 0.001
    pq.write_table(
        pa.table(
            {
                "episode_index": [9] * n,
                "observation.state": q.tolist(),
                "eval.controller_action.left": u.tolist(),
                "eval.inference_index": [1] * 16 + [2] * 12,
                "eval.chunk_step": np.r_[0:16, 4:16].tolist(),
                "action": np.zeros((n, 8)).tolist(),
            }
        ),
        path,
    )
    (tmp_path / "observations").mkdir()
    case = {
        "split": "train",
        "id": "a/ep0009.npz",
        "file": "log.npz",
        "at": "2026-11-13",
    }
    np.savez(tmp_path / "observations/log.npz", q=q, target=np.roll(u, 1, axis=0))
    with pytest.raises(ValueError, match="misaligned"):
        fit["load_training"](case, path, tmp_path)
    np.savez(tmp_path / "observations/log.npz", q=q, target=u)
    _, pairs, _ = fit["load_training"](case, path, tmp_path)
    assert pairs == [(12, 4)]


@pytest.fixture
def runner():
    pytest.importorskip("cv2")
    return runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/eval_pusht_closed_loop.py")
    )


def synthetic_trial(runner, day="2026-11-28", condition="default"):
    from types import SimpleNamespace

    t = runner["Trial"].__new__(runner["Trial"])
    t.case = {"at": day, "condition": condition}
    t.home = np.arange(7, dtype=float)
    t.posture = day >= "2026-11-18"
    t.env = SimpleNamespace(
        q=t.home + 0.01, history=np.tile(t.home + 0.01, (19, 1)), frame=0
    )
    t.limit = 200
    t.previous = t.pending = None
    return t


def test_variable_request_carries_last_handover_and_normalized_tail(
    runner, monkeypatch
):
    t = synthetic_trial(runner)
    pairs = [(13, 3), (12, 4), (11, 3), (13, 3)]
    schedule = fit["schedule"]([pairs])
    t.configure_control(
        {"servo": np.zeros((7, 18)), "timing": {"standard": schedule}}, 42
    )
    # Replace kinematics with labeled targets to audit the exact selected rows.
    committed = []
    anchors = []

    def integrate(anchor, actions, posture, home):
        anchors.append(anchor.copy())
        return actions

    def commit(targets):
        committed.extend(targets[:, 0].tolist())
        t.env.history[-1] = targets[-1]
        t.env.frame += len(targets)

    t.commit = commit
    monkeypatch.setattr(runner["controller"], "integrate", integrate)
    for i, (stride, handover) in enumerate(pairs):
        assert (t.stride, t.handover) == (stride, handover)
        actions = np.broadcast_to((np.arange(16) + i * 100)[:, None], (16, 8)).copy()
        norm = actions - 1000
        t.advance(norm, actions)
        np.testing.assert_array_equal(
            t.pending, actions[stride : stride + handover, :7]
        )
        # RTC conditions on the *entire* unexecuted model-space prefix.
        np.testing.assert_array_equal(t.previous, norm[stride:])
    np.testing.assert_array_equal(committed, np.r_[0:16, 103:116, 204:214, 303:313])
    np.testing.assert_array_equal(anchors[0], t.home)
    np.testing.assert_array_equal(np.array(anchors[1:])[:, 0], [12, 111, 210])


@pytest.mark.parametrize(
    ("day", "condition", "mode"),
    [
        ("2026-11-13", "easy", "early"),
        ("2026-11-19", "default", "nov19_nominal"),
        ("2026-11-19", "easy", "standard"),
        ("2026-11-28", "medium", "standard"),
    ],
)
def test_control_calibration_preserves_proprioception_and_clock(
    runner, day, condition, mode
):
    t = synthetic_trial(runner, day, condition)
    measured = t.env.q.copy()
    pairs = [(13, 3), (12, 3), (11, 4), (12, 3), (12, 3)]
    config = {
        "servo": np.full((7, 18), 0.2),
        "early_servo": np.full((7, 18), 0.1),
        "timing": {mode: fit["schedule"]([pairs])},
    }
    t.configure_control(config, 42, sampled=False)
    np.testing.assert_array_equal(t.env.q, measured)
    np.testing.assert_array_equal(
        t.env.history, np.tile(t.home if t.posture else measured, (19, 1))
    )
    np.testing.assert_array_equal(
        t.env.weights, config["servo" if t.posture else "early_servo"]
    )
    assert (t.stride, t.handover) == (13, 3)
    assert t.next_timing() == (12, 3)


def test_timing_seed_ignores_per_trial_diffusion_draws(runner):
    a, b = synthetic_trial(runner), synthetic_trial(runner)
    config = {
        "servo": np.zeros((7, 18)),
        "timing": {
            "standard": fit["schedule"]([[(13, 3), (12, 3), (13, 3), (12, 4), (13, 3)]])
        },
    }
    for i, t in enumerate((a, b)):
        t.rng = np.random.default_rng([42, i])
        t.configure_control(config, 42)
    for _ in range(30):
        a.rng.normal(size=200)
        a.stride, a.handover = a.next_timing()
        b.stride, b.handover = b.next_timing()
        assert (a.stride, a.handover) == (b.stride, b.handover)


def test_calibration_cannot_silently_change_split_or_revision(runner, tmp_path):
    import json

    m = {"episodes": [{"id": "A", "split": "train"}, {"id": "B", "split": "test"}]}
    path = tmp_path / "rev"
    path.mkdir()
    for rev, ids in (("rev", ["A", "B"]), ("old", ["A"])):
        (path / "control_fit.json").write_text(
            json.dumps({"revision": rev, "training_episodes": ids})
        )
        with pytest.raises(ValueError, match="training split"):
            runner["load_control"](path, m)


def test_final_request_uses_remaining_chunk(runner, monkeypatch):
    t = synthetic_trial(runner)
    t.limit = 16
    t.configure_control(
        {
            "servo": np.zeros((7, 18)),
            "timing": {"standard": fit["schedule"]([[(13, 3), (12, 3)]])},
        },
        123,
    )
    monkeypatch.setattr(
        runner["controller"], "integrate", lambda _, actions, *args: actions
    )
    actions = np.ones((16, 8))
    batches = []
    t.commit = batches.append
    t.advance(actions, actions)
    assert len(batches) == 1 and len(batches[0]) == 16
