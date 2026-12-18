"""Synthetic checks for Plot Designer method names, arm selection and scene provenance."""

import sys
from pathlib import Path

import numpy as np
import pytest
from test_pusht_candidate_summary import seeds, summary, traces
from test_pusht_candidates import save, synthesize

published = summary["reported"]
december = published.december


def test_published_counts_and_display_levels():
    assert list(published.LEVELS.items()) == [
        ("nominal", "Nominal"),
        ("easy", "Easy"),
        ("medium", "Hard"),
        ("hard", "Extra hard"),
    ]
    assert {k: published.hardware(k, "mean")[:2] for k in published.CHECKPOINTS} == {
        "π₀.₅": (23, 80),
        "RoboEngine": (19, 80),
        "RoViAug": (23, 80),
        "Ours": (45, 80),
    }
    assert published.hardware("Ours", "medium") == (9, 20, 0.45)
    assert published.hardware("Ours", "hard") == (0, 20, 0.0)
    assert published.hardware("01_diff", "hard") == (None, None, None)


def test_extra_hard_never_uses_november_traces(tmp_path):
    base = synthesize(tmp_path)
    frozen = published.read(base / "ranking/stable.json")
    template = published.read(base / "panels/train-571/panel.json")
    for f in december.ASSETS:
        save(base / "december/assets" / f, {})
    signature = december.signature(base, frozen, "push")
    bank, rule = template["cases"], template["rule"]
    hashes = {"weights": "a" * 64, "tokenizer": "b" * 64, "normalization": "c" * 64}
    inputs = {"01_diff": {"sha256": hashes, "run": "new"}}
    shape = (2, 20, len(published.rank.ranking.FEATURES))
    data = {("01_diff", c): np.zeros(shape) for c in bank}
    for seed in seeds:
        for reserved, run in [(False, "train"), (True, "frozen")]:
            policies = {
                ids[0]: "push"
                for name, ids in published.CHECKPOINTS.items()
                if (name == "RoViAug") == reserved
            }
            save(
                base / f"panels/{run}-{seed}/panel.json",
                {
                    **template,
                    "seed": seed,
                    "policy_settings": policies,
                    "partition": "holdout" if reserved else "train",
                },
            )
        for method, keys in published.CHECKPOINTS.items():
            run = "frozen" if method == "RoViAug" else "train"
            for c, ck in zip(bank, keys, strict=True):
                if c == "hard" or (c == "medium" and method in ("RoboEngine", "π₀.₅")):
                    continue
                traces(base / f"panels/{run}-{seed}", ck, c)
        # Deliberately give the December scenes different outcomes.
        for method, ck in [
            *((k, v[-1]) for k, v in published.CHECKPOINTS.items()),
            ("01_diff", "01_diff"),
        ]:
            conds = ["medium", "hard"] if method in ("RoboEngine", "π₀.₅") else ["hard"]
            item = {"input": {"name": ck}, "sha256": hashes}
            december.prepare(base, frozen, signature, {ck: item}, conds)
            for c in conds:
                traces(base / "december" / str(seed), ck, c, hit=True)

    meta = published.complete(base, frozen, bank, rule, "push", inputs, data)
    assert len(data) == 20 and np.all(data["01_diff", "hard"][..., 1] == 1)
    assert np.all(data["Ours", "medium"][..., 1] == 0)
    assert np.all(data["RoboEngine", "medium"][..., 1] == 1)
    assert "7fe2" in meta["sources"]["RoboEngine"]["nominal"][0]
    assert "20c3" in meta["sources"]["RoboEngine"]["medium"][0]
    model = {"recipe": "strict", "intercept": -1.0, "weights": [2.0]}
    rows = list(
        published.annotate(
            summary["comparisons"](data, model, inputs, "pooled", repeats=25)
        )
    )
    stats = published.agreement(rows)
    assert stats["Extra hard"]["pearson_r"] is None
    assert stats["Nominal"]["n_methods"] == 4
    for r in rows:
        if r["method"] == "Curriculum":
            assert r["reported_sr"] is None
            if r["level"] == "Mean":
                assert r["sim_hits"] == 0 and r["sim_n"] == 160
        else:
            assert r["candidate_win_support"] is None
    save(base / "december/assets/wrist.png", {"changed": True})
    with pytest.raises(ValueError, match="December inputs"):
        published.complete(base, frozen, bank, rule, "push", inputs, data)


def test_december_rejects_changed_inputs(tmp_path, monkeypatch):
    base = synthesize(tmp_path)
    frozen = published.read(base / "ranking/stable.json")
    bad = {
        "sha256": {"weights": "a", "normalization": "b"},
        "input": {"name": "new", "recorded_norm": "other"},
    }
    with pytest.raises(ValueError, match="normalization"):
        december.prepare(base, frozen, {}, {"new": bad}, ["hard"])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(Path(december.__file__)),
            "--root",
            str(tmp_path),
            "--prepare-only",
            "--candidates",
            "x",
        ],
    )
    with pytest.raises(FileNotFoundError, match="hard.npz"):
        december.main()


def test_phase_timing_and_nearest_neighbor():
    seed = 571
    for position in range(20):
        phases = [
            december.light_phase(seed, position, frame) for frame in (0, 47, 94, 141)
        ]
        assert (phases[0] + 1) % 3 == phases[1]
        assert (phases[1] + 1) % 3 == phases[2]
        assert phases[-1] == phases[0]
    full = december.camera.cKDTree([[0.0, 0.0], [2.0, 1.0], [3.0, 1.0]])
    lookup = december.PhaseIndex(full, np.array([False, True, True]))
    assert lookup.query([0.0, 0.0])[1] == 1
    assert lookup.query([3.0, 1.0])[1] == 2


def test_scene_restores_original_simulator_on_error():
    original = december.loop.Cameras, december.loop.Trial, december.camera.block
    with pytest.raises(RuntimeError, match="stop"), december.december_scene():
        assert december.loop.Cameras is not original[0]
        raise RuntimeError("stop")
    assert original == (
        december.loop.Cameras,
        december.loop.Trial,
        december.camera.block,
    )
