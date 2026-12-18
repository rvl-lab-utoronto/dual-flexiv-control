"""Synthetic prospective panels. These tests use no hardware recordings or CUDA."""

import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

for pkg in ("cv2", "numba"):
    pytest.importorskip(pkg)

module = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/eval_pusht_candidates.py")
)
rank = module["rank"]
runner = module["runner"]
loop = module["loop"]


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def candidate(tmp_path):
    ckpt = tmp_path / "converted"
    ckpt.mkdir()
    (ckpt / "model.safetensors").write_bytes(b"dummy weights")
    (ckpt / "paligemma_tokenizer.model").write_bytes(b"dummy tokenizer")
    stats = tmp_path / "stats.json"
    save(
        stats,
        {
            "norm_stats": {
                k: {"q01": [-1] * 8, "q99": [1] * 8} for k in ("state", "actions")
            }
        },
    )
    path = tmp_path / "input.json"
    save(
        path,
        {
            "name": "alpha",
            "checkpoint": str(ckpt),
            "normalization": str(stats),
            "provenance": {"step": 900},
        },
    )
    return path


def test_candidate_identity(candidate):
    obj = json.loads(candidate.read_text())
    first = module["candidates"](candidate)
    save(candidate, [obj])
    assert module["candidates"](candidate) == first
    group = module["candidate_groups"](first, "push", {"easy": [{"position": 7}]})[
        "alpha", "easy"
    ]
    assert group["cases"] == [{"id": "alpha/easy/07.npz", "position": 7}]
    assert group["settings"]["prompt"] == "push"
    assert (
        group["server"]["policy_artifact"]["normalization"]["sha256"]
        == first["alpha"]["sha256"]["normalization"]
    )
    save(candidate, [obj, obj])
    with pytest.raises(ValueError, match="duplicate"):
        module["candidates"](candidate)
    save(candidate, dict(obj, name="../unsafe"))
    with pytest.raises(ValueError, match="invalid"):
        module["candidates"](candidate)


def synthesize(root):
    rev = "synthetic"
    base = root / "closed_loop" / rev
    save(root / "current.json", {"revision": rev})
    cases = [
        {"position": i, "id": f"train/{i}", "split": "train", "condition": "easy"}
        for i in range(20)
    ]
    rule = {"iou_threshold": 0.59, "min_eef_y_m": 0.17}
    save(
        root / "snapshots" / rev / "manifest.json",
        {
            "revision": rev,
            "episodes": cases,
            "config": {"val": [], "test": []},
            "model": {"parameters": [], "fitted": [], "servo": [], "registration": {}},
            "scoring": {"rules": {"calibrated": rule}},
        },
    )
    save(
        base / "control_fit.json",
        {"revision": rev, "training_episodes": [c["id"] for c in cases]},
    )
    save(base / "wrist/color.safetensors", {})
    save(base / "assets/image", {})
    sources = [
        Path(runner.__file__),
        Path(loop.__file__),
        *sorted(Path(runner.controller.__file__).parent.glob("*.py")),
    ]
    template = {
        "revision": rev,
        "control": "sampled",
        "rule": rule,
        "control_sha256": loop.hash_file(base / "control_fit.json"),
        "assets": {"image": loop.hash_file(base / "assets/image")},
        "source": {p.name: loop.hash_file(p) for p in sources},
        "wrist_sha256": loop.hash_file(base / "wrist/color.safetensors"),
        "cases": {
            cond: [
                {
                    "position": i,
                    "q0": [0.0] * 7,
                    "initial": [0.0, 0.0, 0.0],
                    "goal": [1.0, 1.0, 0.0],
                    "budget": 1,
                }
                for i in range(20)
            ]
            for cond in runner.CONDITIONS
        },
    }
    for seed in [571, 9901]:
        save(
            base / f"panels/train-{seed}/panel.json",
            dict(
                template,
                seed=seed,
                partition="train",
                policy_settings={"bf71demo": "push"},
            ),
        )
    save(
        base / "ranking/stable.json",
        {
            "settings": {"panel": rank.digest(template), "seeds": [571, 9901]},
            "source": rank.source_signature(),
            "train_runs": ["train-571", "train-9901"],
            "model": {
                "recipe": "robust",
                "weights": [1.0, 1.0, 1.0, 1.0],
                "intercept": -1.0,
            },
        },
    )
    return base


def test_prepare_and_score_without_labels(candidate, tmp_path, monkeypatch):
    base = synthesize(tmp_path)

    def run(*args):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "eval_pusht_candidates.py",
                "--candidates",
                str(candidate),
                "--run",
                "proto",
                "--root",
                str(tmp_path),
                *args,
            ],
        )
        module["main"]()

    run("--seed", "571", "--prepare-only")
    run("--seed", "9901", "--prepare-only")
    cache = base / "candidates"
    for seed in [571, 9901]:
        path = cache / f"proto-{seed}"
        assert json.loads((path / "panel.json").read_text())["prompt"] == "push"
        for cond in runner.CONDITIONS:
            for i in range(20):
                key = f"alpha/{cond}/{i:02}.npz"
                (path / key).parent.mkdir(parents=True, exist_ok=True)
                q = np.zeros((2, 7))
                np.savez(
                    path / key,
                    case=key,
                    goal=[1.0, 1.0, 0.0],
                    budget=1,
                    q=q,
                    pose=np.zeros((2, 3)),
                    tip=np.zeros((2, 2)),
                    ious=np.zeros(2),
                    eef=rank.score.geometry.forward(q, 0.0)[:, 1],
                )
    run("--score")
    cells = json.loads((cache / "proto.json").read_text())["cells"]
    assert {r["condition"] for r in cells} == set(runner.CONDITIONS)
    for row in cells:
        assert row["policy"] == "alpha" and "human_sr" not in row
        assert row["sim_by_seed"] == [0, 0] and row["sim_sr"] == 0
        assert row["predicted_sr"] == pytest.approx(1 / (1 + np.e))
    (cache / "proto-571/alpha/easy/00.npz").unlink()
    with pytest.raises(FileNotFoundError):
        run("--score", "--conditions", "nominal")
    (tmp_path / "converted/model.safetensors").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="candidate inputs changed"):
        run("--seed", "9901", "--prepare-only")
    (base / "assets/image").write_text("changed")
    with pytest.raises(ValueError, match="differs from the frozen panel"):
        run("--score")
