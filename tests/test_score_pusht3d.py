"""Verify paired 3D scoring without recordings or policy weights."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_pusht3d as scorer

from dual_flexiv_control.real2sim.pusht import geometry, success
from dual_flexiv_control.real2sim.pusht.closed_loop import controller


def test_matched_curves_and_tied_cutoffs():
    labels = {"policy": ("Curriculum 09", "")}

    def panel(value):
        return {
            "policy": [
                {"condition": c, "seed": 1, "position": i, "return_iou": value}
                for c in scorer.LEVELS.values()
                for i in range(20)
            ]
        }

    new, old = panel(0.59), panel(0.44)
    pooled, *levels = scorer.compare(new, old, labels, 1)
    assert pooled["mesh_hits_59"] == pooled["matched_hits_44"] == 80
    assert pooled["delta_sr_59"] == 1 and pooled["delta_sr_44"] == 0
    assert pooled["delta_auc"] == pytest.approx(0.15)
    assert [row["n"] for row in levels] == [20] * 4
    old["policy"][1]["position"] = 0
    with pytest.raises(ValueError, match="unmatched starts"):
        list(scorer.compare(new, old, labels, 1))


def test_verify_mesh_evidence(tmp_path):
    config = {"benchmark": {}, "positions": list(range(20))}
    rule = {"iou_threshold": 0.59, "min_eef_y_m": 0.17}
    job = {"checkpoint": "example", "sha256": {}}
    batch = tmp_path / "1/example/nominal"
    batch.mkdir(parents=True)
    metadata = {
        **scorer.mesh.replicas.metadata({}, job, "nominal", 1),
        "mesh_run": scorer.mesh.rank.digest(config),
        "positions": config["positions"],
    }
    (batch / "run.json").write_text(json.dumps(metadata))
    # Aligned early, but the end effector only returns at the last tick.
    q = np.tile(controller.HOME, (160, 1))
    q[1:-1, 0] -= 1
    goal = np.array([0.5, 0.1, 0.0])
    pose = np.tile(goal, (160, 1))
    pose[0, 0] -= 0.3
    data = {
        "q": q,
        "pose": pose,
        "goal": goal,
        "budget": 1500,
        "tip": np.zeros((160, 2)),
        "ious": success.overlaps(pose, goal),
        "eef": geometry.forward(q, 0.0)[:, 1],
    }
    cases = []
    for i in config["positions"]:
        cases.append(
            {
                "position": i,
                "budget": 1500,
                "q0": q[0],
                "initial": pose[0],
                "goal": goal,
            }
        )
        np.savez(batch / f"{i:02d}.npz", case=f"example/nominal/{i:02d}.npz", **data)

    def read():
        return list(scorer.mesh_batch(tmp_path, config, job, "nominal", 1, cases, rule))

    rows = read()
    assert len(rows) == 20
    assert rows[0]["best_frame"] == 159 and rows[0]["strict"] == 1
    assert rows[0]["early_iou"] == pytest.approx(1)
    # Appending any frames after first success violates the stopping rule.
    q[-2] = controller.HOME
    data["eef"] = geometry.forward(q, 0.0)[:, 1]
    np.savez(batch / "00.npz", case="example/nominal/00.npz", **data)
    with pytest.raises(ValueError, match="stopping time"):
        read()
    (batch / "19.npz").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        read()
    config["mesh"] = "different"
    with pytest.raises(ValueError, match="wrong inputs"):
        read()
