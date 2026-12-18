"""Independent physical checks and held-out reporting. Never used to fit a model."""

import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import experiments, scene, servo
from .pipeline import save_json
from .records import Motion


def protrusion_mm(poses, block, size):
    """Measure a block end relative to the outer faces immediately above and below."""
    layer, slot = block["layer"], block["slot"]
    pos = poses[-1]
    length, width, _ = size
    row = (layer - 1) * 3
    index = row + slot + 1
    # Free joints are ordered [xyz, wxyz]. Take the center of the far end.
    rotation = Rotation.from_quat(pos[index, [4, 5, 6, 3]])
    end = pos[index, 0] + rotation.as_matrix()[0, 0] * length / 2
    neighbor = np.mean(pos[[row - 1, row + 5], 0]) + width / 2
    return float((end - neighbor) * 1000)


def _simulate(args):
    snapshot, config, info = args
    root = snapshot.parents[1] / "replays" / snapshot.name
    root.mkdir(parents=True, exist_ok=True)
    target = root / info["name"]
    if target.exists():
        return json.loads((target / "metrics.json").read_text())
    xml = (snapshot / scene.tower_file(info["layers"], info.get("gap_m", 0.0))).read_text()
    with np.load(snapshot / (info["name"] + ".npz")) as probe:
        poses = scene.replay(xml, config, probe)
    movement = np.linalg.norm(poses[-1, :, :3] - poses[0, :, :3], axis=1)
    result = {
        **info,
        "max_shift_mm": float(1000 * movement.max()),
        "top_shift_mm": float(1000 * np.median(movement[-3:])),
        "frames": len(poses),
    }
    if info["camera"]:
        mm = protrusion_mm(poses, info["camera"], config["block_size"])
        result.update(predicted_mm=mm, error_mm=mm - info["camera"]["out_mm"])
    with tempfile.TemporaryDirectory(dir=root) as directory:
        folder = Path(directory)
        np.savez_compressed(folder / "trajectory.npz", poses=poses)
        save_json(folder / "metrics.json", result)
        folder.rename(target)
    return result


def replay_split(snapshot, split, jobs):
    manifest = json.loads((snapshot / "manifest.json").read_text())
    tasks = [(snapshot, manifest["config"], p) for p in manifest["probes"] if p["split"] == split]
    if not tasks:
        raise ValueError(f"no {split} probes to replay")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(_simulate, tasks))
    errors = [abs(row["error_mm"]) for row in results if "error_mm" in row]
    report = {
        "revision": snapshot.name,
        "split": split,
        "replays": results,
        "n_camera": len(errors),
        "camera_mae_mm": float(np.mean(errors)) if errors else None,
    }
    save_json(snapshot.parents[1] / "replays" / snapshot.name / f"{split}.json", report)
    return report


def held_out(engine, snapshot, raw, winner, jobs):
    root = snapshot.parents[1]
    manifest = json.loads((snapshot / "manifest.json").read_text())
    if not manifest["contact_counts"]["test"]:
        raise ValueError("no test contacts in this revision")
    source = root / "experiments" / winner["id"] / "candidate.py"
    if experiments.digest(source.read_text()) != winner["program"]:
        raise ValueError("archived winner changed")
    candidate = experiments.evaluate(engine, snapshot, raw, source, "test", winner["id"])
    baseline = experiments.evaluate(engine, snapshot, raw, experiments.BASELINE, "test")
    if not candidate["ok"] or not baseline["ok"]:
        raise ValueError("held-out AutoSim evaluation failed")
    with np.load(snapshot / "test_motion.npz") as a:
        tracks = [
            Motion("", 0, a[f"{i}_q"], a[f"{i}_target"], None, None) for i in range(len(a.files) // 2)
        ]
    score = servo.score(np.array(manifest["model"]["servo"]), tracks)
    physics = replay_split(snapshot, "test", jobs)
    result = {
        "revision": snapshot.name,
        "servo": score,
        "winner": winner["id"],
        "force": candidate,
        "persistence": baseline,
        "physics": physics,
    }
    save_json(root / "experiments" / candidate["id"] / "test.json", result)
    return result
