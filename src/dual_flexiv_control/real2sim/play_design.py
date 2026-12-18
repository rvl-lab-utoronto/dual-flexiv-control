"""Screen a left-arm push in the fitted Jenga scene, then check a frozen choice.

The fingers follow a prescribed Cartesian path in the registered tower frame. Only
the interaction up to withdrawal is modeled. Recorded prefixes provide disturbed
initial states, not independent physical trials of the proposed action.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from . import scene
from .validation import protrusion_mm

BAND_MM = (25.0, 30.0)
MAX_SHIFT_MM = 2.0  # Screening criterion for relative comparison, not a hardware limit.
PUSH_M_S = 0.006
DEFAULT = Path("outputs/real2sim/jenga/snapshots/f2e288b8a28d1aec")


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _profile(start, end_x, speed):
    steps = int(np.ceil(abs(end_x - start[0]) / speed * 100))
    t = np.linspace(0, 1, steps + 1)
    points = np.tile(start, (steps + 1, 1)).astype(float)
    points[:, 0] += (end_x - start[0]) * t ** 3 * (10 - 15 * t + 6 * t ** 2)
    return points


def stroke(start, end_x):
    """Quintic penetration at the design's mean speed, dwell, withdraw, settle."""
    push = _profile(start, end_x, PUSH_M_S)
    retreat = _profile(push[-1], start[0], 0.030)
    return np.vstack([push, np.tile(push[-1], (20, 1)), retreat[1:], np.tile(start, (30, 1))])


def _metrics(poses, layer, slot, size):
    target = (layer - 1) * 3 + slot + 1
    distance = 1000 * np.linalg.norm(poses[:, :, :3] - poses[:1, :, :3], axis=2)
    distance[:, target] = 0
    mm = protrusion_mm(poses, {"layer": layer, "slot": slot}, size)
    shift = float(distance.max())
    inside = BAND_MM[0] <= mm <= BAND_MM[1]
    return {"out_mm": mm, "neighbor_mm": shift, "top_mm": float(distance[:, -3:].max()),
            "settled_neighbor_mm": float(distance[-1].max()), "in_band": inside,
            "passed": inside and shift <= MAX_SHIFT_MM}


def assess(snapshot, layers, layer, slot, travel_m, *, variant="fitted", offset_mm=(0, 0, 0),
           friction_scale=1.0, prefix=None):
    """One open-loop proposal. Even layer IDs are one-based and slots run from -1 to 1."""
    if (layers not in (6, 7) or layer not in (4, 6) or layer >= layers
            or slot not in (-1, 0, 1) or not 0 < travel_m <= 0.035):
        raise ValueError("expected a full 6/7-layer tower, interior layer 4/6, valid slot and stroke")
    snapshot = Path(snapshot)
    m = json.loads((snapshot / "manifest.json").read_text())
    config, model = m["config"], m["model"]
    size = config["block_size"]
    length, width, height = size
    key = f"{layers - layer}:{slot}"
    mu = dict(model["by_slot"])
    calibrated = key in mu
    if variant != "fitted":
        if layers != 6 or variant not in ("explicit_median", "interpolated"):
            raise ValueError("unsupported friction control")
        for digit in (-1, 0, 1):
            mu[f"2:{digit}"] = (model["friction"] if variant == "explicit_median" else
                                 (mu[f"1:{digit}"] + mu[f"3:{digit}"]) / 2)
    if friction_scale != 1:
        mu[key] = mu[key] * friction_scale
    xml = scene.build_xml(config, layers, model["friction"], mu)
    start = np.array([-length / 2 - 0.008, slot * width, (layer - 0.5) * height])
    start += np.array(offset_mm) / 1000
    if prefix is not None:
        start = prefix["tip"][-1]
    tip = stroke(start, -length / 2 + travel_m + offset_mm[0] / 1000)
    times = np.arange(len(tip)) / 100
    begin = 0
    if prefix is not None:
        begin = len(prefix["tip"]) - 1
        times = np.r_[prefix["times"][:-1], times + prefix["times"][-1]]
        tip = np.vstack([prefix["tip"][:-1], tip])
    poses = scene.replay(xml, config, {"times": times, "tip": tip})
    return {"layers": layers, "layer": layer, "slot": slot, "travel_m": travel_m,
            "variant": variant, "fitted_slot": calibrated, "offset_mm": list(offset_mm),
            "friction": mu.get(key, model["friction"]), "friction_scale": friction_scale,
            "before_out_mm": protrusion_mm(poses[:begin + 1], {"layer": layer, "slot": slot}, size),
            **_metrics(poses[begin:], layer, slot, size)}


def _grid():
    for layers in (6, 7):
        for layer in range(4, layers, 2):
            for slot in (-1, 0, 1):
                for mm in ((25, 28, 30) if slot else (28,)):
                    yield dict(layers=layers, layer=layer, slot=slot, travel_m=mm / 1000)
    for variant in ("explicit_median", "interpolated"):
        for slot in (-1, 1):
            yield dict(layers=6, layer=4, slot=slot, travel_m=.028, variant=variant)


def _choice(row):
    return {key: row[key] for key in ("layers", "layer", "slot", "travel_m")}


def _assess(job):
    snapshot, settings = job
    return assess(snapshot, **settings)


def _rank(row):
    """Require a passing nominal case. Rank robustness, disturbance, then centering."""
    return (-row["passes"], row["max_neighbor_mm"], row["mean_abs_center_error_mm"])


def _screen(snapshot, pool):
    nominal = list(pool.map(_assess, [(snapshot, x) for x in _grid()]))
    stress = []
    for item in nominal:
        if item["variant"] == "fitted" and item["fitted_slot"] and item["passed"]:
            for sign in (-1, 1):
                for scale in (0.8, 1.2):
                    stress.append((snapshot, {**_choice(item), "friction_scale": scale,
                                              "offset_mm": [1.5 * sign, -2 * sign, 1.5 * sign]}))
    perturbed = list(pool.map(_assess, stress))
    ranking = []
    for row in nominal:
        trials = [r for r in perturbed if _choice(row) == _choice(r)]
        if not trials:
            continue
        ranking.append({**_choice(row), "passes": sum(t["passed"] for t in trials),
                        "n": len(trials), "max_neighbor_mm": max(t["neighbor_mm"] for t in trials),
                        "mean_abs_center_error_mm": float(np.mean(
                            [abs(t["out_mm"] - np.mean(BAND_MM)) for t in trials]))})
    if not ranking:
        raise ValueError("no nominal push passed on a calibrated slot")
    return {"screen": nominal, "stress": perturbed, "ranking": sorted(ranking, key=_rank)}


def _prefix(snapshot, info, events, choice, config):
    """Stop before the selected slot's first contact. Ignore subsequent recorded motion."""
    with np.load(snapshot / (info["name"] + ".npz"), allow_pickle=False) as data:
        if data["poker"].item() != "left":
            return None, "right-arm sweep"
        layer, slot = choice["layer"], choice["slot"]
        matches = [e["frame"] for e in events if e["probe"] == info["name"]
                   and e["layer"] == layer and e["slot"] == slot]
        if not matches:
            return None, "no registered visit to target"
        end = min(matches) - int(data["frame"])
        tip = data["tip"][:end]
        length, width, height = config["block_size"]
        near = ((tip[:, 0] < -length / 2 - .008) & (tip[:, 0] > -length / 2 - .015)
                & (abs(tip[:, 1] - slot * width) < .005)
                & (abs(tip[:, 2] - (layer - .5) * height) < .005))
        candidates = np.flatnonzero(near)
        if not len(candidates):
            return None, "no aligned approach before contact"
        k = int(candidates[-1]) + 1
        return {"tip": tip[:k], "times": data["times"][:k]}, None


def _evaluate(snapshot, manifest, split, choice, pool):
    jobs, refs, excluded = [], [], []
    for info in manifest["probes"]:
        if info["split"] != split:
            continue
        ref = {"episode": info["episode"], "probe": info["name"]}
        if info["layers"] != choice["layers"]:
            excluded.append({**ref, "reason": "different tower height"})
            continue
        prefix, why = _prefix(snapshot, info, manifest["events"][split], choice, manifest["config"])
        if why:
            excluded.append({**ref, "reason": why})
            continue
        ref.update(prefix_frames=len(prefix["tip"]), start_xyz_m=prefix["tip"][-1].tolist(),
                   probe_sha256=_hash(snapshot / (info["name"] + ".npz")))
        refs.append(ref)
        jobs.append((snapshot, {**choice, "prefix": prefix}))
    runs = [{**ref, **row} for ref, row in zip(refs, pool.map(_assess, jobs))]
    return {"split": split, "n": len(runs), "passes": sum(r["passed"] for r in runs),
            "runs": runs, "excluded": excluded}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "test"))
    parser.add_argument("--snapshot", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    snapshot, output = args.snapshot.resolve(), args.output.resolve()
    if output.is_relative_to(snapshot):
        parser.error("use a separate experiment directory")
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{args.stage}.json"
    if path.exists():
        parser.error(f"refusing to overwrite {path}")
    manifest = json.loads((snapshot / "manifest.json").read_text())
    identity = {"snapshot": snapshot.name, "manifest_sha256": _hash(snapshot / "manifest.json"),
                "mujoco": mujoco.__version__, "script_sha256": _hash(Path(__file__)),
                "scene_sha256": _hash(Path(scene.__file__))}
    # The scene builder gained optional pitch after this snapshot. Historical
    # replays must still use the byte-identical, zero-gap seven-layer model.
    model = manifest["model"]
    original_xml = snapshot / scene.tower_file(7)
    generated = scene.build_xml(manifest["config"], 7, model["friction"], model["by_slot"])
    if generated.encode() != original_xml.read_bytes():
        parser.error("the generated historical scene differs from its snapshot")
    identity["historical_xml_sha256"] = _hash(original_xml)
    report = {"identity": identity, "stage": args.stage,
              "command": shlex.join([sys.executable, "-m", __spec__.name, *argv]),
              "aim_mm": BAND_MM, "max_neighbor_mm": MAX_SHIFT_MM, "push_m_s": PUSH_M_S,
              "limitations": [
                  "Full towers, prescribed tip motion and parked right arm. No force stop or grasp.",
                  "Recorded prefixes condition a counterfactual. No real outcome labels are scored.",
                  "Six-layer friction is extrapolated. Perturbations are hypotheses.",
                  "Movement measures sampled block center translation, not rotation or stability.",
              ]}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        if args.stage == "select":
            report.update(_screen(snapshot, pool))
            choice = _choice(report["ranking"][0])
            report["choice"] = choice
            print("Screen winner", choice, flush=True)
            for split in ("train", "val"):
                report[split] = _evaluate(snapshot, manifest, split, choice, pool)
                print(split, report[split]["passes"], "/", report[split]["n"], flush=True)
        else:
            selection = output / "select.json"
            prior = json.loads(selection.read_text())
            if prior["identity"] != identity or prior["choice"] != _choice(prior["ranking"][0]):
                parser.error("the selection, scene or snapshot changed")
            choice = prior["choice"]
            report.update(choice=choice, selection_sha256=_hash(selection))
            report["test"] = _evaluate(snapshot, manifest, "test", choice, pool)
            print("test", report["test"]["passes"], "/", report["test"]["n"])
    with path.open("x") as file:
        json.dump(report, file, allow_nan=False, indent=2)
        file.write("\n")
    print(path)


if __name__ == "__main__":
    main()
