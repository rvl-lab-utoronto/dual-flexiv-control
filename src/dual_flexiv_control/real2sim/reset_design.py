"""Stress-test the reviewed reset planner's release geometry in a single MuJoCo scene.

Only use a reviewed DFC_SKILLS_DIR. This research script executes wood_reset_plan
locally, offers ideal observations and omits the approach, pickup and transfer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from . import scene

HEIGHT_M = .017
ADJACENT_HEIGHT_M = .034
SETTLE_S = .8
FINAL_S = 2.0
LIMIT_M = .009


def _parked(manifest, layers):
    """Keep unused free bodies on the table outside the tower's footprint."""
    model = manifest["model"]
    xml = scene.build_xml(manifest["config"], layers, model["friction"], model["by_slot"])
    root = ET.fromstring(xml)
    blocks = [b for b in root.findall("worldbody/body") if b.get("name").startswith("block_")]
    for i, block in enumerate(blocks):
        x, y = (-.39, -.21, .21, .39)[i % 4], -.30 + (i // 4) * .10
        block.set("pos", f"{x} {y} .015")
        block.set("euler", "0 0 0")
    return scene.Tower(ET.tostring(root, encoding="unicode"), manifest["config"])


def _observe(sim, placed, layers):
    """Exact slot poses with identity tracking, plus one replenished ideal supply block."""
    highest = max((layer for layer, _ in placed), default=0)
    slots = {(k, s): None for k in range(1, highest + 2) for s in (-1, 0, 1)}
    for key, target in placed.items():
        joint = sim.data.body(scene.block_name(*key)).id
        q = sim.data.joint(sim.model.body_jntadr[joint]).qpos
        center = q[:3].copy()
        w, x, y, z = q[3:]
        yaw = float(np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)))
        slots[key] = {"center": center, "yaw": yaw, "face": "flat", "clear": key[0] == highest,
                      "overhang_m": float(center[0] - target["center"][0]) if key[0] % 2 == 0 else 0.}
    supply = {"center": np.array([.30, .0, .015]), "yaw": 0., "clear": True, "face": "flat"}
    return {"center": np.zeros(3), "yaw": 0., "slots": slots, "layers": highest,
            "blocks": [supply] if len(placed) < layers * 3 else []}


def _release(sim, target, dx_mm, dy_mm, yaw_deg, height_m=HEIGHT_M):
    """Relocate only the newly arriving block. Reject overlap before integrating."""
    body = sim.model.body(scene.block_name(target["layer"], target["slot"]))
    joint = sim.data.joint(sim.model.body_jntadr[body.id])
    joint.qpos[:3] = target["center"] + np.array([dx_mm / 1000, dy_mm / 1000, height_m])
    yaw = target["yaw"] + np.deg2rad(yaw_deg)
    joint.qpos[3:] = [np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
    joint.qvel[:] = 0
    mujoco.mj_forward(sim.model, sim.data)
    depth = max((-c.dist for c in sim.data.contact if body.id in sim.model.geom_bodyid[c.geom]),
                default=0.)
    return float(max(depth, 0.) * 1000)


def _advance(sim, seconds):
    mujoco.mj_step(sim.model, sim.data, nstep=round(seconds / sim.dt))
    if any(w.number for w in sim.data.warning) or not np.isfinite(sim.data.qpos).all():
        raise RuntimeError("unstable integration")


def _errors(observed, placed):
    return {key: float(np.linalg.norm(observed["slots"][key]["center"] - target["center"]))
            for key, target in placed.items()}


def trial(manifest, planner, layers, xy_mm, yaw_deg, seed,
          adjacent_height_m=ADJACENT_HEIGHT_M, offset_mm=0.):
    if not 1 <= layers <= 7:
        raise ValueError("expected 1–7 layers")
    rng = np.random.default_rng(seed)
    sim = _parked(manifest, layers)
    size = manifest["config"]["block_size"]
    placed, events = {}, []
    while True:
        obs = _observe(sim, placed, layers)
        plan = planner(obs, size, layers)
        status = plan["status"]
        if status != "place":
            break
        target = plan["target"]
        key = (target["layer"], target["slot"])
        if key in placed or not (1 <= key[0] <= layers and key[1] in (-1, 0, 1)):
            raise ValueError("planner selected invalid or occupied slot")
        dx, dy = rng.uniform(-xy_mm, xy_mm, 2)
        yaw = rng.uniform(-yaw_deg, yaw_deg)
        height = adjacent_height_m if target.get("adjacent") else HEIGHT_M
        if target.get("adjacent"):
            axis = np.array([1., 0.]) if key[0] % 2 else np.array([0., 1.])
            dx, dy = (dx, dy) + axis * offset_mm * key[1]
        overlap = _release(sim, target, dx, dy, yaw, height)
        event = {"layer": key[0], "slot": key[1], "target_m": target["center"].tolist(),
                 "yaw_rad": target["yaw"], "offset_mm": [dx, dy], "yaw_error_deg": yaw,
                 "release_height_m": height, "adjacent": target.get("adjacent", False),
                 "initial_overlap_mm": overlap, "release_s": float(sim.data.time)}
        events.append(event)
        if overlap > .001:
            status = "initial_overlap"
            break
        _advance(sim, SETTLE_S)
        placed[key] = target
        after = _observe(sim, placed, layers)
        errors = _errors(after, placed)
        shifts = [np.linalg.norm(after["slots"][k]["center"] - obs["slots"][k]["center"])
                  for k in placed if k != key]
        event.update(new_error_mm=1000 * errors[key], max_prior_shift_mm=1000 * max(shifts, default=0.),
                     max_error_mm=1000 * max(errors.values()))
        if max(errors.values()) >= LIMIT_M:
            status = "seat_error"
            break
    if status == "built":
        _advance(sim, FINAL_S)
        if len(placed) != 3 * layers:
            raise ValueError("planner declared an incomplete tower built")
    errors = _errors(_observe(sim, placed, layers), placed)
    max_error = max(errors.values(), default=0.)
    return {"seed": seed, "status": status, "releases": len(placed), "events": events,
            "max_final_error_mm": 1000 * max_error,
            "passed": status == "built" and max_error < LIMIT_M}


def _worker(job):
    from ..policy.code import SkillLibrary

    manifest, sources, layers, xy, yaw, seed, height, offset = job
    skills = SkillLibrary(load=False)
    for name, text in sources.items():
        skills.add_source(text, name)
    return trial(manifest, skills.wood_reset_plan, layers, xy, yaw, seed, height, offset)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path,
                        default=Path("outputs/real2sim/jenga/snapshots/f2e288b8a28d1aec"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--adjacent-height-mm", type=float, default=ADJACENT_HEIGHT_M * 1000)
    parser.add_argument("--outward-mm", type=float, default=0.,
                        help="Counterfactual outward bias on adjacent side placements")
    parser.add_argument("--layers", type=int, choices=range(1, 8), default=7)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if not os.environ.get("DFC_SKILLS_DIR") or args.seeds < 1:
        parser.error("set DFC_SKILLS_DIR to reviewed skill files and use positive seed count")
    directory = Path(os.environ["DFC_SKILLS_DIR"]).resolve()
    sources = {name: (directory / name).read_text() for name in ("wood_policy.py", "wood_reset.py")}
    snapshot = args.snapshot.resolve()
    path = args.output.resolve() / "reset.json"
    if path.exists() or path.is_relative_to(snapshot) or path.is_relative_to(directory):
        parser.error("choose a new experiment path outside the snapshot and skill directory")
    raw = (snapshot / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    report = {
        "command": shlex.join([f"DFC_SKILLS_DIR={directory}", sys.executable,
                               "-m", __spec__.name, *argv]),
        "snapshot": snapshot.name, "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scene_sha256": hashlib.sha256(Path(scene.__file__).read_bytes()).hexdigest(),
        "source_sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()},
        "mujoco": mujoco.__version__, "layers": args.layers,
        "release_height_m": HEIGHT_M, "adjacent_height_mm": args.adjacent_height_mm,
        "outward_mm": args.outward_mm, "settle_s": SETTLE_S, "final_hold_s": FINAL_S,
        "max_center_error_m": LIMIT_M, "groups": [],
        "limitations": [
            "Exploratory release-only simulation. The fitted model was validated on pushes.",
            "No arm, grip, transfer, perception or pile interactions. Supply and slot poses are ideal.",
            "Independent uniform x, y and yaw offsets are stress inputs, not measured error rates.",
            "An overlapping start is geometrically infeasible. It is not a simulated fall.",
            "Every prior block remains dynamic. Check all centers after each release and final hold.",
        ],
    }
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for xy, yaw in [(0., 0.), (.1, .05), (.25, .1), (.5, .25), (1., .5)]:
            jobs = [(manifest, sources, args.layers, xy, yaw, seed,
                     args.adjacent_height_mm / 1000, args.outward_mm)
                    for seed in range(args.seeds if xy else 1)]
            results = list(pool.map(_worker, jobs))
            group = {"xy_bound_mm": xy, "yaw_bound_deg": yaw, "n": len(results),
                     "passes": sum(r["passed"] for r in results),
                     "statuses": dict(Counter(r["status"] for r in results)), "runs": results}
            print(xy, yaw, group["passes"], "/", group["n"], group["statuses"], flush=True)
            report["groups"].append(group)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
