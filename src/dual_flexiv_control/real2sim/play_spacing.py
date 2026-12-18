"""Recheck the frozen nominal push and its perturbations at reset's wider pitch."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import play_design as design
from . import scene

GAP_M = .002


def _run(job):
    config, model, choice, offset, scale = job
    size = config["block_size"]
    length, width, height = size
    layers, layer, slot = choice["layers"], choice["layer"], choice["slot"]
    coefficient = f"{layers - layer}:{slot}"
    friction = dict(model["by_slot"])
    friction[coefficient] *= scale
    pitch = width + GAP_M
    xml = scene.build_xml(config, layers, model["friction"], friction, gap_m=GAP_M)
    start = np.array([-length / 2 - .008, slot * pitch, (layer - .5) * height])
    start += np.asarray(offset) / 1000
    tip = design.stroke(start, -length / 2 + choice["travel_m"] + offset[0] / 1000)
    poses = scene.replay(xml, config, {"times": np.arange(len(tip)) / 100, "tip": tip})
    row = (layer - 1) * 3
    target_x = poses[:, row + slot + 1, 0]
    # Match validation.protrusion_mm: mean of both adjacent nominal right faces.
    right = poses[:, [row - 1, row + 5], 0].mean(axis=1) + width / 2
    return {"offset_mm": offset, "friction_scale": scale, "target_mu": friction[coefficient],
            "axial_displacement_mm": 1000 * (target_x[-1] - target_x[0]),
            "starting_surface_mm": 1000 * right[0], "final_surface_mm": 1000 * right[-1],
            **design._metrics(poses, layer, slot, size)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=design.DEFAULT)
    parser.add_argument("--output", required=True, type=Path, help="folder with frozen select.json")
    parser.add_argument("--jobs", type=int, default=4)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    path = args.output / "spacing.json"
    if path.exists() or path.resolve().is_relative_to(args.snapshot.resolve()):
        parser.error("choose a new output file outside the snapshot")
    selection = args.output / "select.json"
    frozen = json.loads(selection.read_text())
    original = frozen["identity"]
    manifest = args.snapshot / "manifest.json"
    if (design._hash(manifest) != original["manifest_sha256"]
            or design._hash(Path(scene.__file__)) != original["scene_sha256"]
            or design._hash(Path(design.__file__)) != original["script_sha256"]
            or scene.mujoco.__version__ != original["mujoco"]):
        parser.error("the fitted model or replay code changed")
    data = json.loads(manifest.read_text())
    choice = frozen["choice"]
    cases = [([0, 0, 0], 1.)]
    cases.extend((r["offset_mm"], r["friction_scale"]) for r in frozen["stress"]
                 if design._choice(r) == choice)
    compensated = {**choice, "travel_m": choice["travel_m"] + GAP_M}
    jobs = [(data["config"], data["model"], option, offset, scale)
            for option in (choice, compensated) for offset, scale in cases]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(_run, jobs))
    report = {
        "command": shlex.join([sys.executable, "-m", __spec__.name, *argv]),
        "identity": original, "spacing_sha256": design._hash(Path(__file__)),
        "selection_sha256": design._hash(selection), "gap_m": GAP_M,
        "pitch_m": data["config"]["block_size"][1] + GAP_M, "choice": choice,
        "aim_mm": frozen["aim_mm"], "max_neighbor_mm": frozen["max_neighbor_mm"],
        "nominal": rows[0], "stress": rows[1:len(cases)],
        "compensated": {"choice": compensated, "nominal": rows[len(cases)],
                        "stress": rows[len(cases) + 1:]},
        "limits": [
            "Synthetic full tower with a 2 mm wider nominal pitch. No held-out data used.",
            "Compensation adds exactly the gap to nominal travel at the selected slot.",
            "Nominal replay retains all fitted slot coefficients. Stress scales only target friction.",
            "Overhang uses nominal 50 mm widths as in validation, including the 0.3 mm solver seam.",
            "This evaluates prescribed motion through withdrawal only. No grasp or placement.",
        ],
    }
    with path.open("x") as file:
        json.dump(report, file, allow_nan=False, indent=2)
        file.write("\n")
    print(path)


if __name__ == "__main__":
    main()
