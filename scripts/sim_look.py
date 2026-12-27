#!/usr/bin/env python3
"""Photograph the rig for the simulator, from recorded rollouts that were measured before.

    scripts/sim_look.py --launch <id> [<id> ...]

makes ``runtime/agent/sim/look/look.npz`` (``dual_flexiv_control.real2sim.look``): the empty table
with the room behind it, and the wooden blocks' faces. Every simulated world on a GPU is drawn with
it from then on. Give launches whose static camera stands where it does now, with the blocks in
different places, and keep some others back: how like the rig the pictures are is only told by
rollouts the photographs were not made from. Each needs its start layout, which
``scripts/sim_fidelity.py`` finds. Make it anew when the camera, the table or the light changes.

``empty.png`` beside it shows the empty table, to look at before trusting it. The files stay under
the runtime folder: they are pictures of the room.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), *(str(REPO / "clients" / name / "src")
                 for name in ("dfc_skill_server", "dfc_policy_client", "dfc_agent"))]

SECONDS, EVERY_S, MOMENTS = 600., 12., 150      # of each video, and how many pictures in all


def one(launch: str, args) -> tuple:
    from dfc_skill_server import fidelity
    from dual_flexiv_control.real2sim import look, tower_world

    report = json.loads((args.reports / launch / "report.json").read_text())
    where = fidelity.find(args.datasets, args.runtime, launch)
    parameters, _ = fidelity._parameters(args.runtime, where)
    video = report["recording"]["video"]
    pictures = look.moments(video["path"], min(SECONDS, video["seconds"]), EVERY_S)
    real, streams, start = fidelity.read(where, parameters)
    first = fidelity.fidelity.look_times(real, fidelity.fidelity.segments(real))[0]
    depth, colour = fidelity.real_looks(streams, parameters, start, [first])[0][0].picture()
    camera = tower_world.bases(parameters)[parameters["side"]] @ np.array(parameters["T_base_camera"], dtype=float)
    return pictures, look.faces(parameters, camera, report["start"]["poses"], colour, depth), camera, parameters


def main(argv=None) -> int:
    import cv2

    from dual_flexiv_control.real2sim import fidelity_reports, look

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--launch", nargs="+", required=True)
    parser.add_argument("--runtime", type=Path, default=REPO / "runtime")
    parser.add_argument("--datasets", type=Path, default=REPO / "datasets")
    parser.add_argument("--reports", type=Path, help="the measured launches' folder (default: the runtime folder's)")
    parser.add_argument("--out", type=Path, help="default: where the simulator looks for it")
    args = parser.parse_args(argv)
    args.reports = args.reports or fidelity_reports.folder(args.runtime)
    out = args.out or args.runtime / look.LOOK
    with ThreadPoolExecutor(8) as pool:
        parts = list(pool.map(lambda launch: one(launch, args), args.launch))
    pictures = np.concatenate([part[0] for part in parts])
    pictures = pictures[::max(1, len(pictures) // MOMENTS)]
    found = [face for part in parts for face in part[1]]
    plate, table = look.empty_table(pictures)
    wood = look.reflectance({kind: look.choose(found, kind) for kind in look.FACES})
    out.parent.mkdir(parents=True, exist_ok=True)
    draft = out.with_suffix(".part.npz")
    np.savez_compressed(draft, plate=plate, table=table, camera=parts[-1][2], K=np.array(parts[-1][3]["K"], dtype=float),
                        launches=np.array(args.launch), **wood)
    draft.replace(out)
    cv2.imwrite(str(out.with_name("empty.png")), cv2.cvtColor(plate, cv2.COLOR_RGB2BGR))
    print(f"{out}: {len(pictures)} moments of {len(parts)} rollouts; faces: "
          + ", ".join(f"{len(faces)} {kind}" for kind, faces in wood.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
