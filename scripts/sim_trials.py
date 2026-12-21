#!/usr/bin/env python3
"""Try a saved skill on many simulated tables at once, each faster than the clock.

    scripts/sim_trials.py --skill build --seeds 100
    scripts/sim_trials.py --skill build --from some/folder --seeds 20 --jobs 20

Every seed is one knocked-over tower, settled once and kept, so the set is the
same each time. A trial runs the skill's programs in the sandbox worker against
its own table on simulated time (``dfc_skill_server.sim_trials``) and passes
when the task's tower stands at the end. Prints the passing count and how much
simulated time went by per second of waiting; ``summary.json`` in the output
folder holds every trial.

``--from`` reads the skills from a folder (``<name>.py``, or ``<name>.json``
for a list of steps) instead of the task's saved skills. No session, arm,
dashboard or agent is involved, and nothing is saved to the skill store.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "clients/dfc_skill_server/src"), str(REPO / "clients/dfc_policy_client/src")]
# Trials run in processes of their own, which find the packages the same way.
os.environ["PYTHONPATH"] = os.pathsep.join(sys.path[:3] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])


def main(argv=None) -> int:
    from dfc_skill_server import sim_trials

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--skill", required=True, help="the saved skill or sequence to try")
    parser.add_argument("--profile", default="jenga_tower_bimanual", help="launch profile of the skill library")
    parser.add_argument("--runtime", default=str(REPO / "outputs/sim-tower/runtime"),
                        help="where the rig's calibration and the task's saved skills are read from")
    parser.add_argument("--rig", default="bimanual")
    parser.add_argument("--skills-dir", default=os.environ.get("DFC_SKILLS_DIR"), help="the skill library checkout")
    parser.add_argument("--image", default=os.environ.get("DFC_SIM_IMAGE", "dfc-policy:sim-backend"),
                        help="sandbox worker image the programs run in")
    parser.add_argument("--from", dest="folder", help="read the skills from this folder instead of the saved ones")
    parser.add_argument("--seeds", default="100", help="how many seeds from 0, or a list such as 14,15,16")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 8) * 5 // 6),
                        help="trials at once (each keeps about one core busy; past the physical cores "
                             "each runs slower but the set still finishes sooner)")
    parser.add_argument("--out", help="output folder (default outputs/sim-trials/<time>)")
    parser.add_argument("--piles", default=str(REPO / "outputs/sim-trials/piles"), help="where settled layouts are kept")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"),
                        help="physics engine: cpu runs a table per core; cuda is the Sim tab's engine, "
                             "where tables at once are together no faster than one")
    parser.add_argument("--sam3-url", default="http://127.0.0.1:28091", help="the rig's SAM3 server, for robot.tools.sam3")
    parser.add_argument("--sam3", choices=("server", "exact"), default="server",
                        help="exact: answer robot.tools.sam3 from the simulator's own block poses, for development; "
                             "a result with it says nothing about the real segmenter")
    parser.add_argument("--depth", choices=("exact", "stereo"), default="exact",
                        help="the static camera's depth: exact, the simulator's own (for development), or stereo, "
                             "made from the drawn pair by the rig's stereo model as on the rig")
    parser.add_argument("--stereo-url", default="http://127.0.0.1:28092")
    parser.add_argument("--stereo-fast-url", default="http://127.0.0.1:28093")
    parser.add_argument("--minutes", type=float, default=sim_trials.ROWS / 6000,
                        help="simulated minutes one program may run")
    args = parser.parse_args(argv)

    seeds = ([int(s) for s in args.seeds.split(",")] if "," in args.seeds else list(range(int(args.seeds))))
    out = Path(args.out or REPO / "outputs/sim-trials" / time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)

    def say(*words):
        print(time.strftime("%H:%M:%S"), *words, flush=True)

    definitions = sim_trials.folder_definitions(args.folder) if args.folder else None
    setup = sim_trials.setup(args.runtime, args.profile, args.skill, image=args.image, rig=args.rig,
                             skills_dir=args.skills_dir, definitions=definitions)
    setup.rows = int(round(args.minutes * 60 * setup.job["rate_hz"]))
    setup.device = args.device
    setup.tools = {"sam3_url": args.sam3_url, "foundationstereo_url": args.stereo_url,
                   "foundationstereo_fast_url": args.stereo_fast_url, "sam3": args.sam3, "depth": args.depth}
    say(f"{args.skill}:", " -> ".join(f"{p['name']} r{p['revision']}" for p in setup.programs),
        f"| rig {setup.identity['rig']} interface {setup.identity['interface'][:12]}")
    layouts = sim_trials.piles(setup.job["parameters"], seeds, args.piles, jobs=args.jobs, device=args.device, say=say)
    layouts = {seed: blocks for seed, blocks in layouts.items() if blocks is not None}
    say(f"{len(layouts)} of {len(seeds)} seeds have a layout; {min(args.jobs, len(layouts))} trials at once")

    def report(result):
        speed = result["seconds"] / result["wall_s"] if result.get("seconds") else 0.
        layers = (result.get("score") or {}).get("per_layer")
        say(f"seed {result['seed']}: {'PASS' if result['passed'] else 'fail'} layers {layers} "
            f"{result.get('seconds', 0):.0f} s simulated in {result['wall_s']:.0f} s ({speed:.1f}x)"
            + (f" | {result['ended'][:160]}" if result.get("ended") else ""))

    summary = sim_trials.run(setup, layouts, jobs=min(args.jobs, max(1, len(layouts))), logs=out / "logs", on_result=report)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    say(f"{summary['passed']} of {summary['trials']} passed | {summary['simulated_s']:.0f} s simulated in "
        f"{summary['wall_s']:.0f} s: {summary['times_real_time']}x real time in all, "
        f"{summary['per_table_times_real_time']}x per table | {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
