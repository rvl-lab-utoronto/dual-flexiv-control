#!/usr/bin/env python3
"""Serve the simulated table the Agent Manager's Sim tab shows.

    .venv/bin/python scripts/sim_studio.py --port 8506

Writes the table for one task from the rig calibration, then hands over to the
RoboSimStudio world server (``clients/dfc_sim_world``) with the two commands
behind its buttons:

- **Randomize scene** samples the task's environment generator, the one the sim
  agent grows from real rollouts, read from the live runtime;
- **Simulate rollout** runs the saved skills with no agent on the scene as it
  stands (``scripts/sim_tower.py --world``), in a private session under ``--root``.

Nothing here connects to an arm, a gripper or a camera, and the live runtime
directory is only read.
"""

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=REPO / "outputs/sim-studio")
    parser.add_argument("--live", type=Path, default=REPO / "runtime", help="runtime directory to read, never written")
    parser.add_argument("--port", type=int, default=8506, help="where the page is served")
    parser.add_argument("--skill-port", type=int, default=28120, help="the private skill server of a rollout")
    parser.add_argument("--task", default="jenga_tower_bimanual")
    parser.add_argument("--profile", default="jenga_tower_bimanual", help="launch profile of the skill library")
    parser.add_argument("--skills", default="", help="comma-separated skills a rollout runs; every offered one if empty")
    parser.add_argument("--minutes", type=float, default=15., help="time limit of a rollout")
    args = parser.parse_args()

    from dual_flexiv_control.real2sim import layouts, tower_world

    root, live = args.root.resolve(), args.live.resolve()
    folder = root / "world"
    folder.mkdir(parents=True, exist_ok=True)
    if tower_world.link().server(folder) is not None:
        raise SystemExit(f"a simulated table is already being served from {folder}")
    parameters = tower_world.rig_parameters(live)
    saved = layouts.Store(live).generator(args.task)
    if saved is None:
        blocks, seed = tower_world.pile(parameters, 0), 0
    else:
        from dual_flexiv_control.real2sim.sysid import codebox

        image = codebox.resolve_image(os.environ.get("DFC_AGENT_IMAGE", "dfc-policy:agent"))
        enabled = [axis["name"] for axis in saved["axes"] if axis.get("enabled", True)]
        blocks, seed = layouts.run_generator(image, saved["source"], layouts.scene_facts(parameters), 0, enabled), 0
    spec = tower_world.world_spec(parameters, blocks, tower_world.rig_arms(), seed=seed, task=args.task)
    (folder / "world.json").write_text(json.dumps(spec))
    for stale in ("state.f64", "depth.f32", "blocks.jsonl", "joints.f64", "frame.f64", "left.u8", "right.u8"):
        (folder / stale).unlink(missing_ok=True)
    tower_world.open_state({**spec, "dir": folder}, create=True)

    rig = sys.executable
    # The page's commands run under the rig's interpreter, not the simulator's.
    randomize = ["env", f"PYTHONPATH={REPO / 'src'}", rig, "-m", "dual_flexiv_control.real2sim.layouts",
                 "--runtime", live, "--task", args.task, "--seed", "{seed}"]
    rollout = [rig, REPO / "scripts/sim_tower.py", "--root", root, "--world", folder, "--live", live, "--scripted",
               "--fresh-skills", "--task", args.task, "--profile", args.profile, "--port", args.skill_port,
               "--minutes", args.minutes, *(["--skills", args.skills] if args.skills else [])]
    command = [str(tower_world.sim_python()), "-m", "dfc_sim_world.server", "--world", str(folder),
               "--port", str(args.port), "--title", f"Simulated table · {args.task}",
               "--randomize", shlex.join(map(str, randomize)), "--rollout", shlex.join(map(str, rollout))]
    os.chdir(REPO)
    os.execve(command[0], command, tower_world.sim_env())


if __name__ == "__main__":
    main()
