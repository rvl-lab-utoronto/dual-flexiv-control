#!/usr/bin/env python
"""A design session: the agent edits a task's skills and a simulated test set answers every change.

No robot, no session and no simulated table wait on the agent. Each change it
saves is run with no agent on the task's settled layouts (the same ones every
time) and the agent is shown the result.

    scripts/sim_design.py --profile jenga_tower_bimanual --minutes 60
    scripts/sim_design.py --no-agent        # wait for an agent to attach by hand

The skills are the runtime's saved skills of the profile, and the agent is the
one the runtime's agent profile (or ``agent/auto-attach.yaml``) names. Its
instructions for a design session are ``<runtime>/agent/design/system_prompt.txt``.
"""

import argparse
import os
import signal
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "clients/dfc_skill_server/src"), str(REPO / "clients/dfc_policy_client/src")]
# Trials run in processes of their own, which find the packages the same way.
os.environ["PYTHONPATH"] = os.pathsep.join(sys.path[:3] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])


def main(argv=None) -> int:
    from dfc_skill_server import design_session

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--profile", default="jenga_tower_bimanual", help="launch profile of the skill library")
    parser.add_argument("--runtime", default=str(REPO / "outputs/sim-tower/runtime"),
                        help="whose saved skills are edited, and where the rig's calibration is read from")
    parser.add_argument("--rig", default="bimanual")
    parser.add_argument("--skills-dir", default=os.environ.get("DFC_SKILLS_DIR", str(Path.home() / "cap-skills/skills")),
                        help="the skill library checkout")
    parser.add_argument("--image", default=os.environ.get("DFC_SIM_IMAGE", "dfc-policy:sim-backend"),
                        help="sandbox worker image the programs run in")
    parser.add_argument("--seeds", type=int, default=100, help="seeds of the test set, from 0")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 8) * 5 // 6),
                        help="trials at once (each keeps about one core busy)")
    parser.add_argument("--folder", default=str(REPO / "outputs/sim-trials"),
                        help="where the layouts, the results and their history are kept")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--test", required=True, choices=("preliminary", "final"),
                        help="preliminary: exact depth and masks from the simulator, quick, says nothing about "
                             "the real rig; final: the rig's stereo depth and segmenter on the drawn pictures")
    parser.add_argument("--minutes", type=float, default=60., help="how long the session may last")
    parser.add_argument("--no-agent", action="store_true", help="start no agent; wait for one to attach")
    args = parser.parse_args(argv)

    def say(*words):
        print(time.strftime("%H:%M:%S"), *words, flush=True)

    stop = threading.Event()
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stop.set())
    report = design_session.serve(args.runtime, args.profile, image=args.image, folder=args.folder,
                                  seeds=args.seeds, jobs=args.jobs, rig=args.rig, skills_dir=args.skills_dir,
                                  device=args.device, test=args.test, minutes=args.minutes, agent=not args.no_agent, stop=stop,
                                  say=say)
    before, after = report["saved_before"], report["saved"]
    changed = sorted(name for name, meta in after.items()
                     if before.get(name, {}).get("revision") != meta["revision"])
    say(f"design session ended ({report.get('ended')}); skills changed: {', '.join(changed) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
