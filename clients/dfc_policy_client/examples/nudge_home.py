"""Ease to a slight offset from the task's home pose, hold, and ease back.

A first powered check for a rig: the arm starts at (or near) the task's home,
moves a few degrees on chosen joints along a smooth minimum-jerk path, holds,
returns home, and ends the run. It refuses to start if the arm is not already
close to home, so it can never turn into a large move::

    python nudge_home.py ~/dual-flexiv-control/runtime --offset 0.05 --joints 3,5

Peak joint velocity is ``1.875 * offset / move_s`` (0.03 rad/s with the defaults).
"""

import argparse
import logging
import time

import numpy as np

from dfc_policy_client import PolicyClient

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("runtime_dir", nargs="?")
parser.add_argument("--offset", type=float, default=0.05, help="offset on each chosen joint [rad]")
parser.add_argument("--joints", default="3,5", help="joint indices to offset, 0-based, comma-separated")
parser.add_argument("--move-s", type=float, default=3.0, help="time for each eased move [s]")
parser.add_argument("--hold-s", type=float, default=3.0, help="time held at the offset pose [s]")
parser.add_argument("--max-start-error", type=float, default=0.05,
                    help="refuse to move if any joint is further than this from home [rad]")
parser.add_argument("--max-offset", type=float, default=0.15, help="largest offset accepted [rad]")
parser.add_argument("--once", action="store_true", help="exit after the first run")
args = parser.parse_args()
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("nudge_home")

if not 0.0 < abs(args.offset) <= args.max_offset:
    parser.error(f"--offset must be within +/-{args.max_offset} rad and non-zero")
if args.move_s < 1.0:
    parser.error("--move-s must be at least 1 s")
joints = [int(j) for j in args.joints.split(",") if j.strip()]


def ease(u: float) -> float:
    """Minimum-jerk blend 0 -> 1: zero velocity and acceleration at both ends."""
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


client = PolicyClient(args.runtime_dir, name="nudge_home")
for episode in client.episodes():
    side = episode.sides[0]
    home = episode.home(side)
    start = episode.wait_q(side)  # measured; waits out the controller handover
    error = float(np.abs(start - home).max())
    if any(not 0 <= j < len(home) for j in joints):
        episode.done(success=False, note=f"joint index out of range for a {len(home)}-joint arm")
        break
    if error > args.max_start_error:
        note = f"arm is {error:.3f} rad from home (limit {args.max_start_error}); not moving"
        log.error(note)
        episode.done(success=False, note=note)
        if args.once:
            break
        continue
    offset_pose = home.copy()
    offset_pose[joints] += args.offset
    log.info("%s: start is %.4f rad from home; nudging joint(s) %s by %+.3f rad",
             side, error, joints, args.offset)

    rate = episode.rate()
    t0 = time.monotonic()
    worst = 0.0
    while episode.active:
        t = time.monotonic() - t0
        if t < args.move_s:  # measured start -> offset pose
            target = start + ease(t / args.move_s) * (offset_pose - start)
        elif t < args.move_s + args.hold_s:
            target = offset_pose
        elif t < 2.0 * args.move_s + args.hold_s:  # offset pose -> home
            target = offset_pose + ease((t - args.move_s - args.hold_s) / args.move_s) * (home - offset_pose)
        elif t < 2.0 * args.move_s + args.hold_s + 1.0:
            target = home  # settle
        else:
            break
        episode.command(q={side: target})
        worst = max(worst, float(np.abs(episode.q(side) - target).max()))
        rate.sleep()

    if episode.active:
        final = float(np.abs(episode.q(side) - home).max())
        note = f"largest tracking error {worst:.4f} rad; ended {final:.4f} rad from home"
        log.info(note)
        log.info("run ended: %s", episode.done(success=final < 0.02, note=note))
    log.info("targets rejected: %d, late: %d", episode.rejected, episode.late)
    if args.once:
        break
