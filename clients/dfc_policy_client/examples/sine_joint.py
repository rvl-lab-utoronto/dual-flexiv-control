"""Swing one joint around its start position: the smallest closed-loop program.

Reads the measured joint positions once at the start of each run, then streams
a slow sine on one joint. Amplitude and period keep the peak joint velocity at
``amplitude * 2*pi / period`` (0.1 rad/s with the defaults)::

    python sine_joint.py ~/dual-flexiv-control/runtime --joint 5
"""

import argparse
import logging
import math
import time

from dfc_policy_client import PolicyClient

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("runtime_dir", nargs="?")
parser.add_argument("--joint", type=int, default=5, help="joint index, 0-based")
parser.add_argument("--amplitude", type=float, default=0.08, help="[rad]")
parser.add_argument("--period", type=float, default=5.0, help="[s]")
args = parser.parse_args()
logging.basicConfig(level=logging.INFO, format="%(message)s")

client = PolicyClient(args.runtime_dir, name="sine_joint")
for episode in client.episodes():
    side = episode.sides[0]
    start = episode.wait_q(side)  # measured; waits out the controller handover
    rate = episode.rate()
    t0 = time.monotonic()
    while episode.active:
        target = start.copy()
        phase = 2.0 * math.pi * (time.monotonic() - t0) / args.period
        target[args.joint] += args.amplitude * math.sin(phase)
        episode.command(q={side: target})
        rate.sleep()
