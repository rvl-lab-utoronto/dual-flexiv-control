"""Hold every commanded arm at the task's home pose until the run ends.

Start it any time; it waits for an eval run with the ``stream`` policy::

    python hold_home.py ~/dual-flexiv-control/runtime
"""

import logging
import sys

from dfc_policy_client import PolicyClient

logging.basicConfig(level=logging.INFO, format="%(message)s")

client = PolicyClient(sys.argv[1] if len(sys.argv) > 1 else None, name="hold_home")
for episode in client.episodes():
    rate = episode.rate()
    while episode.active:
        episode.command(q={side: episode.home(side) for side in episode.sides})
        rate.sleep()
