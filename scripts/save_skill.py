#!/usr/bin/env python3
"""Save a skill program from a file into a task's skill bank, as the next revision of that skill.

    scripts/save_skill.py jenga_tower_bimanual build outputs/sim-tower/drafts/skill/build.py \\
        --summary "Round 28 of the hand-written tower skill; 19 of 24 layouts in simulation (preliminary)."

The bank is the active agent profile's branch for the task, as the skill server
scopes it. A holding rollout offers the new revision after Refresh skills in
the Agent Manager; a rollout started later has it from the start.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
for folder in ("src", "clients/dfc_skill_server/src", "clients/dfc_policy_client/src"):
    sys.path.insert(0, str(ROOT / folder))

from dual_flexiv_control import skill_bank  # noqa: E402
from dfc_skill_server.designs import DesignStore  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("profile", help="task profile, such as jenga_tower_bimanual")
    parser.add_argument("name", help="the skill's name in the bank, such as build")
    parser.add_argument("file", type=Path, help="the program: a file with def run(robot)")
    parser.add_argument("--summary", required=True, help="what this revision is and how far it has been tested")
    parser.add_argument("--runtime", type=Path, default=Path(os.environ.get("DFC_RUNTIME_DIR") or ROOT / "runtime"))
    parser.add_argument("--server", default="http://127.0.0.1:28100", help="the skill server, for the task's scope")
    args = parser.parse_args(argv)
    try:
        scope, _running = skill_bank.server_scope(args.server, args.profile)
        with urlopen(args.server + "/status", timeout=5) as reply:
            native = set(json.loads(reply.read())["skills"])
        store = DesignStore(args.runtime.resolve() / "agent" / "designs", scope, native)
        latest = store.list().get(args.name, {}).get("revision")
        saved = store.save(args.name, source=args.file.read_text(encoding="utf-8"), summary=args.summary,
                           revision=latest)
    except (skill_bank.Refused, ValueError, OSError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    print(f"saved {args.profile}: {saved['name']} r{saved['revision']} ({saved['digest'][:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
