"""Offline policy development. These commands never start a robot episode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def sandbox(argv):
    from .refine import _read

    parser = argparse.ArgumentParser(prog="dfc sandbox")
    parser.add_argument("job", choices=["catalog", "check"])
    parser.add_argument("--skills", type=Path, required=True, help="candidate skills/ directory")
    parser.add_argument("--image", default="dfc-policy:local")
    parser.add_argument("--timeout-s", type=float, default=60)
    parser.add_argument("--program", type=Path, help="run(robot) Python source for check")
    parser.add_argument("--observation", type=Path, help="frozen observation NPZ for check")
    parser.add_argument("--parameters", type=Path, help="task parameters JSON for check")
    parser.add_argument("--calibration", type=Path, help="rig calibration JSON for check")
    parser.add_argument("--rig", default="bimanual")
    parser.add_argument("--task")
    parser.add_argument("--sides", nargs="+", choices=["left", "right"], default=["right"])
    parser.add_argument("--rows", type=int, default=1, help="number of rows to check")
    args = parser.parse_args(argv)
    try:
        from .sandbox import execute, offline, skill_files

        if args.job == "check":
            if not args.program or not args.observation:
                parser.error("check needs --program and --observation")
            result = execute(
                _read(args.program).decode(), _read(args.observation), skills=args.skills,
                rig=args.rig, task=args.task, sides=args.sides, rows=args.rows,
                parameters=json.loads(_read(args.parameters)) if args.parameters else {},
                calibration=json.loads(_read(args.calibration)) if args.calibration else None,
                image=args.image, timeout_s=args.timeout_s)
        else:
            result = offline(args.image, skill_files(args.skills), args.job, args.timeout_s)
            result["entries"] = sorted(result["entries"])
            result.pop("helpers", None)
        print(json.dumps(result, indent=2))
        return int(bool(result.get("problems")) or result.get("ok") is False)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


def main(argv=None) -> int:
    from . import episodes, refine
    from .real2sim.sysid import __main__ as sysid
    from .harbor import cli as harbor

    parser = argparse.ArgumentParser(prog="dfc", description=__doc__)
    tools = {"episodes": episodes.main, "sandbox": sandbox, "refine": refine.main, "sysid": sysid.main,
             "harbor": harbor.main}
    parser.add_argument("command", choices=tools)
    args = list(sys.argv[1:] if argv is None else argv)
    return tools[parser.parse_args(args[:1]).command](args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
