"""Run offline from the DFC checkout with python -m dual_flexiv_control.real2sim."""

import argparse
import fcntl
import json
from pathlib import Path

import yaml

from . import experiments, pipeline, validation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("update", "test", "replay"))
    parser.add_argument("--datasets", type=Path, default=Path("datasets/dfc"))
    parser.add_argument("--config", type=Path, default=pipeline.HERE.parent / "conf/real2sim_jenga.yaml")
    parser.add_argument(
        "--calibration", type=Path, default=Path("runtime/calibrations/static_stereo.json")
    )
    parser.add_argument("--engine", type=Path, default=Path("outputs/real2sim/upstream/AutoSim"))
    parser.add_argument("--output", type=Path, default=Path("outputs/real2sim/jenga"))
    parser.add_argument(
        "--program", type=Path, help="also evaluate a trusted AutoSim candidate on update"
    )
    parser.add_argument("--note", default="", help="record the candidate hypothesis")
    parser.add_argument("--split", choices=("train", "val"), default="val", help="physics replay split")
    parser.add_argument("--jobs", type=int, default=2, help="concurrent CPU physics replays")
    args = parser.parse_args(argv)
    if args.program and args.command != "update":
        parser.error("--program is for update only")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".update.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.command != "replay":
            experiments.check_engine(args.engine)
        if args.command == "update":
            config = yaml.safe_load(args.config.read_text())
            snapshot = pipeline.stage(args.datasets, root, config, args.calibration)
            summary = experiments.select(args.engine, snapshot, args.datasets, args.program, args.note)
            if not summary["results"][-1]["ok"]:
                parser.error(summary["results"][-1]["error"])
            print(json.dumps(summary, indent=2))
        else:
            current = json.loads((root / "current.json").read_text())
            snapshot = root / "snapshots" / current["revision"]
            if args.command == "replay":
                result = validation.replay_split(snapshot, args.split, args.jobs)
            else:
                result = validation.held_out(
                    args.engine, snapshot, args.datasets, current["winner"], args.jobs
                )
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
