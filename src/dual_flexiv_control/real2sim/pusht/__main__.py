"""Offline Jeju Push T real-to-sim. Run from the DFC checkout."""

import argparse
import fcntl
import importlib
import json
import tempfile
from pathlib import Path

import yaml

from ..pipeline import save_json
from . import benchmark, policy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/real2sim/pusht"))
    sub = parser.add_subparsers(dest="command", required=True)
    update = sub.add_parser("update", help="fit and select on validation")
    update.add_argument("--datasets", type=Path, default=Path("datasets/jeju_pusht"))
    update.add_argument(
        "--config", type=Path, default=benchmark.HERE.parents[1] / "conf/real2sim_pusht.yaml"
    )
    update.add_argument("--jobs", type=int, default=6)
    replay = sub.add_parser("replay", help="save camera and simulated trajectories")
    replay.add_argument("--split", choices=["train", "val"], default="val")
    sub.add_parser("test", help="score the frozen model on held-out datasets")
    run = sub.add_parser(
        "evaluate", help="run a local policy factory once per selected hardware reset"
    )
    run.add_argument("factory", help="trusted Python module:factory")
    run.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    run.add_argument("--dataset", help="one hardware dataset name")
    run.add_argument("--conditions", nargs="+", help="filter source conditions")
    run.add_argument("--positions", nargs="+", type=int, help="filter source positions")
    run.add_argument(
        "--variants", nargs="+", help="paired visual conditions applied to each selected start"
    )
    run.add_argument("--steps", type=int, default=300)
    run.add_argument("--mode", choices=["tip", "qpos", "qvel"], default="tip")
    run.add_argument("--rgb", action="store_true")
    placement = run.add_mutually_exclusive_group()
    placement.add_argument(
        "--iou-threshold", type=float, help="override the minimum T IoU on a return frame"
    )
    placement.add_argument(
        "--threshold", type=float, help="equivalent placement override in target coverage units"
    )
    run.add_argument(
        "--min-eef-y-m", type=float, help="override the left return boundary in robot-base metres"
    )
    args = parser.parse_args(argv)
    root = args.output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    if args.command == "update":
        if args.jobs < 1:
            parser.error("--jobs must be positive")
        config = yaml.safe_load(args.config.read_text())
        with (root / ".update.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            report = benchmark.update(root, args.datasets, config, args.jobs)
    elif args.command == "evaluate":
        module, sep, name = args.factory.partition(":")
        if not sep:
            parser.error("expected module:factory")
        factory = getattr(importlib.import_module(module), name)
        manifest = benchmark.current(root)
        parent = root / "policies" / manifest["revision"]
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            report = policy.evaluate(
                manifest,
                factory,
                split=args.split,
                conditions=args.conditions,
                positions=args.positions,
                steps=args.steps,
                mode=args.mode,
                rgb=args.rgb,
                dataset=args.dataset,
                threshold=args.threshold,
                iou_threshold=args.iou_threshold,
                min_eef_y_m=args.min_eef_y_m,
                variants=args.variants,
                save=Path(tmp),
            )
            report["factory"] = args.factory
            target = parent / ("evaluation_" + Path(tmp).name)
            save_json(Path(tmp) / "report.json", report)
            Path(tmp).rename(target)
            report.pop("trials")
            report["file"] = str(target / "report.json")
    else:
        report = benchmark.replay(root, "test" if args.command == "test" else args.split)
        report.pop("episodes")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
