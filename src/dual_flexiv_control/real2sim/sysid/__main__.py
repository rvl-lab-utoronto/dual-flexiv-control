"""Local DFC Jenga replay with optional live model-provider commands."""

import argparse
import json
from functools import partial
from pathlib import Path

from . import optimizers
from .core import normalize, study

ROOT = Path("outputs/real2sim/jenga")


def current():
    path = ROOT / "current.json"
    if not path.exists():
        raise ValueError(f"No {path}. Supply --snapshot or stage the DFC Jenga data first.")
    revision = json.loads(path.read_text())["revision"]
    return ROOT / "snapshots" / revision


def parser():
    from . import coding, competition

    p = argparse.ArgumentParser(prog="dfc sysid", description=__doc__)
    p.add_argument("--task", choices=("tower", "compliant", "force"),
                   help="Default compliant for model design, tower for fixed parameters")
    p.add_argument("--snapshot", type=Path, help="Directory with a frozen manifest.json")
    p.add_argument("--output", type=Path, default=Path("outputs/real2sim/sysid"))
    p.add_argument("--jobs", type=int, default=3, help="Concurrent tower replays (default 3)")
    p.add_argument("--wait-for-opus", type=Path, metavar="OUTBOX",
                   help="Arm compare or code once for a new request and its final rollout report")
    p.add_argument("--wait-s", type=int, help="Opus request and report timeout, default 3600 s")
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("describe", help="Print the training summary and agent proposal format")
    trial = commands.add_parser("trial", help="Run or retrieve one trial, starting from default values")
    trial.add_argument("--params", required=True, type=json.loads, help='JSON, e.g. {"friction_scale":0.9}')
    trial.add_argument("--reason", default="Manual trial")
    fit = commands.add_parser("fit", help="Local parameter optimization, no provider requests")
    fit.add_argument("--vary", nargs="+", help="Parameters to sweep (default all)")
    mode = fit.add_mutually_exclusive_group()
    mode.add_argument("--rounds", type=int, help="1–12 passes, halving step sizes")
    mode.add_argument("--optimizer", choices=list(optimizers.OPTIMIZERS))
    fit.add_argument("--budget", type=int, help="Calls including start, default 24 with --optimizer")
    fit.add_argument("--seed", type=int)
    competition.add_commands(commands)
    coding.add_commands(commands)
    agent = commands.add_parser("claude", help="Send aggregate training scores to Claude Code for proposals")
    agent.add_argument("--steps", type=int, default=1, help="1–20 requests, stop on duplicate")
    agent.add_argument("--budget-usd", type=float, default=0.50, help="CLI spend cap per request")
    agent.add_argument("--timeout-s", type=int, default=90)
    agent.add_argument("--model", help="Optional Claude Code model name")
    commands.add_parser("validate", help="Compare training winner and baseline on validation only")
    return p


def _fit(run, args):
    knobs = run.problem.knobs
    names = args.vary or list(knobs)
    if args.optimizer is None:
        if args.budget is not None or args.seed is not None:
            raise ValueError("specify --optimizer with --budget or --seed")
        return run.fit(names, 1 if args.rounds is None else args.rounds)
    if len(set(names)) != len(names) or not set(names) <= knobs.keys():
        raise ValueError("use distinct, known parameters")
    start = run.best["parameters"] if run.trials else normalize(knobs, {})

    def objective(values):
        row = run.trial({**start, **values}, f"Fit {', '.join(names)}", args.optimizer)
        return row["train"]["mae"]

    optimizers.search(args.optimizer, objective, {k: start[k] for k in names},
                      {k: knobs[k] for k in names}, seed=args.seed or 0,
                      budget=24 if args.budget is None else args.budget)
    return run.best


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if not 1 <= args.jobs <= 16:
        p.error("--jobs must be 1–16")
    if args.wait_s is not None and args.wait_for_opus is None:
        p.error("--wait-s requires --wait-for-opus")
    try:
        if args.wait_for_opus is not None:
            from .handoff import wait_for_opus
            if args.command not in ("compare", "code") or args.handoff is not None:
                p.error("--wait-for-opus requires compare or code without --handoff")
            args.snapshot = args.snapshot or current()
            args.handoff = wait_for_opus(args.wait_for_opus, args.runtime,
                                         3600 if args.wait_s is None else args.wait_s)
        if args.command in ("brief", "compare", "verify", "code", "code-verify"):
            from . import coding, competition

            args.task = args.task or "compliant"
            runner = coding if args.command in ("code", "code-verify") else competition
            report = runner.run(args, args.snapshot or current())
            print(json.dumps(report, allow_nan=False, indent=2))
            return int(report.get("complete") is False)
        args.task = args.task or "tower"
        if args.task == "tower":
            from .tower import Tower
            problem = Tower(args.snapshot or current(), args.jobs)
        elif args.task == "compliant":
            from .compliance import Compliant
            problem = Compliant(args.snapshot or current())
        else:
            from .force import Force
            problem = Force(args.snapshot or current())
        with study(problem, args.output / args.task) as run:
            if args.command == "describe":
                report = {"context": run.context(), "schema": run.proposal_schema()}
            elif args.command == "trial":
                report = {"trial": run.trial(args.params, args.reason)}
            elif args.command == "fit":
                report = {"best": _fit(run, args)}
            elif args.command == "claude":
                from .claude import propose
                if not 1 <= args.steps <= 20:
                    p.error("--steps must be 1–20")
                request = partial(propose, model=args.model, budget_usd=args.budget_usd,
                                  timeout_s=args.timeout_s)
                run.trial({}, "Unmodified reference", "baseline")
                report = {"proposals": []}
                for _ in range(args.steps):
                    count = len(run.trials)
                    row = run.ask(request)
                    report["proposals"].append(row)
                    if count == len(run.trials):
                        report["stopped"] = "duplicate"
                        break
                report["best"] = run.best
            else:
                report = run.validate()
            print(json.dumps({"folder": str(run.folder), "trials": len(run.trials), **report},
                             allow_nan=False, indent=2))
            return 0
    except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
