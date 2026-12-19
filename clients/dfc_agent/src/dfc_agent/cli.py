"""``dfc-agent "<task>"``: have a model write and revise a program for the task."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dfc-agent", description=__doc__,
                                epilog="To answer a running skill's decisions, see dfc-agent attach --help.")
    p.add_argument("task", help="what the robot should do, in plain language")
    p.add_argument("--runtime-dir", default="~/dual-flexiv-control/runtime",
                   help="the running session's runtime directory")
    p.add_argument("--rig", default="right_wrist", help="rig config name (conf/rig/<name>.yaml)")
    p.add_argument("--sides", nargs="+", default=["right"], help="arms the program drives")
    p.add_argument("--task", dest="eval_task", default="default",
                   help="the task you will start the eval with (conf/task/<name>.yaml): its "
                        "home pose is where every run starts the arm")
    p.add_argument("--cameras", nargs="*", default=["cam/static/left", "cam/static/right"],
                   help="camera streams shown to the model and to programs")
    p.add_argument("--parameters", help="calibration JSON, given to programs as robot.parameters")
    p.add_argument("--example", action="append", default=[],
                   help="a program to show the model for reference: a built-in name or a .py "
                        "path (repeatable)")
    p.add_argument("--skills", help="skill library directory programs see as `skills` "
                                    "(default: ~/cijntje-skills/skills or DFC_SKILLS_DIR)")
    p.add_argument("--rate-hz", type=float, default=100.0, help="rows per second")
    p.add_argument("--max-joint-vel", type=float, default=1.0,
                   help="joint speed the offline check allows [rad/s]")
    p.add_argument("--max-seconds", type=float, default=120.0,
                   help="longest motion a single program may command")
    p.add_argument("--max-runs", type=int, default=5, help="runs on the robot per session")
    p.add_argument("--max-repairs", type=int, default=3,
                   help="consecutive offline-check failures before giving up")
    p.add_argument("--check-only", action="store_true",
                   help="stop after a program passes the offline check; never wait for a run")
    p.add_argument("--sam3-url", default="http://127.0.0.1:28091")
    p.add_argument("--stereo-url", default="http://127.0.0.1:28092")
    p.add_argument("--stereo-fast-url", default="http://127.0.0.1:28093")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--no-fallback", action="store_true",
                   help="do not re-run a declined request on another model")
    p.add_argument("--out", default="~/dfc-agent/sessions", help="where sessions are saved")
    p.add_argument("--runner", choices=["direct", "server"], default="direct",
                   help="run checked programs as this process's own stream client (start a "
                        "'stream' run in the dashboard). 'server' is retired: the program server "
                        "was replaced by the skill server, which runs only committed skills")
    p.add_argument("--program-server", default=None, help=argparse.SUPPRESS)
    return p


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "attach":
        from .attach import main as attach_main

        return attach_main(argv[1:])
    args = _parser().parse_args(argv)
    from dfc_policy_client import PolicyClient, Streams
    from dfc_policy_client.instructions import read_prompt

    from .loop import Agent
    from .model import ClaudeModel, ModelError
    from .rig import Rig, StaleObservation

    parameters = {}
    if args.parameters:
        parameters = json.loads(Path(args.parameters).expanduser().read_text())
        if not isinstance(parameters, dict):
            sys.exit("--parameters must be a JSON object")
    examples = {}
    if args.example:
        from dual_flexiv_control.policy.code import resolve_program

        for spec in args.example:
            path = resolve_program(spec)
            examples[path.name] = path.read_text()

    runtime_dir = str(Path(args.runtime_dir).expanduser())
    try:
        system = read_prompt(Path(runtime_dir) / "agent")
    except ValueError as exc:
        print(f"[dfc-agent] stopped: {exc}", file=sys.stderr)
        return 2
    rig = Rig.from_config(
        args.rig, args.sides, task=args.eval_task, cameras=args.cameras, rate_hz=args.rate_hz, parameters=parameters,
        max_joint_vel=args.max_joint_vel, sam3_url=args.sam3_url, stereo_url=args.stereo_url,
        stereo_fast_url=args.stereo_fast_url, skills=args.skills,
    )
    client = PolicyClient(runtime_dir, name="dfc_agent")
    runner = None
    if args.runner == "server" and not args.check_only:
        print("[dfc-agent] --runner server is retired: the program server was replaced by the "
              "skill server (127.0.0.1:28100), which runs only skills committed to cijntje-skills. "
              "Use --runner direct (the default) and start a 'stream' run in the dashboard.",
              file=sys.stderr)
        return 2

    def next_episode():
        try:
            return client.wait_for_episode()
        except KeyboardInterrupt:
            return None

    try:
        model = ClaudeModel(args.model, effort=args.effort, fallback=not args.no_fallback)
        agent = Agent(
            model, rig, system_prompt=system, open_streams=lambda: Streams.open(runtime_dir), next_episode=next_episode,
            out_dir=args.out, max_runs=args.max_runs, max_repairs=args.max_repairs,
            max_seconds=args.max_seconds, examples=examples, check_only=args.check_only,
            runner=runner,
        )
        outcome = agent.run(args.task)
    except (ModelError, StaleObservation) as exc:
        print(f"[dfc-agent] stopped: {exc}", file=sys.stderr)
        return 2
    print(f"[dfc-agent] {outcome.status}: {outcome.note}")
    print(f"[dfc-agent] {outcome.runs} run(s); session saved in {outcome.session_dir}")
    return 0 if outcome.status in ("success", "checked") else 1


if __name__ == "__main__":
    raise SystemExit(main())
