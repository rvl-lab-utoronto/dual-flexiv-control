#!/usr/bin/env python3
"""Measure the simulated table against recorded real rollouts, with no agent.

    scripts/sim_fidelity.py --launch <id> [<id> ...]      one report per launch under --out
    scripts/sim_fidelity.py --task jenga_tower_bimanual   every recorded real launch of a task
    scripts/sim_fidelity.py --check <id>                  is the measurement itself sound?

Each launch's commands are played to a simulated table that starts from the blocks of the
recording's first depth picture, and the result is compared with the recording span by span
(``dfc_skill_server.fidelity``). ``--check`` uses a launch's commands only: a simulated rollout
measured against the same simulation must come out the same in every span, and against a
simulation with the wrong friction it must not.

Run it while no rollout is in progress: each launch takes one core for about as long as the
rollout lasted, and ``--jobs`` of them run at once.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), *(str(REPO / "clients" / name / "src")
                 for name in ("dfc_skill_server", "dfc_policy_client", "dfc_agent"))]
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")   # one core a launch, however many run at once


def launches(runtime: Path, datasets: Path, task: str) -> list:
    """Every finished real launch of ``task`` in the ledger that has a recording, oldest first."""
    from dfc_skill_server.reflection_worker import _find_episode

    found = []
    for line in (runtime / "skill_runs" / "ledger.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("task") != task or row.get("dry_run") or not row.get("launch_id"):
            continue
        if _find_episode(datasets, row["launch_id"]) is not None:
            found.append(row["launch_id"])
    return list(dict.fromkeys(found))


def one(job: dict) -> dict:
    from dfc_skill_server import fidelity

    try:
        report = fidelity.measure(job["launch"], runtime=job["runtime"], datasets=job["datasets"], out=job["out"],
                                  rig=job["rig"], seconds=job["seconds"], sync=job["sync"],
                                  say=(lambda text: print(text, flush=True)) if job["loud"] else (lambda text: None))
        return {"launch": job["launch"], "lines": fidelity.lines(report)}
    except Exception as exc:  # noqa: BLE001 - one launch's fault is that launch's result
        return {"launch": job["launch"], "error": f"{type(exc).__name__}: {exc}"}


def check(args) -> int:
    """The measurement on rollouts whose answer is known."""
    from dual_flexiv_control import rig_interface
    from dual_flexiv_control.real2sim import fidelity as core
    from dfc_skill_server import fidelity

    where = fidelity.find(args.datasets, args.runtime, args.check)
    parameters, _ = fidelity._parameters(args.runtime, where)
    interface = rig_interface.load(args.rig, args.runtime)
    real, streams, start_ns = fidelity.read(where, parameters)
    if args.seconds:
        real = fidelity.head(real, round(args.seconds * fidelity.RATE_HZ))
    spans = core.segments(real)
    times = core.look_times(real, spans)
    looks, _ = fidelity.real_looks(streams, parameters, start_ns, times[:1])
    blocks, start = core.find_blocks(parameters, looks[0].heights)
    print(f"commands of {args.check[:8]}: {real.n / real.rate_hz:.0f} s, "
          f"{sum(span['kind'] == 'grasp' for span in spans)} grasps, {start['blocks']} blocks", flush=True)
    # The stand-in recording: the simulation as it is, left alone. Then the same commands again, measured
    # against it as a real recording would be, in the same world and in worlds that are wrong on purpose.
    truth = _replay((real, interface, parameters, blocks, times, None, ()))
    worlds = [("as it is", None), *((f"with {name} = {value:g}", {name: value}) for name, value in args.wrong)]
    with ProcessPoolExecutor(max_workers=len(worlds)) as pool:
        traces = list(pool.map(_replay, [(real, interface, parameters, blocks, times, physics, truth.looks)
                                         for _, physics in worlds]))
    ok = True
    for (name, physics), trace in zip(worlds, traces):
        s = core.compare(parameters, truth, trace, spans)["summary"]
        worst = max(arm["tool_apart_max_mm"] for arm in s["arm"].values())
        drift, apart = s["blocks_drifted"], s["table_apart_blocks"]
        print(f"against the simulation {name}: {s['grasps_same_outcome']} of {s['grasps']} grasps the same, "
              f"tool points apart at most {worst} mm, {drift['blocks']} blocks drifted (the furthest "
              f"{drift['furthest_mm']} mm), table apart at worst {apart['worst_after_a_span']} blocks", flush=True)
        same = (s["grasps_same_outcome"] == s["grasps"] and worst == 0 and drift["blocks"] == 0
                and not apart["worst_after_a_span"])
        if physics is None and not same:
            ok = False
            print("  FAILED: the same simulation twice must measure as identical")
        if physics is not None and same:
            ok = False
            print("  FAILED: a different world measured as identical")
    print("the measurement tells the same world from a different one" if ok else "the measurement is not sound")
    return 0 if ok else 1


def _replay(job):
    from dual_flexiv_control.real2sim import fidelity as core

    real, interface, parameters, blocks, times, physics, looks = job
    return core.replay(real, interface, parameters, blocks, times=times, looks=looks, physics=physics)


def _wrong(text: str):
    name, _, value = text.partition("=")
    return name.strip(), float(value)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--launch", nargs="+", default=[], help="launch ids to measure")
    parser.add_argument("--task", help="measure every recorded real launch of this task")
    parser.add_argument("--check", metavar="LAUNCH", help="check the measurement itself on this launch's commands")
    parser.add_argument("--wrong", type=_wrong, action="append", metavar="NAME=VALUE",
                        help="with --check: a physics value of the world to get wrong (repeatable; "
                             "default pad_friction=0.02, too little to hold a block, and wood_friction=0.02)")
    parser.add_argument("--seconds", type=float, help="only the first part of each rollout")
    parser.add_argument("--no-sync", action="store_true",
                        help="leave the simulated blocks where the simulation takes them from the first look on, "
                             "instead of putting them right at every look")
    parser.add_argument("--runtime", type=Path, default=REPO / "runtime")
    parser.add_argument("--datasets", type=Path, default=REPO / "datasets")
    parser.add_argument("--out", type=Path, default=REPO / "outputs" / "sim-fidelity")
    parser.add_argument("--rig", default="bimanual")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    if args.check:
        args.wrong = args.wrong or [("pad_friction", .02), ("wood_friction", .02)]
        return check(args)
    chosen = list(args.launch)
    if args.task:
        chosen += launches(args.runtime, args.datasets, args.task)
    if not chosen:
        parser.error("give --launch, --task or --check")
    jobs = [{"launch": launch, "runtime": args.runtime, "datasets": args.datasets, "out": args.out, "rig": args.rig,
             "seconds": args.seconds, "sync": not args.no_sync, "loud": len(chosen) == 1} for launch in dict.fromkeys(chosen)]
    failed = 0
    with ProcessPoolExecutor(max_workers=max(1, min(args.jobs, len(jobs)))) as pool:
        for result in pool.map(one, jobs):
            if "error" in result:
                failed += 1
                print(f"{result['launch'][:8]}  not measured: {result['error']}", flush=True)
            else:
                print("\n".join(result["lines"]), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
