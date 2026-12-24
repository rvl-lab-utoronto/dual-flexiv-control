#!/usr/bin/env python3
"""Measure the simulated table against recorded real rollouts, with no agent.

    scripts/sim_fidelity.py --blocks 9 --launch <id> [<id> ...]      one report per launch
    scripts/sim_fidelity.py --blocks 9 --task jenga_tower_bimanual   every recorded real launch of a task
    scripts/sim_fidelity.py --blocks 9 --check <id>                  is the measurement itself sound?
    scripts/sim_fidelity.py --blocks 9 --check-start 8               is the start reconstruction?

Each launch's commands are played to a simulated table that starts from the blocks made out in
the recording's last picture before an arm moves, and the result is compared with the recording
span by span (``dfc_skill_server.fidelity``). ``--blocks`` is how many blocks the task has: one
the start picture does not show is missing from the simulation. From there the simulation is left
to itself, so its errors add up over the rollout; ``--resets`` puts its blocks back where the
recording has them at every look, to judge each span on its own. ``--check`` uses a launch's
commands only: a simulated rollout measured against the same simulation must come out the same in
every span, and against a simulation with the wrong friction it must not. ``--check-start`` has
the simulator make heaps, where every block's pose is known, and counts the blocks the
reconstruction places where they are.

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

from dual_flexiv_control.real2sim import fidelity_reports  # noqa: E402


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


def frame_line(scored: dict) -> str:
    return f"objects overlap the video's: mean IoU {scored['mean']}, lowest {scored['min']} over {scored['frames']} frames"


def one(job: dict) -> dict:
    from dfc_skill_server import fidelity

    try:
        if job["frames_only"]:
            scored = fidelity.frame_overlap(job["launch"], objects=job["objects"], runtime=job["runtime"], datasets=job["datasets"], out=job["out"])
            return {"launch": job["launch"], "lines": [f"{job['launch'][:8]}  {frame_line(scored)}"]}
        report = fidelity.measure(job["launch"], blocks=job["blocks"], runtime=job["runtime"],
                                  datasets=job["datasets"], out=job["out"],
                                  rig=job["rig"], seconds=job["seconds"], resets=job["resets"],
                                  say=(lambda text: print(text, flush=True)) if job["loud"] else (lambda text: None))
        scored = fidelity.frame_overlap(job["launch"], objects=job["objects"], runtime=job["runtime"], datasets=job["datasets"], out=job["out"])
        return {"launch": job["launch"], "lines": [*fidelity.lines(report), "  " + frame_line(scored)]}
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
    # The stand-in recording: the simulation as it is, left alone, from the blocks the launch started with.
    # Then the same commands again, measured against it as a real recording would be (its depth
    # pictures read the same way), in the same world and in worlds that are wrong on purpose.
    truth = core.replay(real, interface, parameters, count=args.blocks, start=looks[0], times=times, pictures=True)
    print(f"commands of {args.check[:8]}: {real.n / real.rate_hz:.0f} s, "
          f"{sum(span['kind'] == 'grasp' for span in spans)} grasps, {truth.start['blocks']} blocks", flush=True)
    worlds = [("as it is", None), *((f"with {name} = {value:g}", {name: value}) for name, value in args.wrong)]
    with ProcessPoolExecutor(max_workers=len(worlds)) as pool:
        traces = list(pool.map(_replay, [(real, interface, parameters, truth.blocks, times, physics, truth.looks if args.resets else ())
                                         for _, physics in worlds]))
    ok = True
    for (name, physics), trace in zip(worlds, traces):
        s = core.compare(parameters, truth, trace, spans)["summary"]
        worst = max(arm["tool_apart_max_mm"] for arm in s["arm"].values())
        drift, apart = s["blocks_drifted"], s["table_apart_blocks"]
        print(f"against the simulation {name}: {s['grasps_same_outcome']} of {s['grasps']} grasps the same, "
              f"tool points apart at most {worst} mm, table apart at worst {apart['worst_after_a_span']} blocks", flush=True)
        same = (s["grasps_same_outcome"] == s["grasps"] and worst == 0 and not (drift or {}).get("blocks")
                and not apart["worst_after_a_span"])
        if physics is None and not same:
            ok = False
            print("  FAILED: the same simulation twice must measure as identical")
        if physics is not None and same:
            ok = False
            print("  FAILED: a different world measured as identical")
    print("the measurement tells the same world from a different one" if ok else "the measurement is not sound")
    return 0 if ok else 1


def check_start(args) -> int:
    """The start reconstruction on heaps the simulator made, so that every block's pose is known."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    from dual_flexiv_control import rig_interface
    from dual_flexiv_control.real2sim import blocks_from_depth, tower_world
    from dual_flexiv_control.real2sim import fidelity as core
    from dual_flexiv_control.real2sim.table_backend import TableBackend

    parameters = tower_world.rig_parameters(args.runtime)
    interface = rig_interface.load(args.rig, args.runtime)
    heaps = {}
    for seed in range(1, args.check_start + 1):
        try:
            heaps[seed] = tower_world.pile(parameters, seed, device="cpu", layers=-(-args.blocks // 3))[:args.blocks]
        except RuntimeError as exc:
            print(f"heap {seed}: {exc}", flush=True)
    if not heaps:
        return 1
    arms = {side: {"side": side, "q": list(tower_world.START_Q[side]), "jaw": False} for side in ("left", "right")}
    backend = TableBackend(interface, parameters, next(iter(heaps.values())), sides=list(arms), rate_hz=100.,
                           device="cpu", arms=arms, wrists={})
    right = total = 0
    try:
        backend.serve({"op": "start"})
        for seed, truth in heaps.items():
            backend.place(truth)
            depth, _ = backend.static_depth()
            masks = tower_world.block_masks(parameters, truth, depth, margin_m=.004)
            above = core.points(parameters, np.where(np.isfinite(depth), depth, 1.))[..., 2] > .004
            arm = np.isfinite(depth) & above & ~masks.any(axis=0)
            found, report = blocks_from_depth.reconstruct(parameters, depth, ignore=arm, count=len(truth))
            apart = np.array([[np.linalg.norm(np.subtract(a[:3], b[:3])) for b in found] for a in truth]).reshape(len(truth), -1)
            pairs = list(zip(*linear_sum_assignment(apart))) if len(found) else []
            off = {int(a): (1000 * apart[a, b], np.degrees(blocks_from_depth.turned(truth[a], found[b]))) for a, b in pairs}
            good = [a for a, (mm, turn) in off.items() if mm <= 1000 * core.OFF_M and turn <= np.degrees(core.TURN_RAD)]
            right, total = right + len(good), total + len(truth)
            wrong = ", ".join(f"block {a} {mm:.0f} mm {turn:.0f} deg" for a, (mm, turn) in off.items() if a not in good)
            # The heap rested where the simulator left it. Does it rest where the reconstruction puts it?
            backend.place(found + [core.parking(parameters, index) for index in range(len(found), len(truth))])
            for _ in range(300):
                backend.step({side: arm["q"] for side, arm in arms.items()}, {}, {})
            slid = np.linalg.norm(np.array(backend.blocks)[:len(found), :3] - np.array(found)[:, :3], axis=1) if found else np.zeros(1)
            print(f"heap {seed}: {len(found)} of {len(truth)} placed, {len(good)} where they are"
                  + (f"; off: {wrong}" if wrong else "")
                  + f"; left alone for 3 s, {int((slid > core.OFF_M).sum())} moved (the furthest {1000 * slid.max():.0f} mm)",
                  flush=True)
    finally:
        backend.close()
    print(f"{right} of {total} blocks placed where they are (within {1000 * core.OFF_M:.0f} mm and "
          f"{np.degrees(core.TURN_RAD):.0f} degrees). The simulator's picture has no seam lines, so blocks lying "
          f"flush in one slab can come out running the other way")
    return 0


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
    parser.add_argument("--check-start", type=int, metavar="HEAPS",
                        help="check the start reconstruction on this many heaps the simulator makes, "
                             "where every block's pose is known")
    parser.add_argument("--blocks", type=int, help="how many blocks the task has (it is not in any recording)")
    parser.add_argument("--seconds", type=float, help="only the first part of each rollout")
    parser.add_argument("--resets", action="store_true",
                        help="put the simulated blocks back where the recording has them at every look, to judge each "
                             "span on its own (without it the simulation runs by itself and its errors add up)")
    parser.add_argument("--frames-only", action="store_true",
                        help="do not simulate again: film the replays already measured and score them against the video")
    parser.add_argument("--objects", help="what the task is about, as SAM 3 is told to find it in both pictures "
                                          "(\"wooden block\"); a replay is scored by how far these overlap")
    parser.add_argument("--runtime", type=Path, default=REPO / "runtime")
    parser.add_argument("--datasets", type=Path, default=REPO / "datasets")
    parser.add_argument("--out", type=Path,
                        help="where each launch's folder goes (default: the runtime folder's agent/sim/fidelity, "
                             "which the Agent Manager's Sim tab plays back)")
    parser.add_argument("--rig", default="bimanual")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = fidelity_reports.folder(args.runtime)
    if args.blocks is None and not args.frames_only:
        parser.error("give --blocks: how many blocks the task has")
    if args.check_start:
        return check_start(args)
    if args.check:
        args.wrong = args.wrong or [("pad_friction", .02), ("wood_friction", .02)]
        return check(args)
    chosen = list(args.launch)
    if args.task:
        chosen += launches(args.runtime, args.datasets, args.task)
    if not args.objects:
        parser.error("give --objects: what SAM 3 is to find in both pictures")
    if not chosen:
        parser.error("give --launch, --task, --check or --check-start")
    jobs = [{"launch": launch, "blocks": args.blocks, "runtime": args.runtime, "datasets": args.datasets, "out": args.out, "rig": args.rig,
             "seconds": args.seconds, "resets": args.resets, "frames_only": args.frames_only, "objects": args.objects, "loud": len(chosen) == 1} for launch in dict.fromkeys(chosen)]
    failed, measured = 0, []
    with ProcessPoolExecutor(max_workers=max(1, min(args.jobs, len(jobs)))) as pool:
        for result in pool.map(one, jobs):
            if "error" in result:
                failed += 1
                print(f"{result['launch'][:8]}  not measured: {result['error']}", flush=True)
            else:
                measured.append(result["launch"])
                print("\n".join(result["lines"]), flush=True)
    reports = [report for report in (fidelity_reports.read(args.runtime, launch) for launch in measured) if report] \
        if args.out == fidelity_reports.folder(args.runtime) else []
    if len(reports) > 1:
        print(totals_line(reports), flush=True)
    return 1 if failed else 0


def totals_line(reports: list) -> str:
    """What a task's measured rollouts add up to, in one line."""
    totals = fidelity_reports.totals(reports)
    held, grasps, blocks, rest = (totals[key] for key in ("grasps_that_held", "grasps", "start_blocks", "starts_at_rest"))
    return (f"{len(reports)} rollouts: {held['same']} of {held['of']} grasps of a block end the same in the "
            f"simulator ({grasps['same']} of {grasps['of']} with the empty ones), {blocks['placed']} of {blocks['of']} "
            f"blocks placed at the start, {rest['rested']} of {rest['of']} simulated starts stayed at rest")


if __name__ == "__main__":
    raise SystemExit(main())
