"""Evaluate new matched Push T seeds with the original first-success rule.

All 20 positions run together. Only publish a batch after checking its
observed first-hit times, reset states, end-effector Y and overlap arrays.
"""

import argparse
import json
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pusht_december as december

loop, rank, candidates = december.loop, december.rank, december.candidates


def metadata(benchmark, job, cond, seed):
    return {
        "benchmark": benchmark,
        "checkpoint": job["checkpoint"],
        "sha256": job["sha256"],
        "seed": seed,
        "condition": cond,
        "horizon": 1500,
        "early_stop": True,
        "runner": loop.hash_file(Path(__file__)),
    }


def check_seeds(seeds, original):
    if (
        not seeds
        or len(seeds) != len(set(seeds))
        or set(original).intersection(seeds)
        or any(type(s) is not int or s < 0 for s in seeds)
    ):
        raise ValueError("expected distinct new nonnegative integer seeds")


def evaluate(opt, model, group, job, cond, net, base, out, benchmark):
    ck = job["checkpoint"]
    target = out / str(opt.seed) / ck / cond
    expected = metadata(benchmark, job, cond, opt.seed)
    if target.exists():
        if (
            json.loads((target / "run.json").read_text()) != expected
            or len(list(target.glob("*.npz"))) != 20
        ):
            raise ValueError(f"incomplete or mismatched batch {target}")
        return
    if len(group["cases"]) != 20 or any(
        e["position"] != i or e["budget"] != 1500 for i, e in enumerate(group["cases"])
    ):
        raise ValueError("wrong reset count, order or horizon")
    target.parent.mkdir(parents=True, exist_ok=True)
    rule = model["scoring"]["rules"]["calibrated"]
    assets = base / "december/assets" if cond == "hard" else base / "assets"
    scene = december.december_scene() if cond == "hard" else nullcontext()
    print("Starting", ck, cond, opt.seed, flush=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp, scene:
        work = Path(tmp)
        loop.run_group(opt, model, (ck, cond), group, net, assets, work)
        hits = 0
        for e in group["cases"]:
            _, _, _, ev, _ = rank.score.read_trajectory(work, e, rule, None)
            hits += int(ev["first_success_frame"] is not None)
        result = work / ck / cond
        rank.write(result / "run.json", expected)
        result.rename(target)
    print("Complete", ck, cond, opt.seed, hits, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, default=loop.BASE / "outputs/real2sim/pusht")
    p.add_argument("--checkpoint")
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    revision = json.loads((args.root / "current.json").read_text())["revision"]
    base = args.root / "closed_loop" / revision
    frozen = json.loads((base / "ranking/stable.json").read_text())
    check_seeds(plan["seeds"], frozen["settings"]["seeds"])
    template, prompt = candidates.training_template(base, frozen)
    benchmark = december.signature(base, frozen, prompt)
    if benchmark != plan["benchmark"]:
        raise ValueError("frozen benchmark or December assets changed")
    manifest = json.loads(
        (args.root / "snapshots" / revision / "manifest.json").read_text()
    )
    model = candidates.runner.partition(manifest, "train")
    if (
        model["revision"] != revision
        or model["scoring"]["rules"]["calibrated"] != template["rule"]
    ):
        raise ValueError("snapshot mismatch")
    loop.cv2.setNumThreads(1)
    opt = SimpleNamespace(
        positions=20,
        limit=None,
        control=template["control"],
        control_fit=loop.load_control(base, model),
        wrist="color",
        track_wrist=True,
    )
    del model["episodes"]
    net = None
    jobs = [
        job
        for job in plan["jobs"]
        if not args.checkpoint or job["checkpoint"] == args.checkpoint
    ]
    if not jobs:
        p.error("no matching checkpoint")
    for job in jobs:
        ck = job["checkpoint"]
        items = candidates.candidates(Path(job["descriptor"]))
        if list(items) != [ck] or items[ck]["sha256"] != job["sha256"]:
            raise ValueError(f"wrong policy artifact for {ck}")
        groups = candidates.candidate_groups(items, prompt, template["cases"])
        if args.prepare_only:
            print("Prepared", ck, job["conditions"], plan["seeds"], flush=True)
            continue
        if net is None:
            from dual_flexiv_control.real2sim.pusht.closed_loop.pi05 import JejuPolicy
            from dual_flexiv_control.real2sim.pusht.closed_loop.wrist import WristRGB

            opt.adapter = WristRGB.load(base / "wrist/color.safetensors", revision)
            net = JejuPolicy()
        for opt.seed in plan["seeds"]:
            for cond in job["conditions"]:
                evaluate(
                    opt,
                    model,
                    groups[ck, cond],
                    job,
                    cond,
                    net,
                    base,
                    args.out,
                    benchmark,
                )


if __name__ == "__main__":
    main()
