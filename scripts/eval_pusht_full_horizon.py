"""Run frozen Push T batches without terminating or truncating on a hit.

Pass a plan listing checkpoint descriptors and (condition, seed) batches.
Each group of 20 is committed atomically, so interruptions never change the
batch size. Keep this output separate from the original first-hit benchmark.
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


def horizon_rule(rule):
    """Disable both first-hit exits in the frozen runner. IoU is bounded by 1."""
    return {**rule, "iou_threshold": float("inf")}


def batch_path(out, ck, cond, seed):
    return out / str(seed) / ck / cond


def run_batch(options, model, group, key, net, base, out, record):
    ck, cond = key
    target = batch_path(out, ck, cond, options.seed)
    if target.exists():
        if (
            json.loads((target / "run.json").read_text()) != record
            or len(list(target.glob("*.npz"))) != 20
        ):
            raise ValueError(f"invalid completed batch {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    assets = base / "december/assets" if cond == "hard" else base / "assets"
    scene = december.december_scene() if cond == "hard" else nullcontext()
    print("Starting", ck, cond, options.seed, flush=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp, scene:
        work = Path(temp)
        loop.run_group(options, model, key, group, net, assets, work)
        for e in group["cases"]:
            with loop.np.load(work / e["id"], allow_pickle=False) as data:
                if len(data["q"]) != e["budget"] + 1:
                    raise ValueError(f"truncated trial {e['id']}")
        result = work / ck / cond
        rank.write(result / "run.json", record)
        result.rename(target)
    print("Complete", ck, cond, options.seed, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, default=loop.BASE / "outputs/real2sim/pusht")
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    revision = json.loads((args.root / "current.json").read_text())["revision"]
    base = args.root / "closed_loop" / revision
    frozen = json.loads((base / "ranking/stable.json").read_text())
    template, prompt = candidates.training_template(base, frozen)
    fingerprint = december.signature(base, frozen, prompt)
    if fingerprint != plan["benchmark"]:
        raise ValueError("frozen benchmark or December assets changed")
    manifest = json.loads(
        (args.root / "snapshots" / revision / "manifest.json").read_text()
    )
    model = candidates.runner.partition(manifest, "train")
    rule = model["scoring"]["rules"]["calibrated"]
    if model["revision"] != revision or rule != template["rule"]:
        raise ValueError("snapshot mismatch")
    # Trial.__init__, commit and save all use this one termination rule.
    # The scoring pass uses the unmodified rule from the frozen panel.
    model["scoring"]["rules"]["calibrated"] = horizon_rule(rule)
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
    for job in plan["jobs"]:
        items = candidates.candidates(Path(job["descriptor"]))
        ck = job["checkpoint"]
        if list(items) != [ck] or items[ck]["sha256"] != job["sha256"]:
            raise ValueError(f"checkpoint mismatch for {ck}")
        groups = candidates.candidate_groups(items, prompt, template["cases"])
        for cond, seed in job["batches"]:
            if seed not in frozen["settings"]["seeds"]:
                raise ValueError("unrecognized seed")
            key = ck, cond
            group = groups[key]
            if len(group["cases"]) != 20 or any(
                e["budget"] != 1500 or e["position"] != i
                for i, e in enumerate(group["cases"])
            ):
                raise ValueError("invalid resets")
            opt.seed = seed
            record = {
                "benchmark": fingerprint,
                "checkpoint": ck,
                "sha256": job["sha256"],
                "seed": seed,
                "condition": cond,
                "horizon": 1500,
                "early_stop": False,
                "runner": loop.hash_file(Path(__file__)),
            }
            if args.prepare_only:
                print("Prepared", ck, cond, seed, flush=True)
                continue
            if net is None:
                from dual_flexiv_control.real2sim.pusht.closed_loop.pi05 import (
                    JejuPolicy,
                )
                from dual_flexiv_control.real2sim.pusht.closed_loop.wrist import (
                    WristRGB,
                )

                opt.adapter = WristRGB.load(base / "wrist/color.safetensors", revision)
                net = JejuPolicy()
            run_batch(opt, model, group, key, net, base, args.out, record)


if __name__ == "__main__":
    main()
