"""Pin batches for a full-length rerun of a reported simulation panel.

Example from the repository root, with the original benchmark in $B:
    run="$B/candidates/perclip-20261212"
    py="$HOME/lerobot-rtc/.venv/bin/python"
    "$py" scripts/plan_pusht_full_horizon.py "$run/summary.json" \
        --descriptors outputs/real2sim/pusht-work/perclip
    "$py" scripts/eval_pusht_full_horizon.py --plan "$run/full-horizon/plan.json" \
        --out "$run/full-horizon/rollouts"
    "$py" scripts/plot_pusht_iou.py "$run/summary.json" --full-horizon "$run/full-horizon"

Every batch with a truncated trace is rerun from reset, keeping all positions
in their original order. Batches already complete can be rerun with --all.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_pusht_iou as plot
from eval_pusht_full_horizon import candidates, rank


def prepare(summary, descriptors, rerun_all=False):
    report = plot.reported.read(summary)
    panel, _, _ = plot.load(summary)
    jobs = {}
    for key, group in report["sources"].items():
        for cond, level in plot.LEVELS.items():
            for seed, path in zip(report["seeds"], group[cond], strict=True):
                rows = [
                    r
                    for r in panel[key]
                    if r["condition"] == level and r["seed"] == seed
                ]
                if not rerun_all and not any(r["stopped"] for r in rows):
                    continue
                ck = Path(path).name
                if ck not in jobs:
                    if key in report["candidates"]:
                        src = descriptors / f"{ck}.json"
                    else:
                        src = descriptors / "refs" / f"{ck[:4]}.json"
                    obj = candidates.candidates(src)[ck]
                    hashes = obj["sha256"]
                    # RoboEngine used two different checkpoints. The December
                    # hash only applies to the one deployed on the left camera.
                    if (
                        ck == Path(group["hard"][0]).name
                        and hashes != report["december_hashes"][key]
                    ):
                        raise ValueError(f"original checkpoint changed for {key}")
                    if (
                        obj["input"].get("recorded_norm", hashes["normalization"])
                        != hashes["normalization"]
                    ):
                        raise ValueError(f"normalization changed for {ck}")
                    jobs[ck] = {
                        "checkpoint": ck,
                        "descriptor": str(src.resolve()),
                        "sha256": hashes,
                        "batches": [],
                    }
                jobs[ck]["batches"].append([cond, seed])
    return {"benchmark": report["december"], "jobs": list(jobs.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--descriptors", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    plan = prepare(args.summary, args.descriptors, args.all)
    out = args.output or args.summary.parent / "full-horizon/plan.json"
    rank.write(out, plan, immutable=True)
    print(sum(len(job["batches"]) for job in plan["jobs"]), "batches in", out)


if __name__ == "__main__":
    main()
