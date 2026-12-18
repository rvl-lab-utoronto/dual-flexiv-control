"""Compare one complete 3D Push T seed with its matched nearest-frame seed.

    outputs/real2sim/pusht-venv/bin/python scripts/score_pusht3d.py --run iou09 --seed 14488

The frozen checkpoint plan supplies all 13 policies, including both RoboEngine
deployments. Outputs follow the original IoU plotting schema under mesh/<run>.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pusht3d as mesh
import score_pusht_replicates as original
from pusht_reported import LEVELS, read

plot = original.plot


def inputs(base, run, seed):
    folder = base / "candidates/perclip-20261212/replicates"
    report = read(folder.parent / "summary.json")
    plan = read(folder / "plan.json")
    frozen = read(base / "ranking/stable.json")
    template, prompt = mesh.candidates.training_template(base, frozen)
    benchmark = mesh.december.signature(base, frozen, prompt)
    if (
        plan["benchmark"] != benchmark
        or report["revision"] != base.name
        or report["frozen"] != benchmark["frozen"]
        or report["panel"] != benchmark["panel"]
        or report["seeds"] != frozen["settings"]["seeds"]
        or report["reference"]["hard_source"] != "december"
        or len(report["sources"]) != 13
        or set(report["sources"])
        != set(report["candidates"]) | set(original.CHECKPOINTS)
        or seed not in plan["seeds"]
    ):
        raise ValueError("wrong 13-policy panel, seed or benchmark")
    jobs = original.validate_plan(report, plan)
    config = {
        "benchmark": benchmark,
        "plan": mesh.rank.digest(plan),
        "mesh": mesh.mesh_signature(base),
        "positions": list(range(20)),
    }
    root = base / "mesh/rollouts" / run
    if read(root / "run.json") != config:
        raise ValueError(f"wrong mesh assets, runner, plan or reset set in {root}")
    labels = plot.names(report)
    panel = {key: [] for key in labels}
    matched = {key: [] for key in labels}
    rule = template["rule"]
    for (ck, cond), key in original.assignments(report).items():
        job = jobs[ck, cond]
        cases = template["cases"][cond]
        panel[key].extend(mesh_batch(root, config, job, cond, seed, cases, rule))
        matched[key].extend(
            original.fetch_batch(folder, benchmark, job, cond, seed, cases, rule)
        )
    return panel, matched, labels, rule


def mesh_batch(root, config, job, cond, seed, cases, rule):
    """Reconstruct the per-trial observables from joint trajectories and T poses."""
    path = root / str(seed)
    ck = job["checkpoint"]
    batch = path / ck / cond
    expected = {
        **mesh.replicas.metadata(config["benchmark"], job, cond, seed),
        "mesh_run": mesh.rank.digest(config),
        "positions": config["positions"],
    }
    if read(batch / "run.json") != expected:
        raise ValueError(f"wrong inputs or stopping rule in {batch}")
    if len(cases) != 20 or {p.stem for p in batch.glob("*.npz")} != {
        f"{i:02d}" for i in range(20)
    }:
        raise ValueError(f"incomplete batch {batch}")
    for i, case in enumerate(cases):
        if i != case["position"] or case["budget"] != 1500:
            raise ValueError("invalid reset or horizon")
        entry = dict(case, id=f"{ck}/{cond}/{i:02d}.npz")
        iou, y, _, ev, budget = mesh.rank.score.read_trajectory(path, entry, rule, None)
        value = plot.return_score(iou, y, rule["min_eef_y_m"])
        hit = value >= rule["iou_threshold"]
        if hit != (ev["first_success_frame"] is not None):
            raise ValueError(f"inconsistent return score in {entry['id']}")
        if len(iou) <= plot.EARLY + 1:
            raise ValueError(f"hit inside early ROC window in {entry['id']}")
        yield {
            "condition": LEVELS[cond],
            "seed": seed,
            "position": i,
            "return_iou": value,
            "early_iou": float(iou[: plot.EARLY + 1].max()),
            "strict": int(hit),
            "ticks": len(iou) - 1,
            "stopped": int(len(iou) <= budget),
            "best_frame": ev["best_frame"],
        }


def compare(panel, matched, labels, seed):
    """All deltas are 3D minus nearest-frame, with success rates in [0, 1]."""
    expected = [(level, seed, i) for level in LEVELS.values() for i in range(20)]
    for key in labels:
        scores = []
        for source in (panel, matched):
            rows = source[key]
            if [(r["condition"], r["seed"], r["position"]) for r in rows] != expected:
                raise ValueError(f"unmatched starts for {key}")
            scores.append([r["return_iou"] for r in rows])
        for level in (plot.ALL, *LEVELS.values()):
            keep = [level == plot.ALL or level == c for c, _, _ in expected]
            values = np.asarray(scores)[:, keep]
            row = {
                "policy": labels[key][0],
                "level": level,
                "seed": seed,
                "n": values.shape[1],
            }
            for name, v in zip(("mesh", "matched"), values, strict=True):
                row[name + "_auc"] = float(v.mean())
                for threshold in (44, 59):
                    hits = int((v >= threshold / 100).sum())
                    row[f"{name}_hits_{threshold}"] = hits
                    row[f"{name}_sr_{threshold}"] = hits / len(v)
            for metric in ("auc", "sr_44", "sr_59"):
                row["delta_" + metric] = (
                    row["mesh_" + metric] - row["matched_" + metric]
                )
            yield row


def export(dest, panel, matched, labels, rule, seed):
    rows = list(compare(panel, matched, labels, seed))
    for folder, source in ((dest, panel), (dest / "matched", matched)):
        data = plot.compute(source, labels, rule, folder)
        plot.plot_png(data, folder)
        original.plot_conditions(data, folder)
    plot.write_csv(dest / "comparison.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=mesh.loop.BASE / "outputs/real2sim/pusht"
    )
    parser.add_argument("--run", type=mesh.candidates.safe_name, default="iou09")
    parser.add_argument("--seed", type=int, default=14488)
    args = parser.parse_args()
    base = args.root / "closed_loop" / read(args.root / "current.json")["revision"]
    dest = base / "mesh" / args.run
    if args.run in {"assets", "rollouts", "renders"}:
        parser.error("reserved mesh directory")
    export(dest, *inputs(base, args.run, args.seed), args.seed)
    print(dest, flush=True)


if __name__ == "__main__":
    main()
