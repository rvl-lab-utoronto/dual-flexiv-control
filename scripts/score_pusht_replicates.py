"""Add matched simulation seeds to a published Push T panel.

Given the original comparison in $RUN/summary.json and local checkpoint
descriptors in $DESCRIPTORS, use the Jeju policy environment for execution:

    python scripts/score_pusht_replicates.py "$RUN/summary.json" \
      --prepare "$DESCRIPTORS" --seeds 79475 14488 32622
    python scripts/eval_pusht_replicates.py --plan "$RUN/replicates/plan.json" \
      --out "$RUN/replicates/rollouts"
    python scripts/score_pusht_replicates.py "$RUN/summary.json"

Workers can split the plan by checkpoint, as long as results are collected
in the same rollouts directory. Only full, balanced panels are scored.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pusht_replicates as worker
import plot_pusht_iou as plot
from pusht_reported import CHECKPOINTS, LEVELS, read


def assignments(report):
    """Map each policy and condition to its recorded deployed checkpoint."""
    if report["checkpoints"] != CHECKPOINTS:
        raise ValueError("reported methods changed")
    cells = {}
    for k, group in report["sources"].items():
        for cond, name in zip(
            LEVELS, CHECKPOINTS.get(k, [k] * len(LEVELS)), strict=True
        ):
            if any(Path(p).name != name for p in group[cond]):
                raise ValueError(f"wrong checkpoint for {k}/{cond}")
            if (name, cond) in cells:
                raise ValueError("duplicate deployment")
            cells[name, cond] = k
    return cells


def prepare(report, descriptors, seeds):
    worker.check_seeds(seeds, report["seeds"])
    jobs = {}
    for (ck, cond), policy in assignments(report).items():
        if ck not in jobs:
            if policy in CHECKPOINTS:
                src = descriptors / "refs" / f"{ck[:4]}.json"
            else:
                src = descriptors / f"{ck}.json"
            record = worker.candidates.candidates(src)[ck]
            hashes = record["sha256"]
            if (
                record["input"].get("recorded_norm", hashes["normalization"])
                != hashes["normalization"]
            ):
                raise ValueError(f"recorded normalization mismatch for {ck}")
            jobs[ck] = {
                "descriptor": str(src.resolve()),
                "checkpoint": ck,
                "sha256": hashes,
                "conditions": [],
            }
        jobs[ck]["conditions"].append(cond)
    plan = {
        "benchmark": report["december"],
        "seeds": seeds,
        "jobs": list(jobs.values()),
    }
    validate_plan(report, plan)
    return plan


def validate_plan(report, plan):
    worker.check_seeds(plan["seeds"], report["seeds"])
    if plan["benchmark"] != report["december"]:
        raise ValueError("different simulator or December scene")
    cells = assignments(report)
    jobs = {}
    for job in plan["jobs"]:
        ck = job["checkpoint"]
        for cond in job["conditions"]:
            key = ck, cond
            if key not in cells or key in jobs:
                raise ValueError(f"unexpected or duplicate batch {key}")
            policy = cells[key]
            if (
                ck == Path(report["sources"][policy]["hard"][0]).name
                and job["sha256"] != report["december_hashes"][policy]
            ):
                raise ValueError(f"weights changed for {ck}")
            jobs[key] = job
    if jobs.keys() != cells.keys():
        raise ValueError("missing condition or policy")
    return jobs


def fetch_batch(folder, benchmark, job, cond, seed, cases, rule):
    ck = job["checkpoint"]
    path = folder / "rollouts" / str(seed)
    batch = path / ck / cond
    if read(batch / "run.json") != worker.metadata(benchmark, job, cond, seed):
        raise ValueError(f"wrong inputs or stopping rule in {batch}")
    if len(list(batch.glob("*.npz"))) != 20 or len(cases) != 20:
        raise ValueError(f"incomplete batch {batch}")
    for i, case in enumerate(cases):
        if i != case["position"] or case["budget"] != 1500:
            raise ValueError("invalid reset or horizon")
        entry = dict(case, id=f"{ck}/{cond}/{i:02d}.npz")
        iou, y, _, ev, budget = worker.rank.score.read_trajectory(
            path, entry, rule, None
        )
        val = plot.return_score(iou, y, rule["min_eef_y_m"])
        hit = val >= rule["iou_threshold"]
        if hit != (ev["first_success_frame"] is not None):
            raise ValueError(f"success check failed at {batch}/{i}")
        if len(iou) <= plot.EARLY + 1:
            raise ValueError("hit before the end of the early ROC window")
        yield {
            "condition": LEVELS[cond],
            "seed": seed,
            "position": i,
            "return_iou": val,
            "early_iou": float(iou[: plot.EARLY + 1].max()),
            "strict": int(hit),
            "ticks": len(iou) - 1,
            "stopped": int(len(iou) <= budget),
            "best_frame": ev["best_frame"],
        }


def merge(panel, report, plan, folder, cases, rule):
    """The bootstrap and the curves both use condition, seed, position order."""
    jobs = validate_plan(report, plan)
    seeds = report["seeds"] + plan["seeds"]
    for key, rows in panel.items():
        joined = []
        for cond, level in LEVELS.items():
            joined.extend(r for r in rows if r["condition"] == level)
            ck = Path(report["sources"][key][cond][0]).name
            for seed in plan["seeds"]:
                joined.extend(
                    fetch_batch(
                        folder,
                        plan["benchmark"],
                        jobs[ck, cond],
                        cond,
                        seed,
                        cases[cond],
                        rule,
                    )
                )
        coords = [(r["condition"], r["seed"], r["position"]) for r in joined]
        expected = [
            (level, s, i) for level in LEVELS.values() for s in seeds for i in range(20)
        ]
        if coords != expected:
            raise ValueError(f"unmatched trials for {key}")
        panel[key] = joined
    return seeds


def by_seed(panel, labels, dest):
    rows = []
    for k, items in panel.items():
        for level in LEVELS.values():
            for seed in dict.fromkeys(r["seed"] for r in items):
                group = [
                    r for r in items if r["condition"] == level and r["seed"] == seed
                ]
                hits = sum(r["strict"] for r in group)
                rows.append(
                    {
                        "policy": labels[k][0],
                        "level": level,
                        "seed": seed,
                        "n": len(group),
                        "hits": hits,
                        "strict_sr": hits / len(group),
                        "auc": float(np.mean([r["return_iou"] for r in group])),
                    }
                )
    plot.write_csv(dest / "by-seed.csv", rows)


def plot_conditions(data, dest):
    """Compare conditions on a common 0–100% scale, ordered by observed area."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    scores = data["scores"]
    pooled = scores[plot.ALL]
    policies = sorted(pooled, key=lambda k: pooled[k]["rank_auc"])
    n = scores["Nominal"][policies[0]]["n"]
    rule = data["rule"]
    ink, muted, grid, accent = "#152D3B", "#506678", "#E3EBEF", "#007D72"
    height = 2.25 + 0.47 * len(policies)
    fig = Figure(figsize=(14.0, height), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(
        0.048,
        1 - 0.48 / height,
        "Push T   /   Simulated success by condition",
        size=21,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.048,
        1 - 0.81 / height,
        f"{n} rollouts per policy per condition   ·   20 starting positions × {n // 20} seeds"
        f"   ·   Success requires IoU ≥ {rule['iou_threshold']:.2f} and end-effector Y ≥ {rule['min_eef_y_m']:.2f} m on the same frame",
        size=10.5,
        color=muted,
    )
    ax = fig.add_axes((0.048, 0.62 / height, 0.91, 1 - 1.65 / height))
    ax.set(xlim=(0, 1), ylim=(-0.5, len(policies) + 0.5))
    ax.set_axis_off()

    def label(x, y, text, *, align="left", emph=False, color=ink, size=10.5):
        ax.text(
            x,
            y,
            text,
            ha=align,
            va="center",
            weight="bold" if emph else "normal",
            size=size,
            color=color,
        )

    header = len(policies)
    xs = [0.30, 0.438, 0.576, 0.714]
    label(0.002, header, "#", emph=True)
    label(0.038, header, "Policy", emph=True)
    for x, level in zip(xs, LEVELS.values(), strict=True):
        label(x, header, level, emph=True)
    for x, name in [(0.905, "Mean SR"), (0.997, "IoU AUC")]:
        label(x, header, name, align="right", emph=True)
    for i, k in enumerate(policies):
        y = header - i - 1
        row = pooled[k]
        name, recipe = data["labels"][k]
        ax.axhline(y + 0.5, color=grid, lw=0.7)
        label(0.016, y, str(row["rank_auc"]), align="right", color=muted)
        label(0.038, y, name, emph=True)
        label(0.157, y, recipe, color=muted, size=8.8)
        for x, level in zip(xs, LEVELS.values(), strict=True):
            sr = scores[level][k]["strict_sr"]
            ax.barh(y, 0.072, left=x, height=0.20, color=grid)
            ax.barh(y, 0.072 * sr, left=x, height=0.20, color=accent)
            label(x + 0.113, y, f"{100 * sr:g}%", align="right")
        label(0.905, y, f"{100 * row['strict_sr']:g}%", align="right")
        label(0.997, y, f"{row['auc']:.4f}", align="right", emph=True)
    fig.text(
        0.048,
        0.21 / height,
        "Bars show success rates from 0 to 100%.   ·   Rank uses observed area under the success–IoU curve. "
        "Rollouts stop at first success, so stricter cutoffs give lower bounds.",
        size=10,
        color=muted,
    )
    fig.savefig(dest / "conditions.png", dpi=160)
    fig.savefig(dest / "conditions.pdf")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--prepare", type=Path, metavar="DESCRIPTOR_DIR")
    p.add_argument("--seeds", type=int, nargs="+")
    args = p.parse_args()
    if bool(args.prepare) != bool(args.seeds):
        p.error("specify --prepare and --seeds together")
    folder = args.folder or args.summary.parent / "replicates"
    report = read(args.summary)
    if args.prepare:
        worker.rank.write(
            folder / "plan.json",
            prepare(report, args.prepare, args.seeds),
            immutable=True,
        )
        return
    plan = read(folder / "plan.json")
    base = args.summary.resolve().parents[2]
    frozen = read(base / "ranking/stable.json")
    template, prompt = worker.candidates.training_template(base, frozen)
    if worker.december.signature(base, frozen, prompt) != plan["benchmark"]:
        raise ValueError("benchmark changed")
    panel, labels, rule = plot.load(args.summary)
    seeds = merge(panel, report, plan, folder, template["cases"], rule)
    dest = folder / "iou"
    data = plot.compute(panel, labels, rule, dest)
    by_seed(panel, labels, dest)
    plot.plot_png(data, dest)
    plot_conditions(data, dest)
    print("Seeds", seeds, "rollouts", sum(map(len, panel.values())))
    print("Per-policy, per-condition sample size", len(seeds) * 20)
    print("Paired bootstrap", data["bootstrap"])


if __name__ == "__main__":
    main()
