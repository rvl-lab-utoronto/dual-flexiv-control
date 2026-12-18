"""Compare automatic and human Jeju labels on the same real-world trials."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import correlation

import numpy as np

from dual_flexiv_control.real2sim.pusht import benchmark, success


def score_trial(e, overlap, y, rule):
    """Keep simultaneous evidence. A missing T measurement cannot prove a hit."""
    evidence = success.evidence(overlap, y, rule)
    eligible = y >= rule["min_eef_y_m"]
    observed = np.isfinite(overlap)
    automatic = evidence["first_success_frame"] is not None
    if eligible.any() and not evidence["observed_return_frames"]:
        automatic = None
    return {
        "id": e["id"],
        "dataset": e["id"].split("/")[0],
        "condition": "nominal" if e["condition"] == "default" else e["condition"],
        "position": e["position"],
        "at": e["at"],
        "human": e["success"],
        "automatic": automatic,
        **evidence,
        **rule,
        "frames": len(y),
        "unobserved_return_frames": int(np.sum(eligible & ~observed)),
        "peak_iou": float(np.nanmax(overlap)) if observed.any() else None,
        "final_iou": float(overlap[-1]) if observed[-1] else None,
        "final_eef_y_m": float(y[-1]),
        "final_success": bool(success.passed(overlap[-1], y[-1], rule))
        if observed[-1] or not eligible[-1]
        else None,
        "goal_source": e["goal_source"],
        "goal_x_m": e["goal"][0],
        "goal_y_m": e["goal"][1],
        "goal_yaw_rad": e["goal"][2],
    }


def frozen_rules(path, entries):
    """For a paired sensitivity check, require identical trials and one old rule per fold."""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if sorted(r["id"] for r in rows) != sorted(e["id"] for e in entries):
        raise ValueError("Frozen cutoffs require identical trials")
    rules = {}
    for r in rows:
        ds = r["id"].split("/")[0]
        rule = {k: float(r[k]) for k in ("iou_threshold", "min_eef_y_m")}
        if rules.setdefault(ds, rule) != rule:
            raise ValueError(f"Inconsistent cutoffs for {ds}")
    return rules


def score_hardware(root, manifest, out, baseline=None):
    """Leave out all conditions of a policy when fitting both cutoffs."""
    rows = {"any_frame": []}
    entries = manifest["episodes"]
    if baseline is not None:
        frozen = frozen_rules(baseline, entries)
        rows["fixed_cutoffs"] = []
    observations = {}
    for e in entries:
        if e["goal_source"] != "reset_outline":
            raise ValueError("Rebuild the snapshot with image-based goals first")
        with np.load(root / "observations" / e["file"]) as z:
            valid = z["confidence"] >= 0.72
            overlap = success.overlaps(z["pose"], e["goal"], valid)
            y = z["eef_y_m"]
            observations[e["id"]] = (overlap, y)
            path = out / "frames" / e["id"]
            path.parent.mkdir(exist_ok=True, parents=True)
            fields = {k: z[k] for k in ("video_index", "sparse_fallback") if k in z}
            np.savez_compressed(path, camera_iou=overlap, measured_eef_y_m=y, **fields)
    for dataset in sorted({k.split("/")[0] for k in observations}):
        training, held_out = [], []
        for e in entries:
            overlap, y = observations[e["id"]]
            if e["id"].startswith(dataset + "/"):
                held_out.append((e, overlap, y))
                continue
            valid = np.isfinite(overlap)
            if valid.any() and e["success"] is not None:
                training.append((e["success"], overlap[valid], y[valid]))
        rule = success.select(training, [], manifest["config"]["coverage_threshold"])["rules"][
            "calibrated"
        ]
        for e, overlap, y in held_out:
            rows["any_frame"].append(score_trial(e, overlap, y, rule))
            if baseline is not None:
                rows["fixed_cutoffs"].append(score_trial(e, overlap, y, frozen[dataset]))
    return rows


def summarize(rows):
    n = len(rows)
    paired = [r for r in rows if r["automatic"] is not None]
    detected = sum(r["automatic"] for r in paired)
    human = sum(r["human"] for r in rows)
    return {
        "n": n,
        "tp": sum(r["automatic"] and r["human"] for r in paired),
        "fp": sum(r["automatic"] and not r["human"] for r in paired),
        "fn": sum(not r["automatic"] and r["human"] for r in paired),
        "tn": sum(not r["automatic"] and not r["human"] for r in paired),
        "scored": len(paired),
        "unresolved": n - len(paired),
        "human_successes": human,
        "automatic_successes": detected,
        "human_sr": human / n,
        "confirmed_sr": detected / n,
        "paired_human_sr": sum(r["human"] for r in paired) / len(paired) if paired else None,
        "paired_automatic_sr": detected / len(paired) if paired else None,
    }


def compare(groups):
    def pearson(x, y):
        if len(set(x)) < 2 or len(set(y)) < 2 or None in x or None in y:
            return None
        return correlation(x, y)

    return {
        "groups": len(groups),
        "n": sum(g["n"] for g in groups),
        "scored": sum(g["scored"] for g in groups),
        "human_successes": sum(g["human_successes"] for g in groups),
        "automatic_successes": sum(g["automatic_successes"] for g in groups),
        "mean_absolute_sr_error": sum(abs(g["human_sr"] - g["confirmed_sr"]) for g in groups)
        / len(groups),
        "confirmed_pearson": pearson(
            [g["human_sr"] for g in groups], [g["confirmed_sr"] for g in groups]
        ),
        "paired_pearson": pearson(
            [g["paired_human_sr"] for g in groups], [g["paired_automatic_sr"] for g in groups]
        ),
    }


def audit(trials):
    evaluations = defaultdict(list)
    policies = defaultdict(list)
    for r in trials:
        evaluations[r["dataset"], r["condition"]].append(r)
        policies[r["dataset"]].append(r)
    rates = []
    for (name, condition), rows in sorted(evaluations.items()):
        if len(rows) != 20 or {r["position"] for r in rows} != set(range(20)):
            raise ValueError(f"Incomplete positions for {name} {condition}")
        date = max(r["at"] for r in rows)
        if date[:7] not in ("2026-11", "2026-12"):
            raise ValueError(f"Unexpected completion date {date}")
        rates.append(
            {"dataset": name, "condition": condition, "completed": date[:10], **summarize(rows)}
        )
    pooled = [{"dataset": name, **summarize(rows)} for name, rows in sorted(policies.items())]
    report = {
        "protocol": "Both camera IoU and recorded EEF Y must meet their thresholds on the same observed frame. No valid T pose during a return means unresolved. Confirmed SR counts unresolved as zero. Paired rates use the same scored trials. Null correlations are undefined.",
        "trials": summarize(trials),
        "by_policy": compare(pooled),
        "by_policy_condition": compare(rates),
        "within_condition": {
            c: compare([r for r in rates if r["condition"] == c])
            for c in sorted({r["condition"] for r in rates})
        },
    }
    return report, rates, pooled


def plot_rates(baseline, rates, destination):
    """Same hardware outcomes and denominators on both axes and across panels."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.offsetbox import AnnotationBbox, DrawingArea
    from matplotlib.patches import Wedge
    from matplotlib.ticker import PercentFormatter

    colors = {"nominal": "#2464BD", "easy": "#008572", "medium": "#CB7400", "hard": "#B1336B"}
    panels = []
    if baseline:
        with baseline.open() as f:
            rows = list(csv.DictReader(f))
        original = [
            dict(
                r,
                human=r["human"] == "True",
                position=int(r["position"]),
                automatic={"True": True, "False": False, "": None}[r["automatic"]],
            )
            for r in rows
        ]
        _, old, _ = audit(original)
        if [(g["dataset"], g["condition"], g["human_successes"]) for g in old] != [
            (g["dataset"], g["condition"], g["human_successes"]) for g in rates
        ]:
            raise ValueError("Baseline groups or human labels changed")
        panels.append(("Previous scorer", old))
    panels.append(("Updated scorer", rates))
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels) + 0.6, 6.9), squeeze=False)
    fig.subplots_adjust(
        left=0.09 if baseline else 0.16, right=0.965, bottom=0.19, top=0.80, wspace=0.18
    )
    fig.text(
        0.5,
        0.96,
        "Jeju Push T   /   Hardware success rates",
        ha="center",
        fontsize=18,
        weight="bold",
        color="#18293B",
    )
    legend = [
        Line2D([], [], marker="o", ls="none", color=c, label=k.capitalize(), markersize=8)
        for k, c in colors.items()
    ]
    fig.legend(
        handles=legend,
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.936),
        handletextpad=0.2,
    )
    for i, (title, groups) in enumerate(panels):
        ax = axes[0, i]
        metrics = compare(groups)
        r = metrics["confirmed_pearson"]
        label = "undefined" if r is None else f"{r:.3f}"
        ax.set_title(
            f"{title}    ·    r = {label}", weight="bold", fontsize=13, color="#162E45", pad=11
        )
        ax.set_aspect("equal")
        ax.set(
            xlim=(-0.05, 1.05),
            ylim=(-0.05, 1.05),
            xticks=np.linspace(0, 1, 6),
            yticks=np.linspace(0, 1, 6),
        )
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(color="#E4EBF0")
        ax.tick_params(length=0, pad=6, labelsize=10, colors="#425568")
        ax.spines[:].set_visible(False)
        ax.plot([0, 1], [0, 1], color="#718294", ls="--", lw=1, zorder=1)
        ax.set_xlabel("Human success rate", fontsize=11, labelpad=10)
        if not i:
            ax.set_ylabel("Camera and EEF success rate", fontsize=11, labelpad=8)
        points = defaultdict(list)
        for g in groups:
            points[g["human_sr"], g["confirmed_sr"]].append(g)
        for (x, y), gs in points.items():
            n = len(gs)
            radius = 5 if n == 1 else 8
            box = DrawingArea(2 * radius, 2 * radius, 0, 0)
            for j, g in enumerate(gs):
                box.add_artist(
                    Wedge(
                        (radius, radius),
                        radius,
                        360 * j / n,
                        360 * (j + 1) / n,
                        facecolor=colors[g["condition"]],
                        edgecolor="white",
                        linewidth=0.5,
                    )
                )
            ax.add_artist(AnnotationBbox(box, (x, y), frameon=False, pad=0, zorder=4))
            if n > 1:
                ax.annotate(
                    str(n),
                    (x, y),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                    weight="bold",
                    zorder=5,
                )
            if any("relit-bgroom" in g["dataset"] and g["condition"] == "easy" for g in gs):
                ax.annotate(
                    "Relit BGRoom · easy",
                    (x, y),
                    xytext=(-5, 24 if y < 0.1 else -28),
                    textcoords="offset points",
                    color="#006552",
                    ha="center",
                    fontsize=9,
                    arrowprops={"arrowstyle": "-", "color": "#008572", "shrinkB": 7},
                )
    fig.text(
        0.5,
        0.045,
        f"{len(rates)} evaluations × 20 trials     /     Numbers mark overlapping evaluations. The dashed line shows exact agreement.",
        ha="center",
        fontsize=9,
        color="#425568",
        wrap=True,
    )
    fig.savefig(destination, dpi=175, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/real2sim/pusht"))
    parser.add_argument(
        "--baseline", type=Path, help="Optional previous trials.csv with fixed per-policy cutoffs"
    )
    parser.add_argument(
        "--plot", action="store_true", help="Plot human and automatic hardware rates"
    )
    args = parser.parse_args()
    manifest = benchmark.current(args.output)
    root = args.output / "replays" / manifest["revision"] / "hardware_scoring"
    root.mkdir(parents=True, exist_ok=True)
    for name, trials in score_hardware(args.output, manifest, root, args.baseline).items():
        report, rates, pooled = audit(trials)
        out = root / name
        out.mkdir(exist_ok=True)
        for filename, rows in (("trials", trials), ("evaluations", rates), ("policies", pooled)):
            with (out / (filename + ".csv")).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        (out / "report.json").write_text(
            json.dumps(
                {
                    "revision": manifest["revision"],
                    "fit": name,
                    "baseline": str(args.baseline) if name == "fixed_cutoffs" else None,
                    **report,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        if args.plot and name == "any_frame":
            plot_rates(args.baseline, rates, out / "hardware_rates.png")
        print(out / "report.json")


if __name__ == "__main__":
    main()
