"""Rank the saved Jeju rollouts by area under the success vs IoU cutoff curve.

The score for each rollout is its best T IoU during a simultaneous left
return. The integral of the empirical survival curve over [0, b] equals
the mean score clipped at b. Pass --full-horizon to require full trajectories
and also measure the effect of truncating those same traces at first success.

A separate ROC uses the first ten seconds of alignment to predict subsequent
strict simulation success. Neither calculation reads real trial outcomes.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pusht_full_horizon as horizon
import pusht_reported as reported
from plot_pusht_candidates import LABELS

EARLY = 150  # 10 s at 15 Hz, strictly before the earliest hit in this panel
LEVELS = reported.LEVELS
ALL = "All conditions"


def roc(scores, labels):
    """Group tied scores before integration. A single-class ROC is undefined."""
    s, y = np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool)
    if s.ndim != 1 or s.shape != y.shape or not np.isfinite(s).all():
        raise ValueError("expected one finite score per label")
    if not y.any() or y.all():
        return None, None
    order = np.argsort(-s)
    cut = np.r_[np.diff(s[order]) != 0, True]
    tp = np.r_[0, np.cumsum(y[order])[cut]]
    fp = np.r_[0, np.cumsum(~y[order])[cut]]
    x, y = fp / fp[-1], tp / tp[-1]
    auc = float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2))
    return np.column_stack((x, y)), auc


def return_score(overlap, y, minimum):
    """A high overlap before returning cannot qualify on a later frame."""
    overlap, y = np.asarray(overlap), np.asarray(y)
    if (
        overlap.shape != y.shape
        or not np.isfinite(overlap).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid trajectory")
    best = np.max(overlap[y >= minimum], initial=0.0)
    return float(np.clip(best, 0.0, 1.0))


def survival(scores, end=1.0):
    """Exact step vertices. At a tied cutoff all equal observations pass."""
    scores = np.asarray(scores)
    cuts, counts = np.unique(scores[scores < end], return_counts=True)
    heights = 1 - np.r_[0, np.cumsum(counts)] / len(scores)
    return np.column_stack((np.r_[0, np.repeat(cuts, 2), end], np.repeat(heights, 2)))


def names(report):
    names = {}
    for key in report["sources"]:
        if key in reported.CHECKPOINTS:
            names[key] = (key, "")
        else:
            label = LABELS[key].split("   ")
            names[key] = ("Curriculum " + label[0], label[1])
    return names


def load(summary, full_horizon=None):
    report = reported.read(summary)
    base = summary.resolve().parents[2]
    frozen = reported.read(base / "ranking/stable.json")
    seeds = report["seeds"]
    cfg = reported.read(base / "panels" / frozen["train_runs"][0] / "panel.json")
    rule, cases = cfg["rule"], cfg["cases"]
    if (
        report["revision"] != base.name
        or report["frozen"] != reported.rank.digest(frozen)
        or report["panel"] != frozen["settings"]["panel"]
        or seeds != frozen["settings"]["seeds"]
        or report["reference"]["hard_source"] != "december"
        or set(report["sources"])
        != set(report["candidates"]) | set(reported.CHECKPOINTS)
    ):
        raise ValueError("expected the complete December comparison")
    expected = {
        (r["policy"], r["condition"], r["seed"]): r["sim_hits"] for r in report["rows"]
    }
    cutoff = rule["iou_threshold"]
    panel = {}
    for key, group in report["sources"].items():
        records = []
        for cond in LEVELS:
            for seed, d in zip(seeds, group[cond], strict=True):
                folder = base / d
                if cond == "hard" and folder.parent != base / "december" / str(seed):
                    raise ValueError("wrong Extra hard scene")
                if (
                    len(cases[cond]) != 20
                    or len(list((folder / cond).glob("*.npz"))) != 20
                ):
                    raise ValueError("expected 20 starts")
                successes = 0
                for pos, case in enumerate(cases[cond]):
                    if pos != case["position"] or case["budget"] != 1500:
                        raise ValueError("unexpected reset or horizon")
                    entry = dict(case, id=f"{folder.name}/{cond}/{pos:02d}.npz")
                    iou, y, _, ev, budget = reported.rank.score.read_trajectory(
                        folder.parent, entry, rule, None
                    )
                    val = return_score(iou, y, rule["min_eef_y_m"])
                    hit = val >= cutoff
                    if len(iou) <= EARLY + 1 or hit != (
                        ev["first_success_frame"] is not None
                    ):
                        raise ValueError(
                            "outcome precedes prediction or does not match the rule"
                        )
                    successes += int(hit)
                    records.append(
                        {
                            "condition": LEVELS[cond],
                            "seed": seed,
                            "position": pos,
                            "return_iou": val,
                            "early_iou": float(iou[: EARLY + 1].max()),
                            "strict": int(hit),
                            "ticks": len(iou) - 1,
                            "stopped": int(len(iou) <= budget),
                            "best_frame": ev["best_frame"],
                        }
                    )
                if expected[key, cond, seed] != successes:
                    raise ValueError(f"strict score changed for {key}/{cond}/{seed}")
        if sum(r["strict"] for r in records) != expected[key, "mean", "pooled"]:
            raise ValueError("pooled score mismatch")
        panel[key] = records
    if full_horizon is not None:
        extend_panel(panel, report, cases, rule, full_horizon)
    return panel, names(report), rule


def rescored(row, overlap, y, rule, rerun):
    """Score the same path twice, keeping only simultaneous placement and return."""
    evidence = horizon.loop.success.evidence(overlap, y, rule)
    hit = evidence["first_success_frame"]
    if hit is not None and hit <= EARLY:
        raise ValueError("success precedes the prediction window")
    best = return_score(overlap, y, rule["min_eef_y_m"])
    # All earlier qualifying overlaps are below the cutoff by definition.
    truncated = best if hit is None else float(overlap[hit])
    return {
        **row,
        "return_iou": best,
        "early_iou": float(np.max(overlap[: EARLY + 1])),
        "strict": int(hit is not None),
        "ticks": len(overlap) - 1,
        "stopped": 0,
        "rerun": int(rerun),
        "original_return_iou": row["return_iou"],
        "original_strict": row["strict"],
        "if_stopped_iou": truncated,
        "first_hit": hit,
        "best_frame": evidence["best_frame"],
    }


def extend_panel(panel, report, cases, rule, folder):
    """Replace entire batches and reject any missing, mismatched or short traces."""
    plan = reported.read(folder / "plan.json")
    if plan["benchmark"] != report["december"]:
        raise ValueError("different benchmark")
    signature = horizon.loop.hash_file(Path(horizon.__file__))
    planned = {}
    for job in plan["jobs"]:
        for cond, seed in job["batches"]:
            key = (job["checkpoint"], cond, seed)
            if key in planned:
                raise ValueError(f"duplicate batch {key}")
            planned[key] = job["sha256"]
    for policy, rows in panel.items():
        for cond, level in LEVELS.items():
            for seed, src in zip(
                report["seeds"], report["sources"][policy][cond], strict=True
            ):
                ck = Path(src).name
                indices = [
                    i
                    for i, r in enumerate(rows)
                    if r["condition"] == level and r["seed"] == seed
                ]
                if len(indices) != 20 or [rows[i]["position"] for i in indices] != list(
                    range(20)
                ):
                    raise ValueError("unexpected batch size or order")
                hashes = planned.pop((ck, cond, seed), None)
                if hashes is None:
                    # load() already validated every frame against poses and joints.
                    for i in indices:
                        r = rows[i]
                        if r["ticks"] != 1500:
                            raise ValueError(
                                f"expected a fresh batch for {ck}/{cond}/{seed}"
                            )
                        rows[i] = dict(
                            r,
                            rerun=0,
                            original_return_iou=r["return_iou"],
                            original_strict=r["strict"],
                            if_stopped_iou=r["return_iou"],
                            first_hit=r["ticks"] if r["strict"] else None,
                        )
                    continue
                if (
                    ck == Path(report["sources"][policy]["hard"][0]).name
                    and hashes != report["december_hashes"][policy]
                ):
                    raise ValueError(f"changed policy weights for {policy}")
                out = folder / "rollouts" / str(seed)
                batch = out / ck / cond
                expected = {
                    "benchmark": plan["benchmark"],
                    "checkpoint": ck,
                    "sha256": hashes,
                    "seed": seed,
                    "condition": cond,
                    "horizon": 1500,
                    "early_stop": False,
                    "runner": signature,
                }
                if (
                    reported.read(batch / "run.json") != expected
                    or len(list(batch.glob("*.npz"))) != 20
                ):
                    raise ValueError(f"wrong full-horizon inputs for {batch}")
                for i, case in zip(indices, cases[cond], strict=True):
                    entry = dict(case, id=f"{ck}/{cond}/{case['position']:02d}.npz")
                    overlap, y, _, _, budget = reported.rank.score.read_trajectory(
                        out, entry, horizon.horizon_rule(rule), None
                    )
                    if len(overlap) != budget + 1 or budget != 1500:
                        raise ValueError(f"truncated rollout {entry['id']}")
                    rows[i] = rescored(rows[i], overlap, y, rule, True)
    if planned:
        raise ValueError(f"unused batches {list(planned)}")


def metrics(records, cutoff):
    a = np.array([r["return_iou"] for r in records])
    b = np.array([r["early_iou"] for r in records])
    y = a >= cutoff
    points, auc = roc(b, y)
    results = {
        "n": len(a),
        "strict_hits": int(y.sum()),
        "strict_sr": float(y.mean()),
        "auc": float(a.mean()),
        "auc_to_stop": float(np.minimum(a, cutoff).mean()),
        "early_roc_auc": auc,
        "early_stops": sum(r["stopped"] for r in records),
    }
    if "if_stopped_iou" in records[0]:
        trunc = np.array([r["if_stopped_iou"] for r in records])
        if np.any(trunc > a) or not np.array_equal(
            np.minimum(trunc, cutoff), np.minimum(a, cutoff)
        ):
            raise ValueError(
                "truncating at first success changed results below the cutoff"
            )
        results.update(
            rerun_n=sum(r["rerun"] for r in records),
            original_auc=float(np.mean([r["original_return_iou"] for r in records])),
            strict_outcomes_changed=sum(
                r["strict"] != r["original_strict"] for r in records
            ),
            auc_if_stopped=float(trunc.mean()),
            auc_gain=float((a - trunc).mean()),
        )
    return results, points


def bootstrap(panel):
    """Paired bootstrap of seeds and reset IDs, keeping all four conditions."""
    rng = np.random.default_rng(428)
    k, n = 5000, len(panel)
    scores = np.array([[r["return_iou"] for r in rows] for rows in panel.values()])
    scores = scores.reshape(n, len(LEVELS), -1, 20).mean(axis=1)
    n_seeds = scores.shape[1]
    seeds = rng.integers(n_seeds, size=(k, n_seeds))
    pos = rng.integers(20, size=(k, 20))
    values = scores[:, seeds[:, :, None], pos[:, None, :]].mean(axis=(-2, -1))
    winners = values == values.max(axis=0)
    support = (winners / winners.sum(axis=0)).mean(axis=1)
    order = np.argsort(-scores.mean(axis=(1, 2)))
    first, second = order[:2]
    delta = values[first] - values[second]
    return {
        "draws": k,
        "win_share": dict(zip(panel, support.tolist(), strict=True)),
        "first": list(panel)[first],
        "second": list(panel)[second],
        "delta_ci": np.percentile(delta, [2.5, 97.5]).tolist(),
    }


def write_csv(path, rows):
    rows = list(rows)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compute(panel, labels, rule, dest):
    dest.mkdir(exist_ok=True, parents=True)
    cutoff = rule["iou_threshold"]
    stats = {}
    ranked, vertices = [], []
    for cond in (ALL, *LEVELS.values()):
        group = {}
        for key, rows in panel.items():
            items = [r for r in rows if cond == ALL or cond == r["condition"]]
            scores = [r["return_iou"] for r in items]
            details, points = metrics(items, cutoff)
            group[key] = details
            for metric, path in [
                ("success_vs_iou", survival(scores)),
                ("early_roc", points),
            ]:
                if path is None:
                    continue
                vertices.extend(
                    {
                        "curve": metric,
                        "level": cond,
                        "policy": labels[key][0],
                        "x": float(x),
                        "y": float(y),
                    }
                    for x, y in path
                )
        for metric in ("auc", "auc_to_stop", "early_roc_auc"):
            for row in group.values():
                value = row[metric]
                row["rank_" + metric] = (
                    None
                    if value is None
                    else 1
                    + sum(
                        d[metric] is not None and d[metric] > value
                        for d in group.values()
                    )
                )
        for key in sorted(group, key=lambda k: group[k]["rank_auc"]):
            ranked.append(
                {
                    "level": cond,
                    "policy": labels[key][0],
                    "recipe": labels[key][1],
                    **group[key],
                }
            )
        stats[cond] = group
    write_csv(dest / "rankings.csv", ranked)
    write_csv(dest / "curves.csv", vertices)
    write_csv(
        dest / "trials.csv",
        ({"policy": labels[k][0], **r} for k, rows in panel.items() for r in rows),
    )
    payload = {
        "rule": rule,
        "early_ticks": EARLY,
        "labels": labels,
        "scores": stats,
        "bootstrap": bootstrap(panel),
        "trials": {
            key: [[r["return_iou"], r["early_iou"]] for r in rows]
            for key, rows in panel.items()
        },
    }
    (dest / "data.json").write_text(
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
    )
    return payload


def plot_full(data, dest):
    """Put the ranked AUC and effect of stopping next to the full sweep."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    stats = data["scores"][ALL]
    order = sorted(stats, key=lambda k: stats[k]["rank_auc"])
    threshold = data["rule"]["iou_threshold"]
    ink, muted, grid = "#182C40", "#516072", "#DFE6EB"
    featured = dict(zip(order[:2], ["#007568", "#C65B0F"]))
    if "Ours" in stats:
        featured.setdefault("Ours", "#455DB6")
    fig = Figure(figsize=(13.6, 7.1), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(
        0.066,
        0.916,
        "Push T   /   Full-horizon simulation",
        size=21,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.066,
        0.864,
        f"{len(order)} policies   ·   {stats[order[0]]['n']} rollouts per policy"
        "   ·   Four equally weighted conditions   ·   1,500 steps per rollout",
        size=11,
        color=muted,
    )
    ax = fig.add_axes((0.066, 0.186, 0.438, 0.555))
    ax.set_title(
        "Success by IoU cutoff",
        loc="left",
        weight="bold",
        color=ink,
        pad=14,
        fontsize=14,
    )
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_xlabel("IoU cutoff", color=ink, labelpad=7, size=11)
    ax.set_ylabel("Success rate", color=ink, labelpad=7, size=11)
    ax.set_axisbelow(True)
    ax.grid(color=grid, linewidth=0.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=muted, length=0, pad=6)
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.axvline(threshold, ls="--", color=muted, linewidth=1)
    ax.text(
        threshold - 0.015,
        0.944,
        f"Reference {threshold:.2f}",
        ha="right",
        color=muted,
        size=10,
    )
    lines = {}
    for k in reversed(order):
        values = np.asarray(data["trials"][k])[:, 0]
        x, y = survival(values).T
        (lines[k],) = ax.plot(
            x,
            y,
            color=featured.get(k, "#BBC8D2"),
            linewidth=2 if k in featured else 1,
            zorder=4 if k in featured else 2,
            label=data["labels"][k][0],
        )
    ax.legend(
        handles=[lines[k] for k in featured],
        loc="upper right",
        fontsize=10,
        labelcolor=ink,
        edgecolor="none",
    )
    table = fig.add_axes((0.55, 0.16, 0.425, 0.63))
    table.set(xlim=(0, 1), ylim=(0, len(order) + 1.5))
    table.set_axis_off()
    columns = [
        (0.032, "#"),
        (0.082, "Policy"),
        (0.552, "Full AUC"),
        (0.792, "At first hit"),
        (0.994, "Gain"),
    ]
    for x, label in columns:
        table.text(
            x,
            len(order) + 0.98,
            label,
            ha="left" if label == "Policy" else "right",
            va="center",
            size=10.5,
            color=ink,
            weight="bold",
        )
    for i, k in enumerate(order):
        row = stats[k]
        center = len(order) - i
        table.axhline(center + 0.5, color=grid, linewidth=0.8)
        table.scatter(
            [0.059], [center], color=featured.get(k, "#BBC8D2"), s=18, edgecolors="none"
        )
        entry = (
            row["rank_auc"],
            data["labels"][k][0],
            f"{row['auc']:.4f}",
            f"{row['auc_if_stopped']:.4f}",
            f"{row['auc_gain']:+.4f}",
        )
        for j, ((x, _), label) in enumerate(zip(columns, entry, strict=True)):
            table.text(
                x,
                center,
                label,
                ha="left" if j == 1 else "right",
                va="center",
                size=10.5,
                weight="bold" if j == 2 else "normal",
                color=ink if j in (1, 2) else muted,
            )
    fig.text(
        0.066,
        0.039,
        f"Each rollout contributes its best IoU while end-effector Y ≥ {data['rule']['min_eef_y_m']:.2f} m."
        "\nAUC averages those values across all rollouts.",
        size=10,
        color=muted,
    )
    fig.text(
        0.55,
        0.039,
        f"Gain compares the full trace with the same trace cut at its first"
        f"\nsimultaneous left return and IoU ≥ {threshold:.2f}.",
        size=10,
        color=muted,
    )
    fig.savefig(dest / "iou.png", dpi=180)


def plot_png(data, dest):
    """Render the pooled curves from data.json, including the observed tail."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    stats = data["scores"][ALL]
    if "auc_if_stopped" in next(iter(stats.values())):
        return plot_full(data, dest)
    cutoff = data["rule"]["iou_threshold"]
    ranking = sorted(stats, key=lambda k: stats[k]["rank_auc"])
    featured = dict(zip(ranking[:2], ["#007361", "#C15B13"]))
    featured["Ours"] = "#4258AF"
    ink, muted, gray = "#172B40", "#516173", "#B7C2CD"
    fig = Figure(figsize=(13.6, 6.6), facecolor="white")
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.068, right=0.975, top=0.765, bottom=0.20, wspace=0.23)
    fig.text(
        0.068,
        0.915,
        "Push T   /   Simulated policy comparison",
        size=21,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.068,
        0.86,
        f"{len(stats)} policies   ·   {stats[ranking[0]]['n']} trials per policy"
        "   ·   All four conditions pooled   ·   Highlighted curves show the top two by observed area and Ours",
        size=11,
        color=muted,
    )
    for ax, title, xlabel, ylabel in [
        (left, "Observed success by IoU cutoff", "IoU cutoff", "Success rate"),
        (
            right,
            "ROC for predicting later success",
            "False positive rate",
            "True positive rate",
        ),
    ]:
        ax.set_title(title, loc="left", pad=12, weight="bold", fontsize=14, color=ink)
        ax.set_xlabel(xlabel, color=ink, fontsize=11, labelpad=7)
        ax.set_ylabel(ylabel, color=ink, fontsize=11, labelpad=7)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.tick_params(colors=muted, length=0, pad=6)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_axisbelow(True)
        ax.grid(color="#E2E8EE", lw=0.8)
        ax.spines[:].set_visible(False)
    right.xaxis.set_major_formatter(PercentFormatter(1, 0))
    left.axvspan(cutoff, 1, color="#F5F7FA", zorder=-1)
    left.axvline(cutoff, color=muted, ls="--", lw=1.2)
    left.text(
        cutoff - 0.016, 0.94, f"Stop at {cutoff:.2f}", ha="right", color=muted, size=10
    )
    right.plot([0, 1], [0, 1], ls="--", color=muted, lw=1.2)
    for key in reversed(ranking):
        scores, early = np.array(data["trials"][key]).T
        roc_path, _ = roc(early, scores >= cutoff)
        for ax, path in [(left, survival(scores)), (right, roc_path)]:
            if path is not None:
                ax.plot(
                    *path.T,
                    color=featured.get(key, gray),
                    lw=1.9 if key in featured else 1,
                    zorder=4 if key in featured else 2,
                )
    for ax, metric, loc in [
        (left, "auc", "upper right"),
        (right, "early_roc_auc", "lower right"),
    ]:
        handles = [
            Line2D(
                [],
                [],
                color=color,
                lw=2.6,
                label=f"{data['labels'][k][0]}   {stats[k][metric]:.4f}",
            )
            for k, color in featured.items()
        ]
        handles.append(
            Line2D(
                [],
                [],
                color=gray,
                lw=1.6,
                label=f"Other {len(stats) - len(featured)} policies",
            )
        )
        ax.legend(
            handles=handles,
            loc=loc,
            title="Area under curve",
            fontsize=10,
            title_fontsize=10,
            alignment="left",
            labelcolor=ink,
            edgecolor="none",
            framealpha=0.96,
            borderpad=0.8,
        )
    fig.text(
        0.068,
        0.047,
        f"Requires end-effector y ≥ {data['rule']['min_eef_y_m']:.2f} m. "
        "Early stopping limits\nobserved success above the stop cutoff.",
        color=muted,
        size=10,
    )
    fig.text(
        right.get_position().x0,
        0.047,
        f"Peak IoU in the first {data['early_ticks'] / 15:g} s predicts later success at IoU ≥ {cutoff:.2f}."
        "\nThe dashed diagonal represents chance.",
        color=muted,
        size=10,
    )
    fig.savefig(dest / "iou.png", dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--full-horizon", type=Path, help="folder with plan.json and rollouts/"
    )
    args = parser.parse_args()
    output = args.output or (args.full_horizon or args.summary.parent) / "iou"
    panel, labels, rule = load(args.summary, args.full_horizon)
    result = compute(panel, labels, rule, output)
    plot_png(result, output)
    print(
        sum(len(rows) for rows in panel.values()),
        "verified rollouts",
        result["bootstrap"],
    )


if __name__ == "__main__":
    main()
