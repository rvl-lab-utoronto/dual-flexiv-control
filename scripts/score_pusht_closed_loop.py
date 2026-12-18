"""Score complete Jeju simulation cells against human labels at matching resets."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from dual_flexiv_control.real2sim.pusht import geometry, success
from dual_flexiv_control.real2sim.pusht.closed_loop.data import groups
from dual_flexiv_control.real2sim.pusht.closed_loop.partition import partition

CONDITIONS = ("nominal", "easy", "medium", "hard")
LABELS = {
    "ae1d": "DROID 222",
    "cba3": "All327",
    "bbe7": "New122",
    "8277": "NoAux",
    "6a67": "Relit",
    "bf71": "BGRoom",
    "7fe2": "RoboEngine",
    "6530": "ViAugFT",
}


def pearson(x, y):
    if len(x) < 2 or not np.ptp(x) or not np.ptp(y):
        return None
    return float(np.corrcoef(x, y)[0, 1])


def mmrv(real, sim):
    """SIMPLER, eqs. 1–2. Average each policy's largest misordered real SR gap."""
    x, y = np.asarray(real), np.asarray(sim)
    if len(x) < 2:
        return None
    violation = (x[:, None] < x) != (y[:, None] < y)
    return float((violation * np.abs(x[:, None] - x)).max(axis=1).mean())


def compare(cells):
    if not cells:
        return {"n": 0, "r": None, "mmrv": None}
    x = np.array([r["human_sr"] for r in cells])
    y = np.array([r["sim_sr"] for r in cells])
    return {
        "n": len(x),
        "r": pearson(x, y),
        "mmrv": mmrv(x, y),
        "mean_human_sr": float(x.mean()),
        "mean_sim_sr": float(y.mean()),
        "mae": float(np.abs(y - x).mean()),
        "bias": float((y - x).mean()),
    }


def summarize(cells):
    # Compare one SR per policy after pooling its available conditions.
    by_policy = defaultdict(list)
    for c in cells:
        by_policy[c["dataset"]].append(c)
    pooled = []
    for dataset, rows in by_policy.items():
        pooled.append(
            {
                "dataset": dataset,
                "policy": rows[0]["policy"],
                "n": sum(r["n"] for r in rows),
                **{k: np.mean([r[k] for r in rows]) for k in ["human_sr", "sim_sr"]},
            }
        )
    by_condition = {}
    within = []
    for condition in CONDITIONS:
        subset = [r for r in cells if r["condition"] == condition]
        stats = compare(subset)
        by_condition[condition] = stats
        if len(subset) < 2:
            continue
        for row in subset:
            within.append(
                {k: row[k] - stats["mean_" + k] for k in ["human_sr", "sim_sr"]}
            )
    drops = {}
    for cond in CONDITIONS[1:]:
        pairs = []
        for rows in by_policy.values():
            grouped = {row["condition"]: row for row in rows}
            if "nominal" in grouped and cond in grouped:
                pairs.append(
                    {
                        k: grouped["nominal"][k] - grouped[cond][k]
                        for k in ("human_sr", "sim_sr")
                    }
                )
        if pairs:
            drops[cond] = {
                "n": len(pairs),
                "human": float(np.mean([p["human_sr"] for p in pairs])),
                "sim": float(np.mean([p["sim_sr"] for p in pairs])),
                "mae": float(
                    np.mean([abs(p["human_sr"] - p["sim_sr"]) for p in pairs])
                ),
            }
    return {
        "matched_drops_from_nominal": drops,
        "policy_condition": compare(cells),
        "pooled_policies": compare(pooled),
        "condition_centered_r": compare(within)["r"],
        "by_condition": by_condition,
        # Leave out a whole policy at a time so all its conditions move together.
        "r_without_policy": {
            row["policy"]: compare(
                [c for c in cells if c["dataset"] != row["dataset"]]
            )["r"]
            for row in pooled
        },
        "by_split": {
            k: compare([c for c in cells if c["split"] == k])
            for k in ["train", "val", "test"]
        },
        "held_out": compare([c for c in cells if c["split"] != "train"]),
        "trials": sum(c["n"] for c in cells),
        **{
            k: sum(c[k] for c in cells)
            for k in [
                "human_successes",
                "sim_successes",
                "placed",
                "tp",
                "fp",
                "fn",
                "tn",
            ]
        },
    }, pooled


def phase(iou, y, rule):
    """Trace diagnostic only. Missing camera poses cannot establish alignment."""
    placed = np.flatnonzero(np.asarray(iou) >= rule["iou_threshold"])
    if not len(placed):
        return "no_observed_placement"
    if success.passed(iou, y, rule):
        return "simultaneous_hit"
    if np.any(np.asarray(y)[placed[0] :] >= rule["min_eef_y_m"]):
        return "return_without_observed_alignment"
    return "no_return_after_placement"


def phase_report(root, manifest, trials):
    from collections import Counter

    by_id = {e["id"]: e for e in manifest["episodes"]}
    rule = manifest["scoring"]["rules"]["calibrated"]
    counts = defaultdict(Counter)
    for row in trials:
        e = by_id[row["id"]]
        with np.load(root / "observations" / e["file"]) as z:
            overlap = success.overlaps(z["pose"], e["goal"], z["confidence"] >= 0.72)
            row["camera_phase"] = phase(overlap, z["eef_y_m"], rule)
            # Compare placement precision only up to the first simultaneous hit.
            # The simulator stops there while hardware may log extra frames.
            hit = success.evidence(overlap, z["eef_y_m"], rule)["first_success_frame"]
            observed = overlap[: None if hit is None else hit + 1]
            row["camera_peak_iou"] = (
                float(np.nanmax(observed)) if np.isfinite(observed).any() else None
            )
        for k in ("camera_phase", "sim_phase"):
            counts[k][row[k]] += 1
    # Hold the set of starts fixed when comparing returns. Counting just
    # successes / placements in each domain can mix very different trials.
    common = [
        r
        for r in trials
        if r["camera_phase"] != "no_observed_placement" and r["placed"]
    ]
    breakdown = {}
    for key in CONDITIONS:
        sample = [r for r in trials if r["condition"] == key]
        if not sample:
            continue
        breakdown[key] = {"n": len(sample)}
        for label, peak in [("camera", "camera_peak_iou"), ("sim", "peak_iou")]:
            breakdown[key][label] = dict(Counter(r[label + "_phase"] for r in sample))
            breakdown[key][label]["ever_iou_080"] = sum(
                r[peak] is not None and r[peak] >= 0.8 for r in sample
            )
    return {
        **counts,
        "by_condition": breakdown,
        "placed_in_both": {
            "n": len(common),
            "camera_hits": sum(r["camera_phase"] == "simultaneous_hit" for r in common),
            "sim_hits": sum(r["sim_phase"] == "simultaneous_hit" for r in common),
            "human_successes": sum(bool(r["human"]) for r in common),
        },
    }


def read_trajectory(out, e, rule, limit):
    """Verify a complete closed-loop trace independent of any hardware outcome."""
    with np.load(out / e["id"], allow_pickle=False) as z:
        budget = min(limit or e["budget"], e["budget"])
        if z["case"].item() != e["id"] or z["budget"].item() != budget:
            raise ValueError(f"mismatched trial {e['id']}")
        q, poses, tip = z["q"], z["pose"], z["tip"]
        n = len(q)
        if (
            not 1 <= n <= budget + 1
            or q.shape != (n, 7)
            or poses.shape != (n, 3)
            or tip.shape != (n, 2)
            or z["ious"].shape != (n,)
            or z["eef"].shape != (n,)
            or not all(np.isfinite(a).all() for a in (q, poses, tip))
        ):
            raise ValueError(f"invalid evidence {e['id']}")
        if not (
            np.allclose(q[0], e["q0"])
            and np.allclose(poses[0], e["initial"])
            and np.allclose(z["goal"], e["goal"])
        ):
            raise ValueError(f"reset mismatch {e['id']}")
        # Independently recompute both observables from the saved trajectory.
        y = geometry.forward(q, 0.0)[:, 1]
        iou = success.overlaps(poses, np.asarray(e["goal"]))
        if not (
            np.isfinite(iou).all()
            and np.isfinite(y).all()
            and np.allclose(iou, z["ious"])
            and np.allclose(y, z["eef"])
        ):
            raise ValueError(f"invalid evidence {e['id']}")
        evidence = success.evidence(iou, y, rule)
        hit = evidence["first_success_frame"]
        if len(iou) - 1 != (budget if hit is None else hit) or len(iou) > budget + 1:
            raise ValueError(f"unexpected stopping time {e['id']}")
        return iou, y, tip, evidence, budget


def read_trial(out, e, rule, limit):
    iou, y, tip, evidence, budget = read_trajectory(out, e, rule, limit)
    hit = evidence["first_success_frame"]
    return {
        "id": e["id"],
        "position": e["position"],
        "initial_source": e.get("initial_source", "unknown"),
        "human": e["success"],
        "sim": hit is not None,
        "sim_phase": phase(iou, y, rule),
        "min_tip_x_m": float(tip[:, 0].min()),
        "placed": bool(np.max(iou) >= rule["iou_threshold"]),
        "peak_iou": float(np.max(iou)),
        "budget": budget,
        "executed": len(iou) - 1,
        **rule,
        **evidence,
    }


def evaluate(plan, out, rule, limit, partial):
    trials = []
    cells = []
    for (dataset, condition), g in plan.items():
        cases = g["cases"]
        if not all((out / e["id"]).exists() for e in cases):
            if partial:
                continue
            raise ValueError(f"incomplete cell {dataset} {condition}")
        settings = g["settings"]
        ckpt = settings["checkpoint"]
        common = {
            "dataset": dataset,
            "checkpoint": ckpt,
            "policy": LABELS.get(ckpt[:4], ckpt),
            "condition": condition,
            "camera": settings["camera"],
            "split": cases[0]["split"],
        }
        rows = [{**common, **read_trial(out, e, rule, limit)} for e in cases]
        x = np.array([r["human"] for r in rows], bool)
        y = np.array([r["sim"] for r in rows], bool)
        cells.append(
            {
                **common,
                "n": len(rows),
                "human_successes": int(x.sum()),
                "sim_successes": int(y.sum()),
                "human_sr": float(x.mean()),
                "sim_sr": float(y.mean()),
                "placed": sum(r["placed"] for r in rows),
                "placed_without_return": sum(
                    r["placed"] and not r["sim"] for r in rows
                ),
                "fn_placement": sum(r["human"] and not r["placed"] for r in rows),
                "fn_return": sum(
                    r["human"] and r["placed"] and not r["sim"] for r in rows
                ),
                "tp": int((x & y).sum()),
                "fp": int((~x & y).sum()),
                "fn": int((x & ~y).sum()),
                "tn": int((~x & ~y).sum()),
            }
        )
        trials.extend(rows)
    if not cells:
        raise ValueError("no completed evaluations")
    return cells, trials


def position_sensitivity(trials, draws=5000):
    """Resample matched position indices across all checkpoints and conditions.

    This describes sensitivity to the mix of starts in these 20 slots. It does
    not account for changing policies, sensor fits or the rollout noise seed.
    """
    groups = defaultdict(dict)
    for row in trials:
        cell = groups[(row["condition"], row["dataset"])]
        if row["position"] in cell:
            raise ValueError("duplicate start")
        cell[row["position"]] = row["human"], row["sim"]
    if not groups or any(set(cell) != set(range(20)) for cell in groups.values()):
        raise ValueError("position resampling needs complete 20-trial cells")
    samples = np.array(
        [[cell[i] for i in range(20)] for cell in groups.values()], dtype=float
    )
    weights = (
        np.random.default_rng(42).multinomial(20, np.full(20, 0.05), size=draws) / 20
    )
    real, sim = [weights @ a.T for a in samples.transpose(2, 0, 1)]

    def measure(x, y):
        x = x - x.mean(1, keepdims=True)
        y = y - y.mean(1, keepdims=True)
        denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        ok = denom > 1e-12
        values = np.clip((x * y).sum(1)[ok] / denom[ok], -1.0, 1.0)
        return {
            "defined": len(values),
            "p025_p975": np.quantile(values, [0.025, 0.975]).tolist()
            if len(values)
            else None,
        }

    result = {"draws": draws, "by_condition": {}}
    result["policy_condition"] = measure(real, sim)
    tags = np.array([k for k, _ in groups])
    for condition in CONDITIONS:
        indices = tags == condition
        if not indices.any():
            continue
        result["by_condition"][condition] = measure(real[:, indices], sim[:, indices])
        real[:, indices] -= real[:, indices].mean(1, keepdims=True)
        sim[:, indices] -= sim[:, indices].mean(1, keepdims=True)
    result["condition_centered"] = measure(real, sim)
    return result


def reset_sensitivity(trials):
    """Bound the effect of replacing uncertain resets, keeping all 20 slots."""
    missing = [t for t in trials if t["initial_source"] == "training_position"]
    fixed = sum(t["sim"] for t in trials if t["initial_source"] != "training_position")
    return {
        "training_position_n": len(missing),
        "training_position_human_successes": sum(t["human"] for t in missing),
        "training_position_sim_successes": sum(t["sim"] for t in missing),
        "sim_sr_min": fixed / len(trials),
        "sim_sr_max": (fixed + len(missing)) / len(trials),
    }


def plot(out, cells, metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick

    fig, (ax, table) = plt.subplots(
        1, 2, figsize=(12.4, 6.25), gridspec_kw={"width_ratios": [1.12, 1]}
    )
    fig.subplots_adjust(left=0.074, right=0.98, top=0.817, bottom=0.12, wspace=0.16)
    ink = "#172a3c"
    fig.text(
        0.04,
        0.92,
        "Push T    /    Closed-loop success on Jeju resets",
        fontsize=20,
        weight="bold",
        color=ink,
    )

    def stat(r):
        return "undefined" if r is None else f"{r:.3f}"

    fig.text(
        0.041,
        0.862,
        f"{len(cells)} evaluations   ·   20 starts each   ·   Pearson r = {stat(metrics['policy_condition']['r'])}   ·   Within-condition r = {stat(metrics['condition_centered_r'])}",
        color="#435a70",
        fontsize=12,
    )
    colors = ["#1a66b3", "#008367", "#cf7000", "#af3373"]
    ax.plot([0, 1], [0, 1], color="#99a7b4", ls="--", lw=1, zorder=1)
    ax.set_aspect("equal")
    ax.set(
        xlim=(-0.05, 1.05),
        ylim=(-0.05, 1.05),
        xlabel="Hardware success rate (human labels)",
        ylabel="Closed-loop simulation success rate",
    )
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(mtick.MultipleLocator(0.2))
        axis.set_major_formatter(mtick.PercentFormatter(1))
    ax.grid(color="#e3e9ee", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for k, color in zip(CONDITIONS, colors, strict=True):
        points = [c for c in cells if c["condition"] == k]
        if points:
            ax.scatter(
                [r["human_sr"] for r in points],
                [r["sim_sr"] for r in points],
                s=88,
                c=color,
                edgecolor="white",
                lw=1,
                zorder=3,
            )
    table.set_axis_off()
    table.set(xlim=(0, 1), ylim=(0, 1))
    table.text(
        0, 0.97, "Hardware / simulation   (%)", color=ink, weight="bold", fontsize=12
    )
    names = list(dict.fromkeys(r["policy"] for r in cells))
    for i, name in enumerate(names):
        y = 0.811 - 0.075 * i
        table.text(0, y, name, va="center", color=ink, fontsize=10)
        table.axhline(y - 0.038, color="#dce3eb", lw=0.65)
    for i, (k, color) in enumerate(zip(CONDITIONS, colors, strict=True)):
        x = 0.315 + 0.19 * i
        table.text(
            x,
            0.895,
            k.capitalize(),
            ha="center",
            color=color,
            weight="bold",
            fontsize=10,
        )
        for j, name in enumerate(names):
            row = next(
                (r for r in cells if r["policy"] == name and r["condition"] == k), None
            )
            value = (
                "–"
                if row is None
                else f"{100 * row['human_sr']:.0f} / {100 * row['sim_sr']:.0f}"
            )
            table.text(
                x,
                0.811 - 0.075 * j,
                value,
                ha="center",
                va="center",
                color=color if row else "#b4c0cb",
                fontsize=10,
            )
        r = metrics["by_condition"][k]["r"]
        table.text(
            x,
            0.15,
            "n/a" if r is None else f"{r:.3f}",
            ha="center",
            color=ink,
            weight="bold",
            fontsize=10,
        )
    table.text(0, 0.15, "Pearson r", weight="bold", color=ink, fontsize=10)
    table.text(
        0,
        0.048,
        "Overlapping points share the same rates. Dashes indicate\nconditions outside this cohort. One seed per reset.",
        color="#435a70",
        fontsize=9,
        va="top",
    )
    fig.savefig(out / "scatter.png", dpi=180)
    plt.close(fig)


def placement_diagnostic(cells, trials):
    """Compare rates of ever reaching alignment. Neither rate requires a return."""
    groups = defaultdict(list)
    for row in trials:
        groups[row["dataset"], row["condition"]].append(row)
    for cell in cells:
        rows = groups[cell["dataset"], cell["condition"]]
        cell["camera_placed"] = sum(
            r["camera_phase"] != "no_observed_placement" for r in rows
        )
        cell["camera_placement_rate"] = cell["camera_placed"] / cell["n"]
        cell["sim_placement_rate"] = cell["placed"] / cell["n"]
    rates = np.array(
        [[row["camera_placement_rate"], row["sim_placement_rate"]] for row in cells]
    )
    centered = rates.copy()
    tags = np.array([c["condition"] for c in cells])
    report = {}
    for cond in CONDITIONS:
        idx = tags == cond
        if np.any(idx):
            report[cond] = pearson(*rates[idx].T)
            centered[idx] -= rates[idx].mean(0)
    return {
        "n": len(cells),
        "r": pearson(*rates.T),
        "mae": float(np.abs(rates[:, 0] - rates[:, 1]).mean()),
        "condition_centered_r": pearson(*centered.T),
        "by_condition_r": report,
    }


def plot_stages(out, cells, summary):
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 6.3))
    fig.subplots_adjust(left=0.084, right=0.974, top=0.76, bottom=0.16, wspace=0.22)
    ink = "#172a3c"
    fig.text(
        0.046,
        0.927,
        "Jeju Push T    /    Placement and return",
        color=ink,
        weight="bold",
        size=18,
    )
    labels = [
        (
            "T reaches the target",
            "camera_placement_rate",
            "sim_placement_rate",
            summary["placement_diagnostic"]["r"],
            summary["placement_diagnostic"]["condition_centered_r"],
            "Camera placement rate",
        ),
        (
            "T aligned and arm back on the left",
            "human_sr",
            "sim_sr",
            summary["policy_condition"]["r"],
            summary["condition_centered_r"],
            "Human-labeled success rate",
        ),
    ]

    def fmt(x):
        return "n/a" if x is None else f"{x:.3f}"

    for i, (ax, (title, real, sim, r, centered, xlabel)) in enumerate(
        zip(axes, labels, strict=True)
    ):
        ax.set_aspect("equal")
        ax.set(xlim=(-0.05, 1.05), ylim=(-0.05, 1.05), xlabel=xlabel)
        ax.set_title(title, weight="bold", color=ink, fontsize=12, pad=29)
        ax.text(
            0.5,
            1.026,
            f"Pearson r = {fmt(r)}    ·    Within-condition r = {fmt(centered)}",
            ha="center",
            transform=ax.transAxes,
            color="#435a70",
            fontsize=10,
        )
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(mtick.MultipleLocator(0.2))
            axis.set_major_formatter(mtick.PercentFormatter(1))
        ax.plot([0, 1], [0, 1], color="#99a7b4", ls="--", lw=1)
        ax.grid(color="#e3e9ee")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel(
            "Simulated placement rate" if i == 0 else "Simulated success rate"
        )
        for k, color in zip(
            CONDITIONS, ["#1a66b3", "#008367", "#cf7000", "#af3373"], strict=True
        ):
            subset = [row for row in cells if row["condition"] == k]
            ax.scatter(
                [row[real] for row in subset],
                [row[sim] for row in subset],
                s=85,
                color=color,
                edgecolor="white",
                lw=0.85,
                label=k.capitalize(),
                zorder=3,
            )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.985),
        frameon=False,
        ncol=4,
        columnspacing=1,
        handletextpad=0.3,
    )
    fig.text(
        0.047,
        0.033,
        "Each point represents 20 matched starts. The left panel ignores return. The right panel applies the full success rule in simulation.",
        fontsize=9,
        color="#435a70",
    )
    fig.savefig(out / "stages.png", dpi=165)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--root", type=Path, default=Path("outputs/real2sim/pusht"))
    p.add_argument("--camera", type=Path, default=Path("datasets/jeju_pusht/camera"))
    p.add_argument(
        "--partial", action="store_true", help="only report complete 20-trial cells"
    )
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    revision = json.loads((a.root / "current.json").read_text())["revision"]
    manifest = json.loads(
        (a.root / "snapshots" / revision / "manifest.json").read_text()
    )
    out = a.root / "closed_loop" / revision / a.run
    run = json.loads((out / "run.json").read_text())
    if run["revision"] != revision:
        raise ValueError("wrong snapshot")
    if "partition" in run:
        manifest = partition(manifest, run["partition"])
    cells, trials = evaluate(
        groups(manifest, a.camera),
        out,
        manifest["scoring"]["rules"]["calibrated"],
        run["limit"],
        a.partial,
    )
    summary, policies = summarize(cells)
    summary["position_sensitivity"] = position_sensitivity(trials)
    summary["fallback_sensitivity"] = reset_sensitivity(trials)
    summary["fixed_rule_trace_diagnostics"] = phase_report(a.root, manifest, trials)
    summary["placement_diagnostic"] = placement_diagnostic(cells, trials)
    summary["misses"] = {
        k: sum(c[k] for c in cells)
        for k in ("placed_without_return", "fn_placement", "fn_return")
    }
    if (
        summary["fn"]
        != summary["misses"]["fn_placement"] + summary["misses"]["fn_return"]
    ):
        raise ValueError("inconsistent false negative counts")
    for kind, rows in [
        ("evaluations", cells),
        ("trials", trials),
        ("policies", policies),
    ]:
        with (out / f"{kind}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    summary["run"] = run
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    if a.plot:
        plot(out, cells, summary)
        plot_stages(out, cells, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "run"}, indent=2))


if __name__ == "__main__":
    main()
