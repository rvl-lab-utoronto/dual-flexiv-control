"""Measure sensitivity to simulated tip paths leaving the hardware training range."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_pusht_candidates as summary

from dual_flexiv_control.real2sim.pusht import geometry, identify, policy
from dual_flexiv_control.real2sim.pusht.closed_loop.partition import partition


def limits(root, training):
    """Bounding box of registered tip centers observed on the tuning hardware."""
    extremes = []
    for case in training["episodes"]:
        env = policy.Environment(training, case)
        with np.load(root / "observations" / case["file"]) as obs:
            xy = identify.transform(
                geometry.forward(obs["q"], env.extension)[:, :2], env.correction
            )
        extremes.extend([xy.min(0), xy.max(0)])
    return np.min(extremes, 0), np.max(extremes, 0)


def before_exit(a, y, xy, lower, upper):
    outside = np.flatnonzero(np.any((xy < lower) | (xy > upper), axis=1))
    if not len(outside):
        return a, y, False
    if outside[0] == 0:
        raise ValueError("start lies outside observed workspace")
    return a[: outside[0]], y[: outside[0]], True


def audit(root, report, output):
    base = root / "closed_loop" / report["revision"]
    frozen = summary.read(base / "ranking/stable.json")
    if (
        summary.rank.digest(frozen) != report["frozen"]
        or frozen["model"]["recipe"] != "area"
    ):
        raise ValueError("expected the frozen mean peak IoU estimator")
    _, bank, rule, _, reference = summary.reference(base, frozen)
    m = partition(
        summary.read(root / "snapshots" / base.name / "manifest.json"), "train"
    )
    lower, upper = limits(root, m)
    seeds = report["seeds"]
    groups = {
        summary.REFERENCE: [
            base / "panels" / name / reference["checkpoint"]
            for name in frozen["train_runs"]
        ]
    }
    for name, item in report["candidates"].items():
        groups[name] = [
            base / "candidates" / f"{item['run']}-{s}" / name for s in seeds
        ]
    labels = {
        (r["policy"], r["condition"]): {
            k: r[k] for k in ("method", "variant", "level") if k in r
        }
        for r in report["rows"]
        if r["seed"] == "pooled"
    }
    result = []
    for name in report.get("sources", groups):
        for cond in summary.CONDITIONS:
            paths = (
                [base / d for d in report["sources"][name][cond]]
                if "sources" in report
                else groups[name]
            )
            actual = []
            for path in paths:
                for e in bank[cond]:
                    with np.load(
                        path / cond / f"{e['position']:02d}.npz", allow_pickle=False
                    ) as z:
                        env = policy.Environment(m, e)
                        tip = identify.transform(
                            geometry.forward(z["q"], env.extension)[:, :2],
                            env.correction,
                        )
                        if not np.isfinite(tip).all() or not np.allclose(
                            tip, z["tip"], atol=1e-7
                        ):
                            raise ValueError(
                                f"tip reconstruction differs at {path} {cond} {e['position']}"
                            )
                        a, y, hit = before_exit(z["ious"], z["eef"], tip, lower, upper)
                        features = summary.ranking.features(a, y, rule, e["budget"])
                        actual.append((hit, np.min(tip[:, 0]) < 0, features))
            panel = {
                (name, cond): np.stack([f for _, _, f in actual]).reshape(
                    len(seeds), 20, -1
                )
            }
            result.append(
                {
                    **labels[name, cond],
                    "policy": name,
                    "condition": cond,
                    "n": len(actual),
                    "left_box": int(sum(hit for hit, _, _ in actual)),
                    "negative_x": int(sum(flag for _, flag, _ in actual)),
                    "strict_before_exit": float(panel[name, cond][..., 0].mean()),
                    "predicted_before_exit": float(
                        summary.ranking.predict(panel, (name, cond), report["model"])
                    ),
                }
            )
    print("Hardware XY bounds (m)", lower, upper)
    for name in report.get("sources", groups):
        rows = [r for r in result if r["policy"] == name]
        print(
            name,
            sum(r["left_box"] for r in rows),
            sum(r["negative_x"] for r in rows),
            round(np.mean([r["strict_before_exit"] for r in rows]), 4),
            round(np.mean([r["predicted_before_exit"] for r in rows]), 4),
        )
    summary.rank.write(
        output, {"lower_xy": lower.tolist(), "upper_xy": upper.tolist(), "rows": result}
    )
    with output.with_suffix(".csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument(
        "--root",
        type=Path,
        default=summary.candidates.loop.BASE / "outputs/real2sim/pusht",
    )
    args = parser.parse_args()
    audit(
        args.root,
        summary.read(args.summary),
        args.summary.with_name("workspace-audit.json"),
    )
