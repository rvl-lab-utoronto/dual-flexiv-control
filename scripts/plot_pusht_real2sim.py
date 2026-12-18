"""Draw held-out replay errors and matched observation examples from a frozen fit."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dual_flexiv_control.real2sim.pusht import benchmark, policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/real2sim/pusht"))
    args = parser.parse_args()
    manifest = benchmark.current(args.output)
    folder = args.output / "replays" / manifest["revision"] / "test"
    report = json.loads((folder / "report.json").read_text())
    colors = ["#15695A", "#7E8794"]
    ink = "#162E3A"
    fig = plt.figure(figsize=(13, 8), facecolor="#F8FAF9")
    fig.text(0.055, 0.925, "Push T   /   Jeju hardware replay", color=ink, size=23, weight="bold")
    total = report["overall"]
    fig.text(
        0.055,
        0.875,
        f"{total['episodes']} held-out episodes     •     {total['with_windows']} with usable windows"
        f"     •     {total['command']['n']:,} two-second forecasts",
        size=12,
        color="#49626C",
    )
    # Separate substantial motion from misses and stationary periods.
    segments = []
    for e in report["episodes"]:
        with np.load(folder / e["file"]) as z:
            segments.append(
                np.column_stack(
                    [
                        np.linalg.norm(z[k][:, :2] - z["actual"][:, :2], axis=1)
                        for k in ("command", "persistence")
                    ]
                )
            )
    distances = np.concatenate(segments) * 1000
    moving = distances[distances[:, 1] > 10]
    ax = fig.add_axes([0.055, 0.495, 0.415, 0.255], facecolor="none")
    ax.set_title(
        "Mean position error after two seconds", loc="left", color=ink, weight="bold", pad=17
    )
    rows = [("All windows", distances), ("T moved over 10 mm", moving)]
    for i, (label, values) in enumerate(rows):
        y = 2 - i
        ax.text(0, y + 0.28, f"{label}   ·   {len(values):,}", color=ink, size=10, weight="bold")
        for j, v in enumerate(values.mean(axis=0)):
            ax.barh(y - j * 0.25, v, color=colors[j], height=0.19)
            ax.text(v + 0.65, y - j * 0.25, f"{v:.1f} mm", va="center", size=10, color=ink)
    ax.set_xlim(0, distances.mean(axis=0).max() + moving.mean(axis=0).max())
    ax.set_ylim(0.52, 2.45)
    ax.axis("off")
    for x, c, label in zip(
        [0.055, 0.23], colors, ["■  Joint commands", "■  T held still"], strict=True
    ):
        fig.text(x, 0.465, label, color=c, size=11, weight="bold")

    fig.text(0.53, 0.78, "Tracking coverage by condition", weight="bold", size=12, color=ink)
    for x, label in zip(
        [0.53, 0.69, 0.805, 0.896], ["Condition", "Episodes¹", "Windows", "Error"], strict=True
    ):
        fig.text(x, 0.735, label, size=10, color="#49626C")
    for i, k in enumerate(["default", "easy", "medium", "hard"]):
        if k not in report["conditions"]:
            continue
        v = report["conditions"][k]
        n = v["command"]["n"] if v["command"] else 0
        values = [
            k.replace("_", " ").title(),
            f"{v['with_windows']} / {v['episodes']}",
            str(n),
            f"{v['command']['xy_mm']:.1f} mm" if n >= 10 else "Sparse",
        ]
        for x, label in zip([0.53, 0.69, 0.805, 0.896], values, strict=True):
            fig.text(x, 0.685 - i * 0.053, label, color=ink if n >= 10 else "#A04F26", size=11)
    fig.text(
        0.53, 0.459, "¹ Episodes with usable forecasts / all episodes", color="#49626C", size=10
    )

    fig.text(0.055, 0.385, "Matched visual trials", size=13, weight="bold", color=ink)
    fig.text(
        0.255,
        0.385,
        "Same reset and physics, with synthetic RGB observations",
        size=11,
        color="#49626C",
    )
    case = next(
        e
        for e in manifest["episodes"]
        if e["split"] == "test" and e["condition"] == "default" and e["position"] == 16
    )
    names = ["default", "easy", "medium", "hard"]
    for i, variant in enumerate(policy.sweep_cases(manifest, [case], names)):
        ax = fig.add_axes([0.055 + i * 0.226, 0.145, 0.217, 0.20])
        ax.imshow(policy.Environment(manifest, variant, rgb=True).observe()["rgb"])
        ax.set_axis_off()
        fig.text(0.055 + i * 0.226, 0.122, names[i].title(), color=ink, weight="bold", size=11)
    full = total["full_command"]
    fig.text(
        0.055,
        0.048,
        f"Long replays drifted to {full['xy_mm'] / 10:.1f} cm mean endpoint error "
        f"across {full['n']} episodes. Visual trials approximate the camera and lighting.",
        color="#49626C",
        size=11,
    )
    fig.savefig(folder / "overview.png", dpi=150)


if __name__ == "__main__":
    main()
