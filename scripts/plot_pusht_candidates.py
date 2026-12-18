"""Plot calibrated policy estimates and strict completion on a common Jeju panel."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

LABELS = {
    "π₀.₅": r"$\pi_{0.5}$",
    "01_diff_target_e165": "01   Difficulty · target 1.65",
    "02_omega_lowhigh": "02   ‖ω‖ · low to high",
    "03_diff_lowhigh": "03   Difficulty · low to high",
    "04_omega_highlow": "04   ‖ω‖ · high to low",
    "05_diff_highlow": "05   Difficulty · high to low",
    "06_diff_high": "06   Difficulty · favor high",
    "07_omega_high": "07   ‖ω‖ · favor high",
    "08_auxerr_lowhigh": "08   View error · low to high",
    "09_progress_high": "09   Progress · favor fast",
    "10_diff_low": "10   Difficulty · favor low",
    "11_omega_low": "11   ‖ω‖ · favor low",
}
INK = "#142b43"
MUTED = "#50667a"
TEAL = "#057368"
CONDS = ("nominal", "easy", "medium", "hard", "mean")


def plot(report, output):
    rows = [r for r in report["rows"] if r["seed"] == "pooled"]
    cells = {(r["policy"], r["condition"]): r for r in rows}
    policies = [r["policy"] for r in rows if r["condition"] == "mean"]
    if (
        ("Ours", "mean") not in cells
        or len(cells) != len(policies) * 5
        or len(rows) != len(cells)
    ):
        raise ValueError("expected full four-condition panels and reference")
    designer = "figure" in report
    if designer:
        policies = [p for p in policies if p in report["candidates"] or p == "Ours"]
    policies.sort(key=lambda p: -cells[p, "mean"]["predicted_sr"])
    n = len(policies)
    fig = plt.figure(figsize=(14, 3.75 + 0.66 * n), facecolor="white")
    ax = fig.add_axes(
        (0.025, 1.10 / fig.get_figheight(), 0.95, 0.66 * n / fig.get_figheight())
    )
    ax.set_xlim(0, 14)
    ax.set_ylim(n - 0.5, -0.5)
    ax.axis("off")
    title = fig.get_figheight()
    fig.text(
        0.035,
        1 - 0.54 / title,
        "Jeju Push T    /    Curriculum sweep",
        size=21,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        1 - 1.00 / title,
        "Estimated hardware success is shown in bold. The smaller number is strict simulation success with the left return.",
        size=11.3,
        color=MUTED,
    )
    fig.text(
        0.035,
        1 - 1.34 / title,
        "20 matched starts per condition   ·   2 policy seeds   ·   Equal weight across four conditions",
        size=10.5,
        color=MUTED,
    )
    xs = np.arange(5) * 1.16 + 4.05
    x0 = 11.65
    extent = max(
        abs(100 * r[k])
        for r in rows
        if r["condition"] == "mean" and r["policy"] in policies
        for k in ("delta_interval_low", "delta_interval_high")
    )
    bound = max(5, 5 * np.ceil(extent / 5))
    scale = 1.53 / bound

    def label(x, y, s, fontsize=10, color=INK, bold=False, align="center"):
        ax.text(
            x,
            y,
            s,
            ha=align,
            va="center",
            fontsize=fontsize,
            color=color,
            weight="bold" if bold else "normal",
            clip_on=False,
        )

    label(0.07, -0.97, "Curriculum variant", 11, bold=True, align="left")
    for x, name in zip(xs, CONDS, strict=True):
        label(
            x,
            -0.97,
            cells["Ours", name].get("level", name.capitalize()),
            10.5,
            bold=True,
        )
    label(x0, -1.19, "Estimated mean vs Ours", 10.5, bold=True)
    for tick in (-bound, 0, bound):
        label(x0 + scale * tick, -0.78, f"{tick:+g} pp" if tick else "0", 9, MUTED)
    ax.axvline(x0, color="#adbeca", lw=1.1, ls=(0, (3, 2)), zorder=1)
    for i, p in enumerate(policies):
        ref = p == "Ours"
        ax.add_patch(
            Rectangle(
                (0, i - 0.49),
                14,
                0.98,
                fc="#e1eaf4" if ref else "#f4f7f9" if i % 2 else "#ffffff",
                ec="none",
                zorder=0,
            )
        )
        label(0.07, i, LABELS.get(p, p), 10.5, INK, ref, "left")
        for c, x in zip(CONDS, xs, strict=True):
            r = cells[p, c]
            strength = r["predicted_sr"]
            ax.add_patch(
                Rectangle(
                    (x - 0.545, i - 0.44),
                    1.09,
                    0.88,
                    fc=TEAL,
                    alpha=0.025 + 0.21 * strength,
                    ec="none",
                )
            )
            label(
                x, i - 0.14, f"{strength:.1%}", 11.6, TEAL if c == "mean" else INK, True
            )
            label(x, i + 0.18, f"{r['sim_sr']:.1%}", 9, MUTED)
        row = cells[p, "mean"]
        delta = 100 * row["delta_ours"]
        a, b = [
            x0 + scale * 100 * row[k]
            for k in ("delta_interval_low", "delta_interval_high")
        ]
        color = INK if ref else TEAL if delta > 0 else "#a64b23"
        ax.plot([a, b], [i, i], color=color, lw=2, alpha=0.65)
        ax.scatter(
            x0 + scale * delta,
            i,
            s=48,
            c=color,
            zorder=2,
            edgecolor="white",
            linewidth=0.8,
        )
        label(13.92, i, "ref" if ref else f"{delta:+.1f}", 9.7, color, True, "right")
    fig.text(
        0.033,
        0.62 / title,
        "Whiskers show the middle 95% of paired differences across 5,000 resamples of seeds and starts, in percentage points.",
        size=10,
        color=MUTED,
    )
    fig.text(
        0.033,
        0.31 / title,
        "These are offline forecasts. The calibration uses alignment speed and accuracy. It has no explicit return feature.",
        size=10,
        color=MUTED,
    )
    fig.savefig(output, dpi=155)
    plt.close(fig)
    if designer:
        comparison(report, cells, output.with_name("comparison.png"))
        agreement(report, cells, output.with_name("agreement.png"))


def comparison(report, cells, output):
    """Restrict the headline comparison to the paper's methods and one selection."""
    names = list(report["figure"]["hits"])
    selected = max(report["candidates"], key=lambda p: cells[p, "mean"]["predicted_sr"])
    names.append(selected)
    colors = ["#5f636b", "#813164", "#24763a", "#aa3f59", TEAL]
    fig, ax = plt.subplots(figsize=(13.2, 8.2))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 13.2), ylim=(8.2, 0))
    ax.axis("off")

    def label(x, y, string, size=11, weight="normal", color=INK, ha="left"):
        ax.text(x, y, string, ha=ha, va="center", size=size, weight=weight, color=color)

    label(0.37, 0.42, "Push T    /    Jeju success rates", 20, "bold")
    label(
        0.38,
        0.88,
        "Hardware comes from Plot Designer. Forecasts and strict successes use 20 matched starts and two simulation seeds.",
        11,
        color=MUTED,
    )
    label(0.38, 1.38, "Method", 11, "bold")
    xs = 5.20 + 1.73 * np.arange(5)
    for x, cond in zip(xs, CONDS, strict=True):
        label(x, 1.38, cells["Ours", cond]["level"], 11, "bold", ha="center")
    for i, (p, color) in enumerate(zip(names, colors, strict=True)):
        y = 2.09 + i * 1.075
        is_new = p == selected
        ax.add_patch(
            Rectangle(
                (0.30, y - 0.51),
                12.6,
                1.02,
                color="#e6f3f1" if is_new else "#f3f6f9" if i % 2 else "#fafbfc",
                lw=0,
            )
        )
        ax.add_patch(Rectangle((0.30, y - 0.51), 0.06, 1.02, color=color, lw=0))
        title = (
            "Curriculum " + cells[p, "mean"]["variant"] if is_new else LABELS.get(p, p)
        )
        label(0.56, y - 0.12 if is_new else y, title, 12, "bold", color)
        if is_new:
            label(0.56, y + 0.18, LABELS.get(p, p).split("   ")[-1], 9, color=MUTED)
        for dy, field, key, ink in [
            (-0.29, "Hardware", "reported_sr", INK),
            (0, "Forecast", "predicted_sr", TEAL),
            (0.29, "Strict sim", "sim_sr", MUTED),
        ]:
            label(3.10, y + dy, field, 10, color=ink)
            for x, c in zip(xs, CONDS, strict=True):
                value = cells[p, c][key]
                precision = 2 if key == "reported_sr" and c == "mean" else 1
                string = f"{value:.{precision}%}" if value is not None else "—"
                label(
                    x,
                    y + dy,
                    string,
                    11,
                    "bold" if key != "sim_sr" else "normal",
                    ink,
                    ha="center",
                )
    ax.plot([11.23, 11.23], [1.2, 6.9], color="#c9d4de", lw=1)
    label(
        0.37,
        7.26,
        "Strict sim requires overlap and a left return on the same frame. The forecast uses alignment over time and can overestimate success.",
        10,
        color=MUTED,
    )
    label(
        0.37,
        7.60,
        f"Curriculum {cells[selected, 'mean']['variant']} ranked highest by mean forecast across {len(report['candidates'])} new checkpoints. It has no hardware result.",
        10,
        color=MUTED,
    )
    label(
        0.37,
        7.94,
        "The mean weights all four conditions equally. Each reported hardware rate uses 20 trials per condition.",
        10,
        color=MUTED,
    )
    fig.savefig(output, dpi=150)
    plt.close(fig)


def agreement(report, cells, output):
    """Show one forecast per measured method and condition, with no imputation."""
    from matplotlib.ticker import PercentFormatter

    fig = plt.figure(figsize=(11.6, 7.3))
    ax = fig.add_axes((0.084, 0.15, 0.456, 0.73))
    ax.set(xlim=(-0.035, 1.035), ylim=(-0.035, 1.035))
    ax.set_aspect("equal")
    ax.set_axisbelow(True)
    ticks = np.linspace(0, 1, 6)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(ticks)
        axis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(colors=MUTED, length=0, pad=6)
    ax.grid(color="#dce4eb", linewidth=0.9)
    ax.spines[:].set_visible(False)
    ax.plot([0, 1], [0, 1], color="#8496a6", lw=1.4, ls=(0, (4, 4)))
    ax.set_xlabel("Reported hardware success", color=INK, labelpad=10, fontsize=11)
    ax.set_ylabel("Forecast from simulation", color=INK, labelpad=10, fontsize=11)
    fig.text(
        0.047,
        0.934,
        "Push T    /    Forecasts and hardware success",
        size=18,
        weight="bold",
        color=INK,
    )
    names = list(report["figure"]["hits"])
    markers = ["o", "s", "^", "D"]
    colors = ["#167a6d", "#2166ac", "#d05a1d", "#774aa0"]
    panel = fig.add_axes((0.586, 0.17, 0.39, 0.68))
    panel.axis("off")
    panel.set(xlim=(0, 1), ylim=(0, 1))
    for x, text in [(0, "Condition"), (0.57, "Pearson r"), (0.81, "MAE")]:
        panel.text(
            x,
            0.965,
            text,
            fontsize=10.5,
            weight="bold",
            color=INK,
            ha="left" if x == 0 else "center",
        )
    for i, (c, color) in enumerate(zip(CONDS[:-1], colors, strict=True)):
        y = 0.86 - 0.096 * i
        level = cells["Ours", c]["level"]
        stats = report["agreement"][level]
        r = stats["pearson_r"]
        panel.scatter(0.018, y, s=65, marker="o", c=color)
        panel.text(0.066, y, level, va="center", fontsize=11, color=INK)
        panel.text(
            0.57,
            y,
            "—" if r is None else f"{r:.2f}",
            va="center",
            ha="center",
            fontsize=11,
            color=INK,
        )
        panel.text(
            0.81,
            y,
            f"{100 * stats['mae']:.1f} pp",
            va="center",
            ha="center",
            fontsize=11,
            color=INK,
        )
        for method, marker in zip(names, markers, strict=True):
            row = cells[method, c]
            ax.scatter(
                row["reported_sr"],
                row["predicted_sr"],
                color=color,
                marker=marker,
                edgecolors="white",
                linewidths=0.65,
                s=20 if c == "hard" else 105,
                zorder=4,
                alpha=0.96,
            )
    panel.text(0, 0.465, "Reported methods", fontsize=11, weight="bold", color=INK)
    for i, (method, marker) in enumerate(zip(names, markers, strict=True)):
        x, y = 0.02 + 0.45 * (i % 2), 0.378 - 0.09 * (i // 2)
        panel.scatter(x, y, marker=marker, c=INK, s=65)
        panel.text(
            x + 0.055,
            y,
            LABELS.get(method, method),
            fontsize=11,
            color=INK,
            va="center",
        )
    panel.text(
        0,
        0.18,
        "Error is the mean absolute gap in percentage points.\nExtra hard has no variation in hardware success.\nEach correlation uses just four methods.",
        fontsize=10,
        color=MUTED,
        va="top",
        linespacing=1.65,
    )
    fig.text(
        0.047,
        0.034,
        "Some methods contributed to the calibration. Curriculum checkpoints have no reported hardware measurements.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plot(
        json.loads(args.summary.read_text()),
        args.output or args.summary.with_name("ranking.png"),
    )
