"""Plot the validation report written by rank_pusht_panel.py --validate.

Run from the repository root with the simulator Python environment.

    outputs/real2sim/pusht-venv/bin/python scripts/plot_pusht_ranking.py validation.json
    outputs/real2sim/pusht-venv/bin/python scripts/plot_pusht_ranking.py validation.json --output comparison.pdf

The default image is <report stem>.ranking.png. Only the validation JSON is
read. The figure includes all matched cells and identifies the reserved
checkpoints by a dark ring. The headline errors use reserved cells only.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Wedge
from matplotlib.ticker import PercentFormatter

COLORS = {
    "nominal": "#2563b1",
    "easy": "#00836b",
    "medium": "#d57905",
    "hard": "#b32b68",
}
INK = "#172a3c"
MUTED = "#435a70"
PANELS = (
    ("sim_sr", "Strict closed-loop simulation", "Simulated success rate"),
    ("predicted_sr", "Calibrated prediction", "Predicted hardware success rate"),
)


def key(row):
    return row["checkpoint"], row["condition"]


def validate(report):
    """Fail loudly on a training-only report or an incomplete held-out join."""
    cells = report["combined"]["cells"]
    reserved = report["held_out"]["cells"]
    by_key = {key(row): row for row in cells}
    marked = {key(row) for row in reserved}
    if not reserved or len(marked) != len(reserved) or len(by_key) != len(cells):
        raise ValueError("missing reserved cells or duplicate checkpoint and condition")
    reserved_ids = {row["checkpoint"] for row in reserved}
    if {k for k in by_key if k[0] in reserved_ids} != marked:
        raise ValueError("inconsistent reserved checkpoints")
    for row in cells + reserved:
        if row["condition"] not in COLORS:
            raise ValueError(f"unknown condition {row['condition']}")
        for field in ("human_sr", "sim_sr", "predicted_sr"):
            value = row[field]
            if not 0 <= value <= 1 or value != by_key[key(row)][field]:
                raise ValueError(f"inconsistent {field} for {key(row)}")
    return cells, marked


def metrics(report, field):
    held = report["held_out"]["cells"]
    mae = sum(abs(r[field] - r["human_sr"]) for r in held) / len(held)
    pairs = report["comparisons_with_held_out"]
    correct = sum(p[field] > 1e-12 for p in pairs)
    orders = f"{correct}/{len(pairs)} pairs correct" if pairs else "No comparable pairs"
    return f"MAE on reserved policies  {100 * mae:.1f} pp     ·     {orders}"


def draw_points(ax, rows, marked, field):
    # Preserve exact coordinates, even at 0% or 100%. Split coincident markers
    # into sectors so neither condition nor reservation status is overwritten.
    groups = defaultdict(list)
    for row in sorted(rows, key=key):
        groups[row["human_sr"], row[field]].append(row)
    for xy, group in groups.items():
        for j, row in enumerate(group):
            angles = 90 + j * 360 / len(group), 90 + (j + 1) * 360 / len(group)
            reserved = key(row) in marked
            if reserved:
                ax.add_patch(
                    Wedge(
                        xy,
                        0.023,
                        *angles,
                        facecolor=INK,
                        edgecolor="white",
                        linewidth=0.6,
                        zorder=4,
                    )
                )
            ax.add_patch(
                Wedge(
                    xy,
                    0.016,
                    *angles,
                    facecolor=COLORS[row["condition"]],
                    edgecolor="white",
                    linewidth=0.85,
                    zorder=5,
                )
            )
    return groups


def label_reserved(ax, groups, marked):
    """Place short reserved names around the points without moving data."""
    from matplotlib.transforms import Bbox

    renderer = ax.figure.canvas.get_renderer()
    bounds = ax.get_window_extent()
    used = [
        Bbox.from_bounds(*ax.transData.transform(xy), 0, 0).padded(bounds.width * 0.026)
        for xy in groups
    ]
    offsets = [
        (12, 0),
        (-12, 0),
        (9, 11),
        (-9, 11),
        (9, -11),
        (-9, -11),
        (0, 16),
        (0, -16),
    ]
    offsets += [
        (horizontal * 15, vertical * distance)
        for distance in (21, 35, 49)
        for horizontal in (1, -1)
        for vertical in (1, -1)
    ]
    for xy, group in sorted(groups.items()):
        names = sorted({r["policy"] for r in group if key(r) in marked})
        if not names:
            continue
        for dx, dy in offsets:
            text = ax.annotate(
                " / ".join(names),
                xy,
                xytext=(dx, dy),
                textcoords="offset points",
                va="center",
                ha="left" if dx > 0 else "right" if dx < 0 else "center",
                size=9,
                color=INK,
                weight="bold",
                zorder=6,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "pad": 0.8,
                    "alpha": 0.93,
                },
            )
            box = text.get_window_extent(renderer).padded(2)
            if (
                bounds.fully_contains(box.x0, box.y0)
                and bounds.fully_contains(box.x1, box.y1)
                and not any(box.overlaps(other) for other in used)
            ):
                if abs(dy) > 18:
                    ax.annotate(
                        "",
                        xy=xy,
                        xytext=(dx, dy),
                        textcoords="offset points",
                        zorder=2,
                        arrowprops={
                            "arrowstyle": "-",
                            "color": MUTED,
                            "linewidth": 0.85,
                            "shrinkB": 8,
                        },
                    )
                used.append(box)
                break
            text.remove()


def plot(report, output, dpi=180):
    cells, marked = validate(report)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 8.15), dpi=100)
    fig.subplots_adjust(left=0.075, right=0.984, top=0.753, bottom=0.139, wspace=0.19)
    fig.text(
        0.044,
        0.928,
        "Jeju Push T    /    Policy success rates",
        color=INK,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.045,
        0.879,
        f"{len(cells)} policy and condition combinations   ·   20 hardware trials each   ·   {len(marked)} reserved evaluations",
        fontsize=11.5,
        color=MUTED,
    )
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markeredgecolor="none",
            markerfacecolor=color,
            markersize=8,
            label=name.capitalize(),
        )
        for name, color in COLORS.items()
        if any(row["condition"] == name for row in cells)
    ]
    handles.append(
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markeredgecolor=INK,
            markeredgewidth=1.8,
            markerfacecolor="white",
            markersize=9,
            label="Reserved checkpoint",
        )
    )
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.979, 0.972),
        ncol=len(handles),
        columnspacing=1.1,
        handlelength=1,
        handletextpad=0.45,
        frameon=False,
        fontsize=10,
        labelcolor=INK,
    )
    labels = []
    for ax, (field, title, ylabel) in zip(axes, PANELS, strict=True):
        ax.set_aspect("equal")
        ax.set(xlim=(-0.055, 1.055), ylim=(-0.055, 1.055))
        ax.set_title(title, pad=29, fontsize=15, weight="bold", color=INK)
        ax.text(
            0.5,
            1.023,
            metrics(report, field),
            ha="center",
            transform=ax.transAxes,
            color=MUTED,
            fontsize=11,
        )
        ax.set_xlabel(
            "Hardware success rate from human labels",
            labelpad=8,
            color=INK,
            fontsize=11,
        )
        ax.set_ylabel(ylabel, labelpad=8, color=INK, fontsize=11)
        ax.tick_params(length=0, pad=5, colors=MUTED)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_ticks([i / 5 for i in range(6)])
            axis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.grid(color="#e1e8ec", linewidth=0.8)
        ax.spines[:].set_visible(False)
        ax.plot(
            [0, 1],
            [0, 1],
            linestyle=(0, (4, 3)),
            color="#8898a8",
            linewidth=1.2,
            zorder=1,
        )
        labels.append(draw_points(ax, cells, marked, field))
    fig.canvas.draw()
    for ax, groups in zip(axes, labels, strict=True):
        label_reserved(ax, groups, marked)
    fig.text(
        0.045,
        0.048,
        "The dashed line shows exact agreement. MAE is mean absolute error in percentage points on the reserved evaluations.",
        fontsize=9.8,
        color=MUTED,
    )
    fig.text(
        0.045,
        0.021,
        "Pairs compare different human success rates in the same condition and include a reserved checkpoint. Predicted ties count as incorrect.",
        fontsize=9.8,
        color=MUTED,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fmt = output.suffix.lower()
    metadata = {".pdf": {"CreationDate": None}, ".svg": {"Date": None}}.get(fmt)
    with plt.rc_context({"svg.hashsalt": "pusht-ranking"}):
        fig.savefig(output, dpi=dpi, facecolor="white", metadata=metadata)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "report", type=Path, help="validation JSON from rank_pusht_panel.py"
    )
    parser.add_argument("--output", type=Path, help="PNG, SVG or PDF path")
    parser.add_argument(
        "--dpi", type=int, default=180, help="PNG resolution (default 180)"
    )
    args = parser.parse_args()
    output = args.output or args.report.with_suffix(".ranking.png")
    if args.dpi < 1 or output.suffix.lower() not in (".png", ".svg", ".pdf"):
        parser.error("choose positive DPI and a .png, .pdf or .svg output")
    if output.resolve() == args.report.resolve():
        parser.error("the plot cannot overwrite the report")
    try:
        report = json.loads(args.report.read_text())
        plot(report, output, args.dpi)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(f"invalid report or output ({exc})")
    print(output)


if __name__ == "__main__":
    main()
