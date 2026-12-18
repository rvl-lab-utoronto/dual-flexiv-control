"""Compare the current held-out MuJoCo replays and AutoSim load predictions to DFC."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dual_flexiv_control.real2sim.contacts import PREFIX


def plot(root, test_file):
    test = json.loads(test_file.read_text())
    snapshot = root / "snapshots" / test["revision"]
    manifest = json.loads((snapshot / "manifest.json").read_text())
    events = manifest["events"]["test"]
    with np.load(snapshot / "probes.npz") as z:
        truth = z["test_force"][:, PREFIX:]
    with np.load(test_file.parent / "predictions.npz") as z:
        pred = z["test"].reshape(truth.shape)
    error = np.mean((truth - pred) ** 2, axis=1)
    cases = [r for r in test["physics"]["replays"] if r["camera"]]
    if not cases:
        raise ValueError("No independent camera measurements in the test report")
    n = min(3, len(cases))
    ink, blue, red = "#192f43", "#176e9b", "#c24d27"
    fig, axes = plt.subplots(2, n, figsize=(4.05 * n + 1, 6.7), squeeze=False)
    fig.subplots_adjust(left=0.085, right=0.965, bottom=0.12, top=0.78, hspace=0.63, wspace=0.22)
    fig.text(
        0.045, 0.92, "Wooden Jenga    /    Held-out handoffs", fontsize=19, weight="bold", color=ink
    )
    fig.text(
        0.045,
        0.864,
        "Block protrusion from the far face and wrist load during each replay’s highest-error probe",
        fontsize=11,
        color=ink,
    )
    times = np.arange(1, truth.shape[1] + 1) / 15
    length, width, _ = manifest["config"]["block_size"]
    for col, row in enumerate(cases[:n]):
        name = row["name"]
        ax, force = axes[:, col]
        with np.load(root / "replays" / snapshot.name / name / "trajectory.npz") as z:
            poses = z["poses"]
        with np.load(snapshot / (name + ".npz")) as z:
            t = z["times"]
        real = row["camera"]
        base = 3 * (real["layer"] - 1)
        idx = base + 1 + real["slot"]
        rot = Rotation.from_quat(poses[:, idx, :][:, [4, 5, 6, 3]]).as_matrix()
        end = poses[:, idx, 0] + rot[:, 0, 0] * length / 2
        x = (end - poses[:, [base - 1, base + 5], 0].mean(axis=1) - width / 2) * 1000
        np.testing.assert_allclose(x[-1], row["predicted_mm"])
        ax.plot(t, x, color=blue, lw=2.4, label="Simulated")
        ax.scatter(t[-1], real["out_mm"], s=45, color=red, marker="D", zorder=4, label="Wrist camera")
        ax.set(
            xlim=(0, 1.07 * t[-1]), xlabel="Seconds from first touch", ylim=(-4, max(36, x.max() + 3))
        )
        episode = row["episode"].split("#")[-1]
        ax.set_title(
            f"Handoff {episode}     {row['error_mm']:+.1f} mm at end", loc="left", color=ink, fontsize=11
        )
        indices = [i for i, e in enumerate(events) if e["probe"] == name]
        i = max(indices, key=lambda i: error[i])
        event = events[i]
        force.plot(times, pred[i], lw=2.4, color=blue, label="Predicted")
        force.plot(times, truth[i], lw=1.6, ls="--", marker="o", ms=3.5, color=red, label="Measured")
        force.set(xlim=(0, 1.12), xlabel="Seconds after contact")
        force.set_title(
            f"Layer {event['layer']}   /   slot {event['slot']}   /   frame {event['frame']}",
            loc="left",
            color=ink,
            fontsize=11,
        )
        for a in [ax, force]:
            a.spines[:].set_visible(False)
            a.set_axisbelow(True)
            a.grid(axis="y", color="#dde4e7")
            a.tick_params(labelcolor=ink, length=0, pad=5, labelsize=9)
            a.xaxis.label.set_color(ink)
            a.yaxis.label.set_color(ink)
    lo, hi = min(a.get_ylim()[0] for a in axes[1]), max(a.get_ylim()[1] for a in axes[1])
    for a in axes[1]:
        a.set_ylim(lo, hi)
    axes[0, 0].set_ylabel("Protrusion (mm)")
    axes[1, 0].set_ylabel("Axial load (N)")
    for a, x in zip(axes[:, 0], [0.045, 0.52]):
        fig.legend(
            *a.get_legend_handles_labels(),
            loc="lower left",
            bbox_to_anchor=(x, 0.004),
            frameon=False,
            ncol=2,
            fontsize=10,
            labelcolor=ink,
        )
    fig.savefig(test_file.with_suffix(".png"), dpi=150, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/real2sim/jenga"))
    root = parser.parse_args().output
    current = json.loads((root / "current.json").read_text())
    for path in (root / "experiments").glob("*/test.json"):
        if json.loads(path.read_text())["winner"] == current["winner"]["id"]:
            plot(root, path)
            print(path.with_suffix(".png"))
            break
    else:
        parser.error("Run dfc-real2sim test for this winner first")
