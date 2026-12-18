"""Compare calibrated T success with Jeju labels on camera poses and command replays."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

from dual_flexiv_control.real2sim.pipeline import save_json
from dual_flexiv_control.real2sim.pusht import (
    benchmark,
    geometry,
    identify,
    physics,
    policy,
    render,
    success,
)


def read_track(directory, entry):
    with np.load(directory / entry["id"], allow_pickle=False) as archive:
        track = archive["track"]
    if track.shape != (entry["frames"], 5) or track.dtype.kind not in "fiu":
        raise ValueError(f"misaligned detection track for {entry['id']}")
    return track


def features(track):
    # An affine change of plane and a body-fixed offset between the two T origins.
    return np.column_stack(
        (track[:, :2], np.cos(track[:, 2]), np.sin(track[:, 2]), np.ones(len(track)))
    )


def fit_transform(track, pose):
    """Robust paired registration. Reject heading flips and tighten residuals in metres."""
    if len(track) < 5:
        raise ValueError("insufficient training poses for detector alignment")
    delta = pose[:, 2] - track[:, 2]
    offset = np.angle(np.exp(1j * delta).sum())
    for _ in range(3):
        offset += np.median(np.angle(np.exp(1j * (delta - offset))))
    keep = abs(np.angle(np.exp(1j * (delta - offset)))) < 0.10
    x = features(track)
    for width in (0.06, 0.03, 0.015, 0.012):
        if keep.sum() < 5 or np.linalg.matrix_rank(x[keep]) < 5:
            raise ValueError("insufficient independent training poses for detector alignment")
        weights = np.linalg.lstsq(x[keep], pose[keep, :2], rcond=None)[0]
        keep &= np.linalg.norm(x @ weights - pose[:, :2], axis=1) < width
    return {
        "xy": weights.tolist(),
        "yaw": float(offset),
        "pairs": len(track),
        "inliers": int(keep.sum()),
    }


def register_detector(root, manifest, directory):
    # Numeric outputs from a separate detector. Quality cutoffs are empirical.
    # No outcomes enter this mapping. It is used only in a supplemental camera check.
    pairs = []
    for entry in manifest["episodes"]:
        if entry["split"] != "train":
            continue
        t = read_track(directory, entry)[::5]
        with np.load(root / "observations" / entry["file"]) as z:
            good = (z["confidence"][::5] > 0.82) & np.isfinite(t).all(axis=1)
            good &= (t[:, 3] < 0.0003) & (t[:, 4] > 0.65) & (t[:, 4] < 1.15)
            pairs.append(np.column_stack((t[good], z["pose"][::5][good])))
    if not pairs:
        raise ValueError("no training episodes for detector alignment")
    a = np.vstack(pairs)
    return fit_transform(a[:, :5], a[:, 5:])


def detector_endpoint(directory, entry, registration):
    t = read_track(directory, entry)[-1:]
    if not (np.isfinite(t).all() and t[0, 3] < 0.0003 and 0.45 < t[0, 4] < 1.15):
        return None
    x, y = (features(t) @ registration["xy"])[0]
    if not (0.10 <= x <= 0.90 and abs(y) <= 0.53):
        return None
    return np.array([x, y, t[0, 2] + registration["yaw"]])


def sample(overlap, y, rule):
    """Representative pair for a plot. Prefer frames that meet the EEF cutoff."""
    if not np.isfinite(overlap).any():
        return None, None
    index = success.evidence(overlap, y, rule)["best_frame"]
    if index is None:
        index = np.nanargmax(overlap)
    return float(overlap[index]), float(y[index])


def collect(root, manifest, split, directory, registration, *, simulate=False):
    rows = []
    for e in manifest["episodes"]:
        if e["split"] != split or e["success"] is None:
            continue
        # Start at the same frame-zero reset used in policy.evaluate. The 'full'
        # replay, in contrast, can begin after frame zero when the T is occluded.
        goal = e["goal"]
        if simulate:
            data = identify.load(root, e)
            q, tip, _ = identify.paths(data, manifest["model"], manifest["config"], e)
            actual_y = data["eef_y_m"]
            predicted_y = geometry.forward(q, 0.0)[:, 1]
            measured, valid = data["pose"], data["confidence"] >= 0.72
        else:
            file = root / "replays" / manifest["revision"] / split / e["file"]
            with np.load(file) as z:
                tip = z["predicted_tip"]
                actual_y, predicted_y = z["eef_y_m"], z["predicted_eef_y_m"]
                measured, valid = z["pose"], z["valid"]
        poses = physics.rollout(e["initial"], tip, manifest["model"]["parameters"])
        overlap = success.overlaps(poses, goal)
        camera = success.overlaps(measured, goal, valid)
        endpoint = measured[-1] if valid[-1] else None
        other = detector_endpoint(directory, e, registration) if directory else None
        extra = success.iou(render.coverage(other, goal)) if other is not None else None
        supplemented = camera.copy()
        if extra is not None and not valid[-1]:
            supplemented[-1] = extra
        rules = manifest["scoring"]["rules"]
        shown, shown_y = sample(overlap, predicted_y, rules["calibrated"])
        observed, observed_y = sample(camera, actual_y, rules["calibrated"])
        initial = success.iou(render.coverage(e["initial"], goal))
        initial_y = float(geometry.forward(np.array([e["q0"]]), 0.0)[0, 1])
        error = None
        if other is not None and endpoint is not None:
            error = float(1000 * physics.errors(other, endpoint)[2])
        rows.append(
            {
                "id": e["id"],
                "dataset": e["id"].split("/")[0],
                "condition": e["condition"],
                "split": split,
                "position": e["position"],
                "at": e.get("at"),
                "reset": e["initial_source"],
                "hardware": e["success"],
                "coverage": 2 * shown / (1 + shown),
                "iou": shown,
                "predicted_eef_y_m": shown_y,
                "measured_eef_y_m": observed_y,
                "_replay": (overlap, predicted_y),
                "_camera": (camera[valid], actual_y[valid]),
                "_supplemented": (
                    supplemented[np.isfinite(supplemented)],
                    actual_y[np.isfinite(supplemented)],
                ),
                "peak_eef_y_m": float(predicted_y.max()),
                "initial_iou": initial,
                "initial_eef_y_m": initial_y,
                "passing_reset": success.passed(initial, initial_y, rules["calibrated"]),
                **{
                    name + "_success": success.passed(overlap, predicted_y, rule)
                    for name, rule in rules.items()
                },
                "camera_iou": observed,
                "detector_iou": extra,
                "detector_disagreement_mm": error,
                "supplemented_iou": sample(supplemented, actual_y, rules["calibrated"])[0],
            }
        )
    return rows


def group_rates(rows, keys, rule):
    groups = defaultdict(list)
    for r in rows:
        groups[" / ".join(r[k] for k in keys)].append((r["hardware"], *r["_replay"]))
    rates = {k: success.classification(pairs, rule) for k, pairs in groups.items()}
    return correlations(rates)


def correlations(rates):
    real = np.array([r["real_sr"] for r in rates.values()])
    sim = np.array([r["predicted_sr"] for r in rates.values()])
    # Group means carry equal weight. The small groups can dominate the correlation.
    metrics = {
        "groups": len(rates),
        "pearson": None,
        "spearman": None,
        "omit_one_pearson_range": None,
    }
    if len(rates) > 1 and np.ptp(real) > 0 and np.ptp(sim) > 0:
        metrics.update(
            pearson=float(pearsonr(real, sim).statistic),
            spearman=float(spearmanr(real, sim).statistic),
        )
        # Sensitivity to a single group, not a confidence interval. Require all
        # omissions to be defined and at least three groups to remain.
        if len(rates) >= 4:
            correlations = []
            for i in range(len(rates)):
                x, y = np.delete(real, i), np.delete(sim, i)
                if np.ptp(x) == 0 or np.ptp(y) == 0:
                    break
                correlations.append(float(pearsonr(x, y).statistic))
            else:
                metrics["omit_one_pearson_range"] = [min(correlations), max(correlations)]
    return {**metrics, "rates": rates}


def summarize(rows, rule):
    def score(key):
        return success.classification(
            [(r["hardware"], *r[key]) for r in rows if len(r[key][0])], rule
        )

    return {
        "rule": rule,
        "camera": score("_camera"),
        "camera_supplemented": score("_supplemented"),
        "stop_at_reset": success.classification(
            [(r["hardware"], r["initial_iou"], r["initial_eef_y_m"]) for r in rows], rule
        ),
        "stationary_t": success.classification(
            [(r["hardware"], r["initial_iou"], r["peak_eef_y_m"]) for r in rows], rule
        ),
        "replay": score("_replay"),
        "replay_excluding_passing_resets": success.classification(
            [
                (r["hardware"], *r["_replay"])
                for r in rows
                if not success.passed(r["initial_iou"], r["initial_eef_y_m"], rule)
            ],
            rule,
        ),
        "by_condition": group_rates(rows, ["condition"], rule),
        "by_dataset": group_rates(rows, ["dataset"], rule),
        "by_dataset_condition": group_rates(rows, ["dataset", "condition"], rule),
    }


def plot_endpoints(path, rows, metrics):
    """Use the highest eligible IoU or the highest observed IoU if the arm never returned."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    rule = metrics["rule"]
    x, y = rule["iou_threshold"], 100 * rule["min_eef_y_m"]
    ink, teal, red = "#193546", "#08776e", "#be4827"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.74, bottom=0.16, wspace=0.12)
    fig.text(0.09, 0.90, "Jeju Push T   /   Held-out success", size=19, weight="bold", color=ink)
    fig.text(
        0.09,
        0.83,
        f"Shaded region passes both thresholds    •    T IoU ≥ {x:.2f}    •    EEF Y ≥ {y:+g} cm",
        color=ink,
        size=11,
    )
    for ax, (key, title, col, arm) in zip(
        axes,
        [
            ("camera", "Recorded trials", "camera_iou", "measured_eef_y_m"),
            ("replay", "Command replay", "iou", "predicted_eef_y_m"),
        ],
        strict=True,
    ):
        s = metrics[key]
        ax.set_title(
            f"{title}    ·    {s['tp'] + s['tn']} of {s['n']} labels matched",
            loc="left",
            weight="bold",
            fontsize=11,
            color=ink,
            pad=11,
        )
        ax.add_patch(Rectangle((x, y), 1 - x, 100, color="#e0f3ec", lw=0, zorder=-2))
        ax.axvline(x, color="#59867f", lw=1, ls="--")
        ax.axhline(y, color="#59867f", lw=1, ls="--")
        for label, mark, color in [(True, "o", teal), (False, "X", red)]:
            data = [r for r in rows if r["hardware"] == label and r[col] is not None]
            ax.scatter(
                [r[col] for r in data],
                [100 * r[arm] for r in data],
                marker=mark,
                s=53,
                color=color,
                edgecolor="white",
                linewidth=0.65,
                alpha=0.88,
                label="Hardware success" if label else "Hardware failure",
            )
        ax.set(xlim=(-0.035, 1.025), xlabel="T IoU at selected frame")
        ax.grid(alpha=0.16)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("End effector Y (cm)     ·     positive is left")
    axes[0].set_ylim(
        max(
            -90,
            min(
                -10,
                min(
                    100 * r[k]
                    for r in rows
                    for k in ("measured_eef_y_m", "predicted_eef_y_m")
                    if r[k] is not None
                )
                - 4,
            ),
        ),
        max(
            45,
            max(
                100 * r[k]
                for r in rows
                for k in ("measured_eef_y_m", "predicted_eef_y_m")
                if r[k] is not None
            )
            + 4,
        ),
    )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", frameon=False, ncol=2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def training_periods(entries, config):
    """Merge periods with no training episodes into the previous available period."""
    seen = {identify.era(e, config) for e in entries if e["split"] == "train"}
    if not seen:
        raise ValueError("a held-out dataset needs at least one other training dataset")
    return [config["rig_starts"][0], *sorted(seen)[1:]]


def cross_validate(root, manifest, jobs):
    """Additional leave-one-dataset-out audit. Never change the production snapshot."""
    datasets = sorted({e["id"].split("/")[0] for e in manifest["episodes"]})
    results, rates, by_dataset, rows = {}, {}, {}, []
    for dataset in datasets:
        print("Holding out", dataset, flush=True)
        episodes = [
            dict(e, split="test" if e["id"].split("/")[0] == dataset else "train")
            for e in manifest["episodes"]
        ]
        config = manifest["config"]
        config = dict(config, rig_starts=training_periods(episodes, config), val=[], test=[dataset])
        fold = {"episodes": episodes, "config": config, "camera": manifest["camera"]}
        model = identify.fit_rig(root, fold)
        model["parameters"] = identify.fit_contacts(
            identify.training_pairs(root, fold, model), jobs
        )
        fold["model"] = model
        policy.initialize_cases(root, fold)
        fold["scoring"] = success.calibrate(root, fold)
        rule = fold["scoring"]["rules"]["calibrated"]
        predictions = collect(root, fold, "test", None, None, simulate=True)
        summary = summarize(predictions, rule)
        results[dataset] = {
            "rule": rule,
            "rig_starts": config["rig_starts"],
            "parameters": model["parameters"],
            "camera": summary["camera"],
            "replay": summary["replay"],
        }
        rates.update(summary["by_dataset_condition"]["rates"])
        by_dataset[dataset] = summary["replay"]
        rows.extend(dict(r, **rule) for r in predictions)
    return {
        "revision": manifest["revision"],
        "protocol": "One dataset held out at a time. Common checkerboard geometry. Refit arm, registration, contact dynamics, goals, start priors and success thresholds on other datasets.",
        "folds": results,
        "by_dataset": correlations(by_dataset),
        "by_dataset_condition": correlations(rates),
    }, rows


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[key for key in rows[0] if not key.startswith("_")],
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(rows)


def evaluation_list(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["dataset"], r["condition"]].append(r)
    return [
        {
            "dataset": dataset,
            "condition": condition,
            "completed": max(r["at"] for r in trials)[:10],
            "split": trials[0]["split"],
            "positions": len({r["position"] for r in trials}),
            "trials": len(trials),
            "hardware_successes": sum(r["hardware"] for r in trials),
            "replay_successes": sum(r["calibrated_success"] for r in trials),
            "hardware_sr": float(np.mean([r["hardware"] for r in trials])),
            "replay_sr": float(np.mean([r["calibrated_success"] for r in trials])),
        }
        for (dataset, condition), trials in sorted(groups.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/real2sim/pusht"))
    parser.add_argument(
        "--detections", type=Path, help="optional directory of numeric five-column T tracks"
    )
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    parser.add_argument(
        "--plot", action="store_true", help="plot held-out endpoints for test or all"
    )
    parser.add_argument(
        "--cross-validate",
        action="store_true",
        help="separate leave-one-dataset-out audit of all trials",
    )
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.plot and args.split not in ("all", "test"):
        parser.error("--plot requires --split test or all")
    m = benchmark.current(args.output)
    if args.cross_validate:
        if args.split != "all" or args.detections or args.plot:
            parser.error("--cross-validate requires --split all without --detections or --plot")
        report, rows = cross_validate(args.output, m, args.jobs)
        out = args.output / "replays" / m["revision"] / "cross_validation"
        out.mkdir(parents=True, exist_ok=True)
        save_json(out / "report.json", report)
        write_csv(out / "pairs.csv", rows)
        write_csv(out / "evaluations.csv", evaluation_list(rows))
        print(out / "report.json")
        return
    reg = register_detector(args.output, m, args.detections) if args.detections else None
    report = {
        "revision": m["revision"],
        "scoring": m["scoring"],
        "detector_alignment": reg,
        "protocol": "Any simultaneous T IoU and EEF Y from camera and measured EEF, or from command replay and predicted EEF. Equal weight per group. Null correlations indicate no variation or insufficient groups.",
    }
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    rows = []
    for split in splits:
        rows.extend(collect(args.output, m, split, args.detections, reg))
    for split in splits + (["all"] if args.split == "all" else []):
        selected = [r for r in rows if split == "all" or r["split"] == split]
        errors = [
            r["detector_disagreement_mm"]
            for r in selected
            if r["detector_disagreement_mm"] is not None
        ]
        report[split] = {
            "missing_labels": sum(
                e["success"] is None and (split == "all" or e["split"] == split)
                for e in m["episodes"]
            ),
            "shared_camera_endpoints": len(errors),
            "median_detector_disagreement_mm": float(np.median(errors)) if errors else None,
            **{name: summarize(selected, rule) for name, rule in m["scoring"]["rules"].items()},
            # Recorded commands can encode the operator's decision to end the
            # trial. Quantify how predictive the arm alone is without T motion.
            "return_only": group_rates(
                selected,
                ["dataset", "condition"],
                {**m["scoring"]["rules"]["calibrated"], "iou_threshold": 0.0},
            ),
        }
    out = (
        args.output
        / "replays"
        / m["revision"]
        / ("success_" + args.split + ("_with_tracks" if reg else ""))
    )
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "report.json", report)
    write_csv(out / "pairs.csv", rows)
    write_csv(out / "evaluations.csv", evaluation_list(rows))
    test_rows = [r for r in rows if r["split"] == "test"]
    if args.plot and test_rows:
        plot_endpoints(out / "endpoints.png", test_rows, report["test"]["calibrated"])
    print(out / "report.json")


if __name__ == "__main__":
    main()
