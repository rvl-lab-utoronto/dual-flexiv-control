"""Diagnose Jeju return failures with short branches from aligned training states.

A branch begins at the first eligible RTC request while the T is placed but
the arm has not yet returned. The hardware segment is a paired reference,
never a score for a rollout from reset. All commands entering a warm branch
belong to a prediction issued strictly before the branch.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pusht_closed_loop as loop
import numpy as np
import pyarrow.parquet as pq

from dual_flexiv_control.real2sim.pusht import geometry, identify, success


def data_files(dataset):
    entries = pq.read_table(
        sorted((dataset / "meta/episodes").glob("*/*.parquet")),
        columns=["episode_index", "data/chunk_index", "data/file_index"],
    ).to_pylist()
    return {
        r["episode_index"]: dataset
        / "data"
        / f"chunk-{int(r['data/chunk_index']):03d}"
        / f"file-{int(r['data/file_index']):03d}.parquet"
        for r in entries
    }


def log_fields(files, case, target):
    if case["split"] != "train":
        raise ValueError("training episodes only")
    episode = int(Path(case["id"]).stem[2:])
    t = pq.read_table(
        files[episode],
        columns=[
            "episode_index",
            "frame_index",
            "eval.inference_index",
            "eval.chunk_step",
            "eval.raw_prediction",
            "action",
            "eval.controller_action.left",
        ],
    )
    t = t.filter(t["episode_index"].to_numpy() == episode)
    if not np.array_equal(t["frame_index"].to_numpy(), np.arange(len(target))):
        raise ValueError("episode frames do not match the camera cache")

    def matrix(column):
        return t[column].combine_chunks().values.to_numpy().reshape(len(t), -1)

    if not np.allclose(matrix("eval.controller_action.left"), target):
        raise ValueError("command mismatch")
    return (
        t["eval.inference_index"].to_numpy().astype(int),
        t["eval.chunk_step"].to_numpy().astype(int),
        matrix("action"),
        matrix("eval.raw_prediction"),
    )


def first_request(iou, y, rule, index, step, min_iou=0.0):
    """Locate inference submission from the first executed row of each new chunk.

    The handover row gives the index into the new chunk. Subtract that
    index to recover its submission tick. Require an unbroken previous
    chunk ending at step 14 or 15, as only its final raw prediction is
    independently logged. Skip an episode if the first aligned request
    lacks sufficient history rather than searching ahead for a better pose.
    """
    for hand in np.flatnonzero(np.diff(index) > 0) + 1:
        at = int(hand - step[hand])
        if at < 0 or at >= len(y):
            continue
        if success.passed(iou[: at + 1], y[: at + 1], rule):
            break
        if not (
            iou[at] >= max(rule["iou_threshold"], min_iou)
            and y[at] < rule["min_eef_y_m"]
        ):
            continue
        if at < identify.TAPS + 1 or not np.isfinite(iou[at - 1]):
            return "missing_history"
        if not (
            0 < hand - at < 11
            and np.all(index[at:hand] == index[hand - 1])
            and index[hand - 1] + 1 == index[hand]
            and step[hand - 1] in (14, 15)
            and np.all(np.diff(step[at:hand]) == 1)
        ):
            return "missing_prefix"
        return at, int(hand)
    return "no_aligned_request"


def metrics(overlap, y, rule, limit):
    """Censor short camera traces that end without observed success."""
    overlap = np.asarray(overlap)[: limit + 1]
    y = np.asarray(y)[: limit + 1]
    hits = np.flatnonzero(success.hits(overlap, y, rule))
    crossing = np.flatnonzero(y >= rule["min_eef_y_m"])
    end = int(hits[0]) if len(hits) else len(y) - 1
    return {
        "frames": end,
        "hit": int(hits[0]) if len(hits) else None,
        "crossing": int(crossing[0]) if len(crossing) else None,
        "censored": bool(not len(hits) and end < limit),
        "early_max_y_gain_mm": float((y[: min(end, 24) + 1].max() - y[0]) * 1000),
        "peak_iou": float(np.nanmax(overlap[: end + 1])),
    }


def prepare(root, files, case, rule, limit, min_iou=0.0):
    if case["split"] != "train":
        raise ValueError("training episodes only")
    obs = identify.load(root, case)
    iou = success.overlaps(obs["pose"], case["goal"], obs["confidence"] >= 0.72)
    y = obs["eef_y_m"]
    if not np.any(iou >= rule["iou_threshold"]):
        return "never_placed"
    index, step, actions, raw = log_fields(files, case, obs["target"])
    request = first_request(iou, y, rule, index, step, min_iou)
    if isinstance(request, str):
        return request
    t, h = request
    # Already-issued old chunk, never the new policy's action at h.
    # The log rounds the gripper on executed rows. The raw vector
    # (constant within a chunk) restores the final row including the gripper.
    prefix = np.vstack((actions[t : min(h, t + 15 - step[t])], raw[t]))
    if len(prefix) != 16 - step[t] or not np.isfinite(prefix).all():
        raise ValueError("bad previous prediction")
    if step[h - 1] == 15 and not np.allclose(actions[h - 1, :7], raw[t, :7], atol=1e-5):
        raise ValueError("previous prediction differs from its logged final action")
    return {
        "case": case,
        "request": t,
        "prefix": prefix,
        "pending": obs["target"][t:h].copy(),
        "history": obs["target"][t - identify.TAPS - 1 : t].copy(),
        "q": obs["q"][t - 1 : t + 1].copy(),
        "pose": obs["pose"][t - 1 : t + 1].copy(),
        "camera": metrics(iou[t:], y[t:], rule, limit),
    }


def restart(m, record, seed, limit, net, warm):
    case = record["case"]
    if case["split"] != "train":
        raise ValueError("training episodes only")
    q, pose = record["q"], record["pose"]
    t = loop.Trial(m, dict(case, q0=q[-1], initial=pose[-1]), seed, limit)
    t.env.history[:] = record["history"]
    tip = identify.transform(
        geometry.forward(q[:1], t.env.extension)[0, :2], t.env.correction
    )
    t.exposure = (pose[0], tip, q[0])
    t.modal_handover = t.handover
    if warm:
        # Approximate the previous normalized RTC prefix by inverting the
        # deployed action normalization on the logged velocities.
        t.previous = (
            2 * (record["prefix"] - net.lo[1]) / (net.hi[1] - net.lo[1] + 1e-6) - 1
        )
        t.pending = record["pending"].copy()
        t.handover = len(t.pending)
    return t


def branch(m, records, cam, net, adapter, args, warm):
    trials = [restart(m, r, args.seed, args.limit, net, warm) for r in records]
    if getattr(args, "control_fit", None):
        for t in trials:
            t.env.weights = np.asarray(
                args.control_fit["servo" if t.posture else "early_servo"]
            )
    while True:
        batches = defaultdict(list)
        for t in trials:
            if not t.done:
                batches[len(t.previous) if t.previous is not None else 0].append(t)
        if not batches:
            break
        for n, active in batches.items():
            images = []
            for t in active:
                prev = (t.pose[-2], t.tip[-2], t.q[-2]) if t.env.frame else t.exposure
                images.append(
                    cam.draw(
                        t.env.pose,
                        t.env.tip,
                        t.env.goal,
                        wrist_state=prev if args.track_wrist else None,
                    )
                )
            images = np.stack(images)
            if adapter is not None:
                images[:, 1] = adapter.apply_rgb(images[:, 1].copy())
            states = np.array([np.r_[t.env.q, 0] for t in active])
            noise = np.stack(
                [t.rng.standard_normal((16, 32), dtype=np.float32) for t in active]
            )
            prefix = np.stack([t.previous for t in active]) if n else None
            norm, act = net.predict(images, states, prefix, noise)
            if not np.isfinite(act).all() or not np.isfinite(norm).all():
                raise ValueError("nonfinite prediction")
            for t, p, a in zip(active, norm, act, strict=True):
                t.advance(p, a)
                t.handover = t.modal_handover
    return [metrics(t.ious, t.eef, t.rule, t.limit) for t in trials]


def summary(rows, key):
    sample = [r[key] for r in rows]
    return {
        "n": len(sample),
        "hits": sum(s["hit"] is not None for s in sample),
        "crossings": sum(s["crossing"] is not None for s in sample),
        "censored": sum(s["censored"] for s in sample),
        "median_early_max_y_gain_mm": float(
            np.median([s["early_max_y_gain_mm"] for s in sample])
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=loop.BASE / "outputs/real2sim/pusht")
    p.add_argument(
        "--camera", type=Path, default=loop.BASE / "datasets/jeju_pusht/camera"
    )
    p.add_argument(
        "--select", nargs="+", help="training checkpoint prefix or prefix/condition"
    )
    p.add_argument(
        "--limit", type=int, default=150, help="ticks from request, at 15 Hz"
    )
    p.add_argument(
        "--min-iou",
        type=float,
        help="optional tighter placement trigger, scoring thresholds unchanged",
    )
    p.add_argument(
        "--next-tick",
        action="store_true",
        help="use the training-fitted next-tick servo response",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wrist", choices=["raw", "color"], default="color")
    p.add_argument("--track-wrist", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--cold", action="store_true", help="also discard the prior chunk at restart"
    )
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="check camera support and RTC history on CPU",
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.limit < 1:
        p.error("--limit must be positive")
    rev = json.loads((args.root / "current.json").read_text())["revision"]
    m = json.loads((args.root / "snapshots" / rev / "manifest.json").read_text())
    m = loop.partition(m, "train")
    plan = loop.groups(m, args.camera)
    keys = []
    for selector in args.select or [""]:
        prefix, _, condition = selector.partition("/")
        matches = [
            k
            for k, g in plan.items()
            if g["settings"]["checkpoint"].startswith(prefix)
            and (not condition or condition == k[1])
        ]
        if not matches:
            p.error(f"no training cell matches {selector}")
        keys.extend(k for k in matches if k not in keys)
    base = args.root / "closed_loop" / rev
    rule = m["scoring"]["rules"]["calibrated"]
    args.control_fit = loop.load_control(base, m) if args.next_tick else None
    if args.min_iou is None:
        args.min_iou = rule["iou_threshold"]
    if not rule["iou_threshold"] <= args.min_iou <= 1.0:
        p.error("--min-iou must be at least the scoring threshold and at most 1")
    modes = ["camera"]
    adapter = None
    loop.cv2.setNumThreads(1)
    if not args.prepare_only:
        from dual_flexiv_control.real2sim.pusht.closed_loop.pi05 import JejuPolicy

        net = JejuPolicy()
        modes.append("warm")
        if args.cold:
            modes.append("cold")
        if args.wrist == "color":
            from dual_flexiv_control.real2sim.pusht.closed_loop.wrist import WristRGB

            adapter = WristRGB.load(base / "wrist" / "color.safetensors", rev)
    result = {
        "revision": rev,
        "rule": rule,
        "limit": args.limit,
        "min_iou": args.min_iou,
        "seed": args.seed,
        "wrist": args.wrist,
        "track_wrist": args.track_wrist,
        "next_tick": args.next_tick,
        "cells": {},
        "rows": [],
    }
    for dataset, condition in keys:
        group = plan[dataset, condition]
        settings = group["settings"]
        label = f"{settings['checkpoint']}/{condition}"
        files = data_files(args.camera / dataset)
        records = []
        skipped = Counter()
        for case in group["cases"]:
            record = prepare(args.root, files, case, rule, args.limit, args.min_iou)
            if isinstance(record, str):
                skipped[record] += 1
            else:
                records.append(record)
        rows = [
            {
                "id": r["case"]["id"],
                "cell": label,
                "request": r["request"],
                "initial_iou": float(
                    success.overlaps(r["pose"][-1:], r["case"]["goal"])[0]
                ),
                "handover": len(r["pending"]),
                "overlap": len(r["prefix"]),
                "camera": r["camera"],
            }
            for r in records
        ]
        if rows and not args.prepare_only:
            net.load(group["server"], settings["prompt"])
            cam = loop.Cameras(
                base / "assets", loop.view(condition, settings["camera"])
            )
            for mode in modes[1:]:
                values = branch(m, records, cam, net, adapter, args, mode == "warm")
                for row, v in zip(rows, values, strict=True):
                    row[mode] = v
            del cam
        report = {"skipped": dict(skipped)}
        if rows:
            report.update({k: summary(rows, k) for k in modes})
        result["rows"].extend(rows)
        result["cells"][label] = report
        print(label, json.dumps(report), flush=True)
    if result["rows"]:
        result["summary"] = {k: summary(result["rows"], k) for k in modes}
        print(json.dumps(result["summary"], indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
