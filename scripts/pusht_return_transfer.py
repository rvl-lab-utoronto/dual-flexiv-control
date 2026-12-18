"""Estimate return after placement with empirical hardware continuations.

This is a transfer estimator, separate from raw simulator SR. At first placement
plus two seconds use the matching hardware trajectories to estimate the chance
of returning without losing the T. Stop at a simultaneous hit if earlier.
"""

from collections import defaultdict

import cv2
import numpy as np
from pusht_family_fit import BASE, FAMILIES, OUT, ROOT, additional, snapshot, write_csv

from dual_flexiv_control.real2sim.pusht import geometry, success, target, vision


def camera_examples():
    """Use reset outlines from the same rig, dataset and condition only."""
    m = snapshot(BASE.name)
    table = geometry.calibrate(dict(m["config"]["calibration"], top_z_m=0.0))
    h = np.linalg.inv(table["pixel_to_xy"])
    groups = defaultdict(list)
    for fam, era, e, z, _ in additional():
        groups[fam, e["id"].split("/")[0], era, e["source"], e["condition"]].append(
            (e, z)
        )
    for (fam, _, era, source, c), entries in groups.items():
        entries.sort(key=lambda entry: entry[0]["at"])
        for a in range(0, len(entries), 5):
            batch = entries[a : a + 5]
            frames = []
            for e, z in batch:
                with np.load(ROOT / "observations" / e["file"]) as data:
                    frames.append(cv2.imdecode(data["first"], cv2.IMREAD_COLOR))
            try:
                goal, _ = target.outline_pose(frames, h)
            except ValueError:
                continue
            for e, z in batch:
                with np.load("datasets/jeju_pusht/ex/" + e["id"]) as data:
                    y = data["eef"][:, 1]
                    tracks = vision.track(
                        data["t"], data["t_len"], m["camera"]["pixel_to_xy"]
                    )
                good = tracks[:, 3] >= 0.72
                if good.mean() < 0.25:
                    continue
                iou = success.overlaps(tracks[:, :3], goal, good)
                yield fam, e, iou, y


def prepare():
    files = []
    cache = OUT / "camera"
    cache.mkdir(exist_ok=True)
    for fam, e, iou, y in camera_examples():
        hit = (iou >= 0.59) & (y >= 0.17)
        row = {
            "family": fam,
            "condition": e["condition"],
            "episode": e["id"],
            "file": e["file"],
            "placed": int(np.any(iou >= 0.59)),
            "strict": int(hit.any()),
            "human": int(e["success"]),
            "valid": float(np.isfinite(iou).mean()),
        }
        files.append(row)
        np.savez(cache / e["file"], iou=iou, y=y)
    write_csv(OUT / "camera.csv", files)
    for f in (*FAMILIES, "Uniform", "Cosmos", "all"):
        group = [r for r in files if f == "all" or r["family"] == f]
        print(
            f,
            len(group),
            sum(t["placed"] for t in group),
            sum(t["strict"] for t in group),
            sum(t["human"] for t in group),
            sum(t["human"] == t["strict"] for t in group),
        )


if __name__ == "__main__":
    prepare()
