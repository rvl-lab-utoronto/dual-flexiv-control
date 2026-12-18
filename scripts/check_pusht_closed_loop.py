"""Audit commanded joint integration and refit policy camera planes on training data."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize

from dual_flexiv_control.real2sim.pusht import render
from dual_flexiv_control.real2sim.pusht.closed_loop import camera, controller, data
from dual_flexiv_control.real2sim.pusht.closed_loop.partition import partition


def control_errors(cases, dataset):
    rows = pq.read_table(
        sorted((dataset / "meta/episodes").glob("*/*.parquet")),
        columns=["episode_index", "data/file_index"],
    ).to_pylist()
    index = {r["episode_index"]: int(r["data/file_index"]) for r in rows}
    errors = []
    free = []
    schedule = Counter()
    for e in cases:
        file_id = index[int(Path(e["id"]).stem[2:])]
        t = pq.read_table(
            dataset / f"data/chunk-000/file-{file_id:03d}.parquet",
            columns=["eval.controller_action.left", "action", "eval.chunk_step"],
        )
        q, a, k = [np.array(t[j].to_pylist()) for j in t.column_names]
        k = k.ravel()
        starts = np.flatnonzero(k[1:] < k[:-1]) + 1
        schedule.update(
            zip(
                np.diff(starts - k[starts]).astype(int),
                k[starts][1:].astype(int),
                strict=True,
            )
        )
        home = np.array(e["home"]) if e["home"] else controller.HOME
        # Only check consecutive indices in the same prediction. Across a
        # handoff, integration starts from another command several ticks ago.
        for s in range(1, len(q), 9):
            if k[s] != k[s - 1] + 1:
                continue
            pred = controller.integrate(
                q[s - 1], a[s : s + 1, :7], e["at"][:10] >= "2026-11-18", home
            )[0]
            errors.append(np.linalg.norm(pred - q[s]))
            free.append(np.linalg.norm(q[s - 1] + a[s, :7] / 15 - q[s]))
    stride, delay = schedule.most_common(1)[0][0]
    return {
        "command_samples": len(errors),
        "median_error_rad": float(np.median(errors)),
        "p95_error_rad": float(np.percentile(errors, 95)),
        "unconstrained_median_rad": float(np.median(free)),
        "modal_stride": int(stride),
        "modal_handover": int(delay),
    }


# Approximate poses from the three views and the arm, before fitting. The
# nominal camera uses the checker anchors in real2sim_pusht.yaml instead.
START = {
    "wrist": [[430, -1230, 274], [-1320, -70, 47], [-1.8, 0.15, 1]],
    "easy_aug_right": [[430, -195, 304], [-35, -390, 200], [0.60, 0.50, 1]],
    "medium": [[-215, -378, 231], [-355, 192, 143], [0.47, -0.41, 1]],
    "easy_aug_left": [[-215, -378, 230], [-355, 192, 143], [0.47, -0.41, 1]],
    "hard": [[-190, -404, 237], [-54, 129, 146], [0.596, -0.775, 1]],
}


def fit_cap(name, files):
    wrist = name == "wrist"
    samples = []
    for f in sorted(files):
        with np.load(f) as z:
            rgb, pose, tip = z["rgb"], z["pose"], z["xy"]
        for k in range(0, len(rgb), 3):
            r, g, b = cv2.split(rgb[k].astype(np.float32))
            mask = np.clip((np.minimum(g - r, b - r) - 24) / 35, 0, 1) * np.clip(
                (g - 55) / 40, 0, 1
            )
            if wrist:
                mask[145:, 180:] = 0
            if mask.sum() < (750 if wrist else 950):
                continue
            p = pose[k].copy()
            p[:2] -= tip[k] if wrist else camera.ORIGIN
            if wrist and np.linalg.norm(p[:2]) > 0.27:
                continue
            samples.append((mask, p))
    if not samples:
        raise ValueError(f"missing camera evidence for {name}")
    np.random.default_rng(610).shuffle(samples)
    samples = samples[:220]
    poly = render.OUTLINE
    points = []
    normal = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0), strict=True):
        length = np.linalg.norm(b - a)
        n = int(length / 0.01)
        points.extend(np.linspace(a, b, n, endpoint=False) + (b - a) / (2 * n))
        normal.extend([np.array([a[1] - b[1], b[0] - a[0]]) / length] * n)
    idx = np.arange(len(samples))[:, None, None]
    h = np.array(START[name], dtype=float)
    scale = np.array([[100, 100, 12], [100, 100, 12], [0.35, 0.35, 0.0]])
    # Maximize contrast just inside vs. outside the eight edges. Progress
    # from a wide search band to a narrow one for sub-square calibration.
    for delta in (0.025, 0.012, 0.006, 0.003):
        images = np.array(
            [
                cv2.GaussianBlur(mask, (0, 0), delta * (320 if wrist else 130))
                for mask, _ in samples
            ]
        )
        probes = np.array([points + np.array(normal) * t for t in [delta, -delta]])
        points3 = np.array(
            [
                render.world(p, probes.reshape(-1, 2)).reshape(probes.shape)
                for _, p in samples
            ]
        )
        x, y = np.moveaxis(points3, -1, 0)

        def loss(params, x=x, y=y, images=images, h=h):
            mat = h + scale * np.r_[params, 0].reshape(3, 3)
            u, v, w = [row[0] * x + row[1] * y + row[2] for row in mat]
            vals = map_coordinates(
                images,
                [np.broadcast_to(idx, u.shape), v / w, u / w],
                order=1,
                mode="nearest",
            )
            return 100 * np.mean(vals[:, 1] - vals[:, 0]) + 0.055 * np.sum(
                np.square(params)
            )

        result = minimize(
            loss,
            np.zeros(8),
            method="BFGS",
            options={"eps": 0.001, "maxiter": 24, "gtol": 0.002},
        )
        h += scale * np.r_[result.x, 0].reshape(3, 3)
    return {"n": len(samples), "matrix": h.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/real2sim/pusht"))
    parser.add_argument(
        "--camera", type=Path, default=Path("datasets/jeju_pusht/camera")
    )
    parser.add_argument(
        "--fit",
        action="store_true",
        help="refit T cap homographies from cached training frames",
    )
    a = parser.parse_args()
    cv2.setNumThreads(1)
    revision = json.loads((a.root / "current.json").read_text())["revision"]
    manifest = json.loads(
        (a.root / "snapshots" / revision / "manifest.json").read_text()
    )
    base = a.root / "closed_loop" / revision
    base.mkdir(parents=True, exist_ok=True)
    audit = {}
    files = {k: [] for k in START}
    for (dataset, cond), g in data.groups(
        partition(manifest, "train"), a.camera
    ).items():
        if any(e["split"] != "train" for e in g["cases"]):
            continue
        audit[f"{dataset}/{cond}"] = control_errors(g["cases"], a.camera / dataset)
        slot = g["settings"]["camera"]
        f = base / "frames" / f"{cond}_{slot}_{g['settings']['checkpoint']}"
        name = camera.view(cond, slot)
        if name == "nominal":
            files["wrist"].extend(f.glob("wrist-*.npz"))
        else:
            files[name].extend(f.glob("external-*.npz"))
    (base / "control_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if a.fit:
        fits = {k: fit_cap(k, v) for k, v in files.items()}
        (base / "camera_fit.json").write_text(json.dumps(fits, indent=2) + "\n")


if __name__ == "__main__":
    main()
