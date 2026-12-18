"""Build the December 1 static camera from the 20 bf71 training recordings.

Run from the repository with outputs/real2sim/pusht-venv/bin/python.
Only measured joints and static RGB are used from the recordings. Temporary
downsampled clips stay outside the asset directory. Each lighting condition
has its own median tabletop, with the real arm composited back on top.
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import least_squares

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))

from dual_flexiv_control.real2sim.pusht import geometry, identify, render
from dual_flexiv_control.real2sim.pusht.closed_loop import camera

ROOT = BASE / "outputs/real2sim/pusht"
REVISION = "1fcac7ed9149d815"
CHECKPOINT = "bf713330bb932ee9"
RIG = "2026-11-24_live"
STRIDE = 6
FILES = range(61, 81)


def inputs(directory, scratch):
    (meta,) = (BASE / "datasets/jeju_pusht/camera").glob("*bgroom-aux*/meta/dfc.json")
    episodes = json.loads(meta.read_text())["episodes"]
    manifest = json.loads((ROOT / "snapshots" / REVISION / "manifest.json").read_text())
    name = meta.parents[1].name
    splits = {
        e["split"] for e in manifest["episodes"] if e["id"].startswith(name + "/")
    }
    if splits != {"train"}:
        raise ValueError(f"{name} must be a training policy")
    tasks = []
    for file in FILES:
        record = episodes[str(file - 1)]
        if (
            not record["recorded_at"].startswith("2026-12-01")
            or Path(record["policy"]["server"]["checkpoint"]).name != CHECKPOINT
            or record["policy"]["camera_slots"]["static"] != "cam/aug_left/color"
            or [c["name"] for c in record["rollout"]["conditions"]] != ["hard"]
        ):
            raise ValueError(f"unexpected static calibration episode {file - 1}")
        video = directory / f"videos/observation.images.static_left/chunk-000/file-{file:03}.mp4"
        parquet = directory / f"data/chunk-000/file-{file:03}.parquet"
        tasks.append((file, video, parquet, scratch / f"clip{file}.npz", STRIDE))
    return tasks, manifest["model"]["registration"][RIG]["correction"]


def decode(item):
    file, video, parquet, dest, stride = item
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "2",
        "-i",
        str(video),
        "-filter_threads",
        "1",
        "-vf",
        f"select=not(mod(n\\,{stride})),scale=448:252:flags=area",
        "-vsync",
        "0",
        "-threads",
        "1",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    table = pq.read_table(parquet, columns=["episode_index", "viz.left.q"])
    if set(table.column("episode_index").to_pylist()) != {file - 1}:
        raise ValueError(f"wrong episode in {parquet}")
    q = np.array(table.column("viz.left.q").to_pylist())
    frames = np.arange(0, len(q), stride)
    images = np.frombuffer(subprocess.check_output(command), np.uint8).reshape(-1, 252, 448, 3)
    if abs(len(images) - len(frames)) > 1:
        raise ValueError(f"joint and video length mismatch for {video}")
    count = min(len(images), len(frames))
    # A one-frame delay minimized the pusher reprojection residual over -2..+2 frames.
    np.savez(dest, rgb=images[:count], q=q[np.maximum(0, frames[:count] - 1)])


def tip_center(img, prior):
    """Locate the end of the dark pusher in a small window under blue light."""
    u, v = np.rint(prior).astype(int)
    if not (24 < u < 423 and 40 < v < 234):
        return
    strip = img[v - 28 : v + 18, u - 24 : u + 24, 2]
    # In blue-lit frames the pusher has very low reflectance in blue.
    mask = (strip < 155).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for index in range(1, n):
        _, y, w, h, area = stats[index]
        if y != 0 or w < 6 or w > 27 or not 25 <= h < 43 or area < 150:
            continue
        end = labels[h - 6 : h] == index
        _, xx = np.nonzero(end)
        if len(xx) < 20:
            continue
        return np.array([u + xx.mean() - 24, v + h - 28 - 0.5 - 0.30 * area / h])


def fit_plane(rgb, q, xy, colors):
    top, bottom = camera.planes("hard")
    vertical = (top[:, 2] - bottom[:, 2]) / 0.032
    z = geometry.forward(q, 0.25)[:, 2] - 0.032

    def projected(h):
        out = xy @ h[:, :2].T + h[:, 2] + z[:, None] * vertical
        return out[:, :2] / out[:, 2:]

    prior = projected(top)
    indexes, pixels = [], []
    for i in np.flatnonzero(colors[:, 2] > 145):
        pt = tip_center(rgb[i], prior[i])
        if pt is not None:
            pixels.append(pt)
            indexes.append(i)

    def residual(x):
        return (projected(np.r_[x, 1].reshape(3, 3))[indexes] - pixels).ravel()

    if len(pixels) < 100:
        raise ValueError("insufficient visible pusher tips")
    fit = least_squares(residual, top.ravel()[:8], loss="soft_l1", f_scale=1.0)
    h = np.r_[fit.x, 1].reshape(3, 3)
    errors = {}
    for name, matrix in (("initial", top), ("fitted", h)):
        err = residual(matrix.ravel()[:8]).reshape(-1, 2)
        errors[name] = np.round(np.percentile(np.linalg.norm(err, axis=1), [50, 90]), 3).tolist()
    return h, len(indexes), errors


def read_goal(h):
    """Read the painted outline on the ground plane at table height.

    Pixel anchors are the eight manually picked vertices on the median
    blue-lit board, in the same order as render.OUTLINE.
    """
    k = np.array([[360, 0, 224], [0, 360, 126], [0, 0, 1]])
    a, b = (np.linalg.inv(k) @ h)[:, :2].T
    ground = h.copy()
    ground[:, 2] -= 0.032 * (k @ np.cross(a, b)) / np.linalg.norm(a)
    marks = np.array([
        [280, 143], [263, 137], [248, 154], [204, 135],
        [191, 146], [236, 166], [220, 187], [238, 196],
    ])
    points = geometry.project(np.linalg.inv(ground), marks) + camera.ORIGIN
    fit = least_squares(lambda p: (render.world(p) - points).ravel(), [0.482, 0, 0])
    return fit.x


def classify(colors):
    """Nearest exposure family, omitting frames in the middle of a light change."""
    centers = np.array([
        [1, 53, 170], [1, 96, 127], [65, 18, 26],
        [1, 83, 45], [1, 85, 84], [83, 4, 6],
    ])
    distances = np.linalg.norm(colors[:, None] - centers[None], axis=2)
    label = distances.argmin(axis=1)
    label[distances.min(axis=1) > 20] = -1
    return label


def board_for(frames, select):
    choice = np.random.default_rng(5).choice(select, min(120, len(select)), replace=False)
    return np.median(frames[choice], axis=0).astype(np.uint8)


def arm_mask(tip):
    """Approximate the foreground silhouette in the original camera calibration."""
    u, v = tip
    near = max(0, v - 180)
    left = 0.36 * (u - 330) - near * 0.25 - 23
    tilt = 0.127 * (u - 228)
    # Plate and tool. The pusher points slightly outwards from the image center.
    points = np.array(
        [
            [left - 24, -122],
            [left - 10, -88],
            [left, -77],
            [left, -43 + near * 0.20],
            [left + 20, -37 + near * 0.20],
            [tilt - 16, -39],
            [tilt - 9, -31],
            [tilt + 9, -31],
            [tilt + 13, -55],
            [16, -75],
            [33, -116],
            [43, -355],
            [left - 60, -355],
            [left - 40, -170],
        ]
    ) + [u, v]
    mask = np.zeros((252, 448), np.uint8)
    cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
    cv2.line(mask, (round(u + tilt), round(v - 42)), (round(u), round(v + 5)), 1, 12)
    # The near-camera forearm is a projected capsule. These coefficients were
    # fit to its lower edge in 12 close views from this calibration set.
    x = round(2.11 * u + 0.53 * v - 335)
    y = round(0.11 * u + 1.546 * v - 224)
    r = round(41 + near * 0.16)
    uphill = np.clip(0.88 - (u - 180) * 0.005, 0.31, 1.15)
    cv2.line(mask, (x, y - r), (x + 300, round(y - r - 300 * uphill)), 1, 2 * r)
    if v > 195:
        cv2.circle(mask, (round(u), round(v - 173)), 68, 1, -1)
    return mask


def table_mask():
    mask = np.zeros((252, 448), np.uint8)
    pts = np.array([[0, 206], [224, 44], [391, 49], [425, 145], [421, 252], [0, 252]])
    cv2.fillPoly(mask, [pts], 1)
    return mask


def remove(img, board, region, tip):
    mask = region * (1 - arm_mask(tip))
    alpha = cv2.GaussianBlur(mask * 255, (9, 9), 1.5).astype("f") / 255
    return cv2.blendLinear(img, board, 1 - alpha, alpha)


def build(directory, destination):
    cv2.setNumThreads(1)
    scratch = directory / "static"
    scratch.mkdir(exist_ok=True)
    destination.mkdir(parents=True, exist_ok=True)
    tasks, correction = inputs(directory, scratch)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(decode, tasks))
    frames, joints = [], []
    for _, _, _, path, _ in tasks:
        with np.load(path) as z:
            frames.append(z["rgb"])
            joints.append(z["q"])
    rgb = np.concatenate(frames)
    q = np.concatenate(joints)
    del frames
    tips = identify.transform(geometry.forward(q, 0.25)[:, :2], correction)
    xy = tips - camera.ORIGIN
    colors = rgb[:, ::4, ::4].mean(axis=(1, 2))
    top, detections, errors = fit_plane(rgb, q, xy, colors)
    goal = read_goal(top)
    label = classify(colors)
    boards = [board_for(rgb, np.flatnonzero(label == j)) for j in range(6)]
    region = table_mask()
    # The arm silhouette coefficients refer to the original pixel prior. Use
    # the refined plane separately for the rendered block and goal geometry.
    uv = geometry.project(camera.planes("hard")[0], xy)
    chosen = {}
    for i in np.flatnonzero(label >= 0):
        key = tuple(np.rint(tips[i] / 0.009))
        chosen.setdefault(key, i)
    indices = np.array(list(chosen.values()))
    bank = np.empty((len(indices), 252, 448, 3), np.uint8)
    for j, i in enumerate(indices):
        bank[j] = remove(rgb[i], boards[label[i]], region, uv[i])
    np.savez(
        destination / "hard.npz",
        rgb=bank,
        xy=tips[indices],
        goal=np.tile(goal, (len(indices), 1)),
    )
    np.save(destination / "static_top.npy", top)
    meta = {
        "revision": REVISION,
        "training_checkpoint": CHECKPOINT,
        "date": "2026-12-01",
        "episode_indices": [f - 1 for f in FILES],
        "sources": ["observation.images.static_left", "viz.left.q"],
        "stride": STRIDE,
        "sampled_frames": len(rgb),
        "q_offset_frames": -1,
        "registration": RIG,
        "goal": goal.tolist(),
        "static_top": top.tolist(),
        "pusher_detections": detections,
        "pusher_residual_px_p50_p90": errors,
        "cell_size_m": 0.009,
        "references": len(indices),
        "lighting_counts": dict(
            zip(
                ("blue", "cyan", "red", "green", "teal", "deep_red"),
                np.bincount(label[indices], minlength=6).tolist(),
                strict=True,
            )
        ),
        "method": "Per-light median table, projected arm mask and measured pusher fit",
        "limitations": [
            "Approximate masks can clip arm edges or retain small block fragments.",
            "Median boards suppress moving shadows. Lighting is tied to the reference pose.",
        ],
    }
    (destination / "static.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT.parent / "pusht-work/perclip/extra"
    )
    parser.add_argument(
        "--dest", type=Path, default=ROOT / "closed_loop" / REVISION / "december/assets"
    )
    args = parser.parse_args()
    build(args.input, args.dest)
