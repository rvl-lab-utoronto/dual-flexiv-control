"""Build camera assets only from the training split of the Jeju cohort."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import geometry, identify, policy, render
from .data import groups, video_files
from .partition import partition


def extract(args):
    path, video, obs, correction = args
    if path.exists():
        return
    with np.load(obs) as z:
        valid = np.flatnonzero(z["confidence"] >= 0.76)
        frames = len(z["q"])
        xy = identify.transform(geometry.forward(z["q"], 0.25)[:, :2], correction)
        poses = z["pose"]
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-threads",
        "2",
        "-i",
        str(video),
        "-filter_threads",
        "1",
        "-vf",
        "select=not(mod(n\\,8)),scale=448:252:flags=area",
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
    raw = subprocess.check_output(cmd)
    images = np.frombuffer(raw, np.uint8).reshape(-1, 252, 448, 3)
    idx = np.arange(0, frames, 8)
    if abs(len(images) - len(idx)) > 1:
        raise ValueError((video, len(images), len(idx)))
    idx = idx[: len(images)]
    take = np.isin(idx, valid)
    np.savez(
        path,
        rgb=images[: len(idx)][take],
        xy=xy[idx[take]],
        pose=poses[idx[take]],
        frame=idx[take],
    )


def collect(m, root, camera, cache):
    tasks = []
    for (d, c), g in groups(m, camera).items():
        if g["cases"][0]["split"] != "train":
            continue
        files = video_files(camera, d)
        folder = cache / (
            c + "_" + g["settings"]["camera"] + "_" + g["settings"]["checkpoint"]
        )
        folder.mkdir(parents=True, exist_ok=True)
        for e in g["cases"]:
            i = int(Path(e["id"]).stem[2:])
            if e["split"] != "train":
                raise ValueError(e["id"])
            for kind, video in zip(("external", "wrist"), files[i], strict=True):
                if not video.exists():
                    continue
                tasks.append(
                    (
                        folder / f"{kind}-{i}.npz",
                        video,
                        root / "observations" / e["file"],
                        policy.Environment(m, e).correction,
                    )
                )
    print(len(tasks), "training videos", flush=True)
    with ThreadPoolExecutor(12) as pool:
        for _ in pool.map(extract, tasks):
            pass


def build(m, cache, dest, configs):
    from .camera import ORIGIN, planes, polygon, view

    dest.mkdir(parents=True, exist_ok=True)
    output = {}
    fingers = []
    for folder in sorted(cache.iterdir()):
        c, slot, ckpt = (
            folder.name.split("_", 1)[0],
            folder.name.split("_", 1)[1].rsplit("_", 1)[0],
            folder.name.rsplit("_", 1)[1],
        )
        name = view(c, slot)
        dataset = next(
            d
            for (d, cond), g in configs.items()
            if g["settings"]["checkpoint"] == ckpt and cond == c
        )
        goals = {
            int(Path(e["id"]).stem[2:]): e["goal"]
            for e in m["episodes"]
            if e["id"].startswith(dataset + "/") and e["split"] == "train"
        }
        hs = planes(name)
        for f in sorted(folder.glob("wrist*")):
            if int(f.stem.split("-")[1]) not in goals:
                raise ValueError(f"unexpected wrist asset {f}")
            with np.load(f) as z:
                fingers.extend(z["rgb"][::15].copy())
        items = []
        # Retain spatially distributed backgrounds. No actions, times or policy
        # identifiers are stored in the renderer.
        seen = set()
        for f in sorted(folder.glob("external*")):
            goal = goals[int(f.stem.split("-")[1])]
            with np.load(f) as z:
                for img, xy, p in zip(z["rgb"], z["xy"], z["pose"], strict=True):
                    cell = tuple(np.round(xy / 0.009))
                    if cell in seen:
                        continue
                    seen.add(cell)
                    mask = np.zeros(img.shape[:2], np.uint8)
                    pts = render.world(p) - ORIGIN
                    for h in hs:
                        cv2.fillPoly(mask, [polygon(h, pts)], 1)
                    mask = cv2.dilate(mask, np.ones((17, 17), np.uint8))
                    items.append((img.copy(), mask, xy, goal))
        sample = np.random.default_rng(5).permutation(len(items))[:100]
        stack = np.float32([items[i][0] for i in sample])
        masks = np.array([items[i][1] for i in sample])
        backup = np.median(stack, axis=0)
        stack[masks > 0] = np.nan
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            board = np.nanmedian(stack, axis=0)
        board = np.uint8(np.where(np.isfinite(board), board, backup))
        print(folder.name, len(items), flush=True)
        for img, mask, xy, goal in items:
            cv2.copyTo(board, mask, img)
            output.setdefault(name, []).append((img, xy, goal))
    for name, items in output.items():
        rgb, xy, goals = zip(*items, strict=True)
        np.savez(dest / (name + ".npz"), rgb=np.array(rgb), xy=xy, goal=goals)
    hand = np.median(np.stack(fingers[::4]), axis=0).astype(np.uint8)
    cv2.imwrite(str(dest / "wrist.png"), hand[:, :, ::-1])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/real2sim/pusht"))
    p.add_argument("--camera", type=Path, default=Path("datasets/jeju_pusht/camera"))
    a = p.parse_args()
    revision = json.loads((a.root / "current.json").read_text())["revision"]
    m = json.loads((a.root / "snapshots" / revision / "manifest.json").read_text())
    cv2.setNumThreads(1)
    path = a.root / "closed_loop" / revision
    m = partition(m, "train")
    configs = groups(m, a.camera)
    collect(m, a.root, a.camera, path / "frames")
    build(m, path / "frames", path / "assets", configs)
