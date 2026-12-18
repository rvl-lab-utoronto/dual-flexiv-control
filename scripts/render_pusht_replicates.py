"""Reconstruct the simulator's two RGB views from saved matched Jeju rollouts.

Use the same LeRobot environment as eval_pusht_replicates.py. The saved
controller trajectory runs at 15 Hz. Render each simulation tick including
ticks between policy queries. No policy inference or resimulation is needed.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import functools

import eval_pusht_replicates as worker
from pusht_reported import LEVELS, read

december = worker.december
loop = worker.loop


def render_pair(cam, trace, tick, seed, position, extra):
    # The wrist and static views use different points on the simulator clock.
    wrist = max(0, tick - 1)
    state = tuple(trace[field][wrist] for field in ("pose", "tip", "q"))
    kw = {"phase": december.light_phase(seed, position, tick)} if extra else {}
    return cam.draw(
        trace["pose"][tick], trace["tip"][tick], trace["goal"], wrist_state=state, **kw
    )


def observations(cam, trace, adapter, seed, position, extra, output):
    count = len(trace["ious"])
    dest = np.lib.format.open_memmap(
        output, mode="w+", dtype=np.uint8, shape=(count, 2, 126, 224, 3)
    )
    for start in range(0, count, 20):
        stop = min(count, start + 20)
        pair = np.stack(
            [
                render_pair(cam, trace, t, seed, position, extra)
                for t in range(start, stop)
            ]
        )
        pair[:, 1] = adapter.apply_rgb(pair[:, 1].copy(), None)
        dest[start:stop] = pair
    dest.flush()


def encode(frames, dest, fps=15):
    import subprocess
    from itertools import chain

    first = next(frames)
    w, h = first.size
    partial = dest.with_suffix(".partial.mp4")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{w}x{h}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(partial),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for frame in chain([first], frames):
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f"encoder failed for {dest}")
    partial.replace(dest)
    print(dest, flush=True)


def export_videos(cache, dest, comparison_only=False):

    from PIL import Image, ImageDraw, ImageFont

    info = json.loads((cache / "metadata.json").read_text())
    dest.mkdir(exist_ok=True, parents=True)
    name = info["checkpoint"]
    name = "Curriculum " + name[:2] if name[:2].isdigit() and "_" in name else name
    edge = "#0E151E"
    ink = "#F6F8FA"
    dim = "#B2C0CE"
    green = "#66E0BC"
    gold = "#FFBD72"
    threshold = info["rule"]["iou_threshold"]
    boundary = info["rule"]["min_eef_y_m"]

    @functools.cache
    def font(size, bold):
        style = "Bold" if bold else "Regular"
        path = Path(f"/usr/share/fonts/truetype/lato/Lato-{style}.ttf")
        return ImageFont.truetype(
            str(path) if path.exists() else "DejaVuSans.ttf", size
        )

    def text(img, x, y, s, size=18, color=ink, bold=False, right=False):
        ImageDraw.Draw(img).text(
            (x, y), s, fill=color, font=font(size, bold), anchor="rm" if right else "lm"
        )

    scenes = []
    for entry in info["records"]:
        pair = np.load(cache / (entry["condition"] + ".npy"), mmap_mode="r")
        with np.load(entry["path"], allow_pickle=False) as data:
            iou, ys = data["ious"], data["eef"]
        if len(pair) != len(iou) or len(pair) != entry["ticks"] + 1:
            raise ValueError("camera and rollout lengths disagree")
        scenes.append({**entry, "rgb": pair, "iou": iou, "y": ys})

    def panel(img, x, y, scene, tick, wide):
        k = min(tick, scene["ticks"])
        overlap = scene["iou"][k]
        eef = scene["y"][k]
        w, h = (448, 252) if wide else (336, 189)
        gap = 8
        width = 2 * w + gap
        status, c = "In progress", dim
        if k == scene["ticks"]:
            status, c = (
                ("Success", green)
                if scene["first_hit"] is not None
                else ("Timeout", gold)
            )
        elif overlap >= threshold:
            status, c = "Aligned", gold
        text(img, x, y + 19, scene["level"], 23, ink, True)
        text(img, x + 146, y + 20, f"{k / 15:.1f} s", 18, dim)
        text(img, x + width, y + 20, status, 20, c, True, True)
        for idx, a in enumerate(scene["rgb"][k]):
            frame = Image.fromarray(a).resize((w, h), Image.Resampling.BILINEAR)
            img.paste(frame, (x + (w + gap) * idx, y + 42))
        y0 = y + 42 + h
        draw = ImageDraw.Draw(img)
        draw.rectangle((x, y0, x + width - 1, y0 + 2), fill="#293646")
        if k > 0:
            draw.rectangle(
                (x, y0, x + int((width - 1) * k / scene["ticks"]), y0 + 2), fill=c
            )
        text(
            img,
            x,
            y0 + 25,
            f"IoU  {overlap:.3f}",
            19,
            green if overlap >= threshold else ink,
            True,
        )
        text(
            img,
            x + 153,
            y0 + 25,
            f"EEF Y  {eef:+.3f} m",
            19,
            green if eef >= boundary else ink,
            True,
        )
        text(
            img,
            x + width,
            y0 + 25,
            "Left return" if eef >= boundary else "Outside return zone",
            17,
            green if eef >= boundary else dim,
            False,
            True,
        )

    def single(scene, tick):
        img = Image.new("RGB", (944, 432), edge)
        text(img, 20, 26, f"Push T   /   {name}   /   Simulation", 20, ink, True)
        text(img, 924, 26, "Table camera    +    Wrist camera", 17, dim, False, True)
        panel(img, 20, 51, scene, tick, True)
        text(
            img,
            20,
            410,
            f"Success requires IoU ≥ {threshold:.2f} and EEF Y ≥ +{boundary:.2f} m",
            17,
            dim,
        )
        text(
            img,
            924,
            410,
            f"Seed {info['seed']}   ·   Start {info['position']:02d}   ·   1×",
            17,
            dim,
            False,
            True,
        )
        return img

    def grid(tick):
        img = Image.new("RGB", (1424, 704), edge)
        text(img, 22, 30, f"Push T   /   {name}   /   Simulation", 24, ink, True)
        text(
            img,
            1402,
            31,
            f"Seed {info['seed']}   ·   Start {info['position']:02d}   ·   4× playback",
            19,
            dim,
            False,
            True,
        )
        for i, scene in enumerate(scenes):
            panel(img, 22 + 700 * (i % 2), 62 + 299 * (i // 2), scene, tick, False)
        text(
            img,
            22,
            678,
            "Table camera on the left   ·   Wrist camera on the right",
            18,
            dim,
        )
        text(
            img,
            1402,
            678,
            f"Success requires IoU ≥ {threshold:.2f} and EEF Y ≥ +{boundary:.2f} m",
            18,
            dim,
            False,
            True,
        )
        return img

    def overview():
        last = max(scene["ticks"] for scene in scenes)
        for tick in range(0, last, 4):
            yield grid(tick)
        final = grid(last)
        for _ in range(20):
            yield final

    if len(scenes) == 4:
        grid(96).save(dest / "comparison.png")
        encode(overview(), dest / "comparison-4x.mp4")
    if not comparison_only:
        for scene in scenes:
            stem = scene["level"].lower().replace(" ", "-")
            single(scene, 96).save(dest / f"{stem}.png")
            encode(
                (single(scene, k) for k in range(scene["ticks"] + 1)),
                dest / f"{stem}.mp4",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="replicates directory")
    parser.add_argument("--checkpoint", default="09_progress_high")
    parser.add_argument("--seed", type=int, default=14488)
    parser.add_argument("--position", type=int, default=3)
    parser.add_argument(
        "--out", type=Path, required=True, help="directory for the rendered RGB arrays"
    )
    parser.add_argument("--videos", type=Path, help="MP4 destination")
    parser.add_argument(
        "--from-cache", action="store_true", help="export existing camera arrays only"
    )
    args = parser.parse_args()
    if args.from_cache:
        if not args.videos:
            parser.error("--from-cache requires --videos")
        export_videos(args.out, args.videos)
        return
    from dual_flexiv_control.real2sim.pusht.closed_loop.wrist import WristRGB

    base = args.folder.resolve().parents[2]
    plan = read(args.folder / "plan.json")
    frozen = read(base / "ranking/stable.json")
    template, prompt = worker.candidates.training_template(base, frozen)
    if december.signature(base, frozen, prompt) != plan["benchmark"]:
        raise ValueError("different simulator or camera assets")
    if args.seed not in plan["seeds"] or not 0 <= args.position < 20:
        parser.error("unknown replicate seed or start ID")
    (job,) = [j for j in plan["jobs"] if j["checkpoint"] == args.checkpoint]
    loop.cv2.setNumThreads(1)
    adapter = WristRGB.load(base / "wrist/color.safetensors", base.name)
    root = args.folder / "rollouts" / str(args.seed)
    args.out.mkdir(exist_ok=True, parents=True)
    records = []
    for cond in job["conditions"]:
        name = loop.view(cond, worker.candidates.runner.SLOTS[cond])
        sub = Path(args.checkpoint) / cond
        if read(root / sub / "run.json") != worker.metadata(
            plan["benchmark"], job, cond, args.seed
        ):
            raise ValueError("wrong checkpoint, phase or seed")
        case = dict(
            template["cases"][cond][args.position], id=f"{sub}/{args.position:02d}.npz"
        )
        _, _, _, ev, _ = worker.rank.score.read_trajectory(
            root, case, template["rule"], None
        )
        with np.load(root / case["id"], allow_pickle=False) as data:
            trace = {k: data[k] for k in data.files}
        extra = cond == "hard"
        cam = (
            december.DecemberCameras(base / "december/assets", name)
            if extra
            else loop.Cameras(base / "assets", name)
        )
        output = args.out / f"{cond}.npy"
        observations(cam, trace, adapter, args.seed, args.position, extra, output)
        del cam
        record = {
            "level": LEVELS[cond],
            "view": name,
            "path": str(root / case["id"]),
            "condition": cond,
            "ticks": len(trace["ious"]) - 1,
            "peak_tick": int(trace["ious"].argmax()),
            "first_hit": ev["first_success_frame"],
        }
        records.append(record)
        print(record, flush=True)
    info = {
        "checkpoint": args.checkpoint,
        "position": args.position,
        "seed": args.seed,
        "rule": template["rule"],
        "records": records,
    }
    (args.out / "metadata.json").write_text(json.dumps(info, indent=2) + "\n")

    if args.videos:
        export_videos(args.out, args.videos)


if __name__ == "__main__":
    main()
