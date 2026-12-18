"""Compare two renderers on saved motions or export a fresh 3D policy run."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import render_pusht_replicates as videos
from PIL import Image, ImageDraw, ImageFont
from pusht3d import MeshCameras

from dual_flexiv_control.real2sim.pusht import success


def frames(cam, trace, meta, record, start, stop):
    for t in range(start, stop):
        s = max(0, t - 1)
        phase = (
            videos.december.light_phase(meta["seed"], meta["position"], t)
            if record["condition"] == "hard"
            else 0
        )
        wrist = tuple(trace[k][s] for k in ("pose", "tip", "q"))
        pair = cam.draw(
            trace["pose"][t],
            trace["tip"][t],
            trace["goal"],
            q=trace["q"][t],
            wrist_state=wrist,
            phase=phase,
        )
        yield pair


def matched(base, cache, meta, dest):
    """Hold all joints, object poses and time indices fixed for both cameras."""
    font_dir = Path("/usr/share/fonts/truetype/lato")
    label = ImageFont.truetype(str(font_dir / "Lato-Bold.ttf"), 21)
    detail = ImageFont.truetype(str(font_dir / "Lato-Regular.ttf"), 17)
    report = {}
    for rec in meta["records"]:
        old = np.load(cache / (rec["condition"] + ".npy"), mmap_mode="r")
        with np.load(rec["path"]) as f:
            tr = dict(f)
        cam = MeshCameras(base, rec["view"])
        count = len(tr["q"])
        if count != len(old) or count < 2:
            raise ValueError("Mismatched or empty camera trace")
        # Use a window around the peak overlap in the original trajectory.
        start = min(max(0, rec["peak_tick"] - 160), max(0, count - 210))
        previous = None
        changes = []
        stop = min(start + 210, count)
        for tick, pair in enumerate(frames(cam, tr, meta, rec, start, stop), start):
            current = np.stack((old[tick, 0], pair[0])).astype(np.int16)
            if previous is not None:
                changes.append(np.abs(current - previous).mean(axis=(1, 2, 3)))
            previous = current
            im = Image.new("RGB", (944, 364), "#10171e")
            draw = ImageDraw.Draw(im)
            draw.text(
                (20, 15),
                rec["level"] + "    /    " + f"{tick / 15:.1f} s",
                font=label,
                fill="white",
            )
            draw.text(
                (924, 18),
                "Identical simulated motion    ·    2× playback",
                font=detail,
                anchor="ra",
                fill="#b8c6d6",
            )
            for j, (title, frame, color) in enumerate(
                [
                    ("Nearest frame", old[tick, 0], "#bac8dc"),
                    ("3D arm and real textures", pair[0], "#61e4c1"),
                ]
            ):
                x = 20 + 456 * j
                draw.text((x, 55), title, font=label, fill=color)
                im.paste(
                    Image.fromarray(frame).resize(
                        (448, 252), Image.Resampling.BILINEAR
                    ),
                    (x, 92),
                )
            if tick == start + 75:
                im.save(
                    dest / (rec["level"].lower().replace(" ", "-") + "-matched.png")
                )
            yield im
        nearest, mesh = np.percentile(changes, 95, axis=0)
        report[rec["level"]] = {
            "start": start,
            "stop_exclusive": stop,
            "p95_mean_absolute_static_rgb_change_0_255": {
                "nearest": float(nearest),
                "mesh": float(mesh),
            },
        }
    (dest / "matched.json").write_text(json.dumps(report, indent=2))


def fresh(base, run, meta, scratch, dest):
    """Reconstruct every tick with the same lag, clock and wrist color adapter."""
    from dual_flexiv_control.real2sim.pusht.closed_loop.wrist import WristRGB

    adapter = WristRGB.load(base / "wrist/color.safetensors", base.name)
    folder = run / str(meta["seed"]) / meta["checkpoint"]
    scratch.mkdir(parents=True, exist_ok=True)
    for rec in meta["records"]:
        key = rec["condition"]
        path = folder / key / f"{meta['position']:02d}.npz"
        with np.load(path) as f:
            tr = dict(f)
        ev = success.evidence(tr["ious"], tr["eef"], meta["rule"])
        n = len(tr["q"])
        rec.update(
            path=str(path.resolve()),
            ticks=n - 1,
            peak_tick=int(np.argmax(tr["ious"])),
            first_hit=ev["first_success_frame"],
        )
        print(
            rec["level"],
            n - 1,
            "peak",
            round(float(max(tr["ious"])), 4),
            ev,
            flush=True,
        )
        rgb = np.lib.format.open_memmap(
            scratch / (key + ".npy"),
            mode="w+",
            dtype=np.uint8,
            shape=(n, 2, 126, 224, 3),
        )
        cam = MeshCameras(base, rec["view"])
        for start in range(0, n, 24):
            stop = min(start + 24, n)
            batch = np.stack(list(frames(cam, tr, meta, rec, start, stop)))
            batch[:, 1] = adapter.apply_rgb(batch[:, 1].copy(), None)
            rgb[start:stop] = batch
        rgb.flush()
    (scratch / "metadata.json").write_text(json.dumps(meta, indent=2))
    videos.export_videos(scratch, dest)


def native(base, run, meta, dest):
    """First 30 seconds of each new rollout, at the rasterizer's full resolution."""
    folder = run / str(meta["seed"]) / meta["checkpoint"]
    scenes = []
    for rec in meta["records"]:
        path = folder / rec["condition"] / f"{meta['position']:02d}.npz"
        with np.load(path) as f:
            scenes.append((rec, MeshCameras(base, rec["view"]), dict(f)))
    if len(scenes) != 4:
        raise ValueError("Expected four conditions")
    dest.mkdir(exist_ok=True, parents=True)
    label = ImageFont.truetype("/usr/share/fonts/truetype/lato/Lato-Bold.ttf", 20)
    detail = ImageFont.truetype("/usr/share/fonts/truetype/lato/Lato-Regular.ttf", 17)

    def grid():
        for t in range(min(450, *(len(z["q"]) for _, _, z in scenes))):
            im = Image.new("RGB", (944, 644), "#10171e")
            draw = ImageDraw.Draw(im)
            draw.text(
                (20, 16), "Push T    /    3D simulation", font=label, fill="#68e3c0"
            )
            draw.text(
                (924, 17),
                f"Table cameras     ·     {t / 15:.1f} s     ·     2× playback",
                anchor="ra",
                font=detail,
                fill="#bbc5d4",
            )
            for i, (rec, cam, z) in enumerate(scenes):
                phase = (
                    videos.december.light_phase(meta["seed"], meta["position"], t)
                    if rec["condition"] == "hard"
                    else 0
                )
                rgb = cam.external(
                    z["pose"][t], z["tip"][t], z["goal"], z["q"][t], phase
                )
                x, y = 20 + 456 * (i % 2), 54 + 292 * (i // 2)
                draw.text((x, y), rec["level"], font=label, fill="white")
                im.paste(Image.fromarray(rgb), (x, y + 30))
            if t == 76:
                im.save(dest / "native.png")
            yield im

    videos.encode(grid(), dest / "native.mp4", fps=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        type=Path,
        default=Path("outputs/real2sim/pusht/closed_loop/1fcac7ed9149d815"),
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("outputs/real2sim/pusht-work/perclip/replicates/cameras"),
    )
    parser.add_argument(
        "--run",
        help="Use a new mesh run with the cache's policy, seed and position. Omit to compare identical motions.",
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="Show the first 30 seconds of --run at native table resolution",
    )
    opt = parser.parse_args()
    if opt.native and not opt.run:
        parser.error("--native requires --run")
    cv2.setNumThreads(1)
    meta = json.loads((opt.cache / "metadata.json").read_text())
    dest = opt.base / "mesh/renders"
    dest.mkdir(parents=True, exist_ok=True)
    if opt.run:
        from eval_pusht3d import mesh_signature

        if Path(opt.run).name != opt.run:
            parser.error("Expected one mesh run name")
        run = opt.base / "mesh/rollouts" / opt.run
        if json.loads((run / "run.json").read_text())["mesh"] != mesh_signature(
            opt.base
        ):
            raise ValueError("Mesh inputs changed since rollout")
        if opt.native:
            native(opt.base, run, meta, dest / opt.run)
        else:
            fresh(
                opt.base, run, meta, opt.cache.parent / "mesh" / opt.run, dest / opt.run
            )
    else:
        videos.encode(
            matched(opt.base, opt.cache, meta, dest), dest / "matched.mp4", fps=30
        )


if __name__ == "__main__":
    main()
