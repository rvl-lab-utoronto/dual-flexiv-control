"""Pair saved MuJoCo poses with the original DFC static camera by episode frame."""

import argparse
import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import pyarrow.parquet as pq

from dual_flexiv_control.real2sim import scene


def video_source(datasets, episode, frame):
    dataset_id, idx = episode.split("#")
    root = datasets / dataset_id.removeprefix("dfc/")
    info = json.loads((root / "meta/info.json").read_text())
    key = "observation.images.static_left"
    prefix = "videos/" + key + "/"
    fields = ["chunk_index", "file_index", "from_timestamp"]
    (row,) = pq.read_table(
        root / "meta/episodes",
        filters=[("episode_index", "=", int(idx))],
        columns=[prefix + field for field in fields],
    ).to_pylist()
    loc = {field: row[prefix + field] for field in fields}
    video = root / info["video_path"].format(video_key=key, **loc)
    return video, info["fps"], loc["from_timestamp"] + frame / info["fps"]


def render(snapshot, datasets, name):
    manifest = json.loads((snapshot / "manifest.json").read_text())
    if name not in {p["name"] for p in manifest["probes"]}:
        raise ValueError("unknown probe")
    folder = snapshot.parents[1] / "replays" / snapshot.name / name
    info = json.loads((folder / "metrics.json").read_text())
    with np.load(folder / "trajectory.npz") as data:
        poses = data["poses"]
    with np.load(snapshot / f"{name}.npz") as probe:
        video, fps, start = video_source(datasets, info["episode"], int(probe["frame"]))
        path = probe["tip"]
    xml = (snapshot / scene.tower_file(info["layers"], info.get("gap_m", 0.0))).read_text()
    sim = scene.Tower(xml, manifest["config"])
    sim.data.mocap_pos[2:, 2] = -1  # Hide the parked fingers.
    sim.model.vis.headlight.ambient[:] = 0.52
    sim.model.vis.headlight.diffuse[:] = 0.55
    sim.model.geom("table").size[:2] = 4
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [-0.015, 0, 0.105]
    cam.distance, cam.elevation = 0.405, -17
    label = info["camera"]
    left = f"DFC    /    Static left    ·    Ep. {info['episode'].split('#')[1]}"
    right = "MuJoCo    /    Replay"
    if label:
        block = sim.model.body(scene.block_name(label["layer"], label["slot"]))
        sim.model.geom_rgba[block.geomadr[0]] = [1, 0.32, 0.06, 1]
        left += f"    ·    Wrist {label['out_mm']:.1f} mm"
        right += f"    ·    Layer {label['layer']}  Slot {label['slot']:+d}    ·    Final {info['predicted_mm']:.1f} mm"

    # Frame alignment uses the recorder's nominal video clock even when tick intervals vary.
    font = "font=DejaVu Sans:fontsize=18:fontcolor=white:y=15"
    filters = (
        "[0:v]scale=640:360,setsar=1,setpts=PTS-STARTPTS[real];"
        "[1:v]setpts=PTS-STARTPTS[sim];"
        "[real][sim]hstack=inputs=2:shortest=1,pad=1280:410:0:50:color=0x172938,"
        f"drawtext={font}:x=20:text='{left}',drawtext={font}:x=660:text='{right}'[out]"
    )
    output = folder / "comparison.mp4"
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.8f}",
        "-i",
        str(video),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "640x360",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-filter_complex",
        filters,
        "-map",
        "[out]",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-crf",
        "18",
        "-preset",
        "fast",
        "-frames:v",
        str(len(path)),
        str(output),
    ]
    with (
        mujoco.Renderer(sim.model, 360, 640) as renderer,
        subprocess.Popen(command, stdin=subprocess.PIPE) as encoder,
    ):
        for i, (pose, tip) in enumerate(zip(poses, path, strict=True)):
            sim.data.qpos[:] = pose.ravel()
            sim.set_tip("left", tip)
            mujoco.mj_forward(sim.model, sim.data)
            # Move from the approach face to the exit face for the final push.
            progress = np.clip((i / len(path) - 0.72) / 0.15, 0, 1)
            cam.azimuth = 58 + 34 * (1 - np.cos(np.pi * progress))
            renderer.update_scene(sim.data, camera=cam)
            encoder.stdin.write(renderer.render().tobytes())
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/real2sim/jenga"))
    parser.add_argument("--datasets", type=Path, default=Path("datasets/dfc"))
    parser.add_argument("--probe", required=True)
    args = parser.parse_args()
    revision = json.loads((args.output / "current.json").read_text())["revision"]
    render(args.output / "snapshots" / revision, args.datasets, args.probe)
