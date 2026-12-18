"""Reconstruct the Dec 1 Extra hard wrist table from three bf71 training clips.

    outputs/real2sim/pusht-venv/bin/python scripts/build_pusht_december_wrist.py

Requires ffmpeg with software AV1 decoding. Uses the recorded joints at t-1.
Only the December camera should replace Cameras.texture and Cameras.hand.
The renderer still applies its own hand mask, shade, RGB tint and WristRGB.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dual_flexiv_control.real2sim.pusht import geometry, render
from dual_flexiv_control.real2sim.pusht.closed_loop import camera

BASE = ROOT / "outputs/real2sim/pusht/closed_loop/1fcac7ed9149d815"
INPUT = ROOT / "outputs/real2sim/pusht-work/perclip/extra"
# Center of the goal outline in each rectified wrist mosaic (millimeters).
# These register the fabric across recordings, independently of the static camera.
CENTERS = {61: (469, -19), 65: (478, -19), 71: (478, -19)}
RETURN = (34, 317)
# Peaks of pairwise SIFT match displacements on rectified table pixels.
# The second row of flowers is staggered by nearly half a repeat.
REPEAT = np.array([[328.0, -154.0], [-13.0, 319.0]])
SIZE = (328, 313)
LATTICE = np.eye(3)
LATTICE[:2, :2] = REPEAT / SIZE
STRIDE = 20
# Cool undertone after removing illumination. The camera adds its own
# bounded room tint, shadows and contrast correction during rollouts.
BASE_RGB = [70, 98, 126]
PIXELS = np.indices((252, 448))[::-1].reshape(2, -1).T


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def recording(number, source):
    file = f"chunk-000/file-{number:03d}"
    video = source / "videos/observation.images.wrist_left" / (file + ".mp4")
    table = source / "data" / (file + ".parquet")
    rows = pq.read_table(
        table, columns=["episode_index", "frame_index", "timestamp", "viz.left.q"]
    )
    n = len(rows)
    if (
        not np.all(np.asarray(rows["episode_index"]) == number - 1)
        or not np.array_equal(rows["frame_index"], np.arange(n))
        or not np.allclose(rows["timestamp"], np.arange(n) / 15, atol=1e-5)
    ):
        raise ValueError(f"wrong episode or timebase in {table}")
    q = np.asarray(rows["viz.left.q"].to_pylist())
    joints = q[np.maximum(0, np.arange(0, n, STRIDE) - 1)]
    tips = geometry.forward(joints, 0.25)[:, :2]
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-vf",
            rf"select=not(mod(n\,{STRIDE})),scale=448:252:flags=area",
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    images = np.frombuffer(data, dtype=np.uint8).reshape(-1, 252, 448, 3)
    if len(images) != len(joints):
        raise ValueError(f"frame count mismatch for {video}")
    info = {
        "episode": number - 1,
        "file": number,
        "center_mm": CENTERS[number],
        "sampled": len(images),
        "video_sha256": sha(video),
        "joints_sha256": hashlib.sha256(q.tobytes()).hexdigest(),
    }
    return zip(images, joints, tips, strict=True), info


def rectify(frame, ground, exclude):
    """Remove local lighting and fold the table into one period.

    Use green under blue light because the blue channel often saturates.
    Exclude the hand, target markings and table edges before aggregation.
    """
    ch = 0 if frame[..., 0].mean() > 40 else 1
    layer = np.float32(frame[..., ch])
    blur = cv2.GaussianBlur(layer, (0, 0), 12)
    bg = cv2.GaussianBlur(np.clip(layer, 0.7 * blur, 1.25 * blur), (0, 0), 12)
    contrast = np.clip(layer / (bg + 5) - 0.955, -0.50, 0.32)
    xy = geometry.project(np.linalg.inv(ground), PIXELS).reshape(252, 448, 2)
    valid = (bg > 35) & (bg < 221) & (exclude == 0)
    valid &= (abs(xy[..., 0] + 75) < 275) & (abs(xy[..., 1]) < 350)
    markers = np.zeros_like(exclude)
    cv2.polylines(
        markers, [camera.polygon(ground, render.OUTLINE * 1030)], True, 255, 22
    )
    ring = camera.polygon(ground, np.array([RETURN]))[0]
    if (abs(ring) < 800).all():
        cv2.circle(markers, ring, 40, 255, -1)
    contrast[(~valid) | (markers > 0)] = np.nan

    h = ground @ LATTICE
    center = geometry.project(np.linalg.inv(h), np.array([[224, 126]]))[0]
    offset = np.rint(center / SIZE) * SIZE
    h[:, 2] += h[:, :2] @ (offset - SIZE)
    tile = cv2.warpPerspective(
        contrast,
        h,
        (2 * SIZE[0], 2 * SIZE[1]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderValue=np.nan,
    )
    samples = np.vstack(np.hsplit(tile, 2)).reshape(4, SIZE[1], SIZE[0])
    count = np.isfinite(samples).sum(0)
    folded = np.nansum(samples, 0) / np.where(count > 0, count, np.nan)
    return np.float32(folded), ch


def align(tile, reference):
    """Compensate small cloth and wrist registration errors with periodic flow."""
    pad = 40

    def extended(values, gain):
        image = np.uint8(np.clip(164 + np.nan_to_num(values) * gain, 0, 255))
        return np.pad(image, pad, mode="wrap")

    flow = cv2.calcOpticalFlowFarneback(
        extended(reference, 590), extended(tile, 390), None, 0.5, 3, 43, 3, 5, 1.2, 0
    )[pad:-pad, pad:-pad]
    grid = np.indices(reference.shape, dtype="f")[::-1].transpose(1, 2, 0)
    return cv2.remap(
        tile,
        grid + np.clip(flow, -12, 12),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )


def recover(samples, channels):
    # The block, cups and their shadows are transient outliers in the folded tile.
    reference = np.nanmedian(samples, axis=0)
    for _ in range(2):
        aligned = np.array([align(a, reference) for a in samples])
        reference = np.nanmedian(aligned, axis=0)
    if not np.isfinite(reference).all():
        raise ValueError("incomplete fabric coverage")
    bands = []
    for ch, low, high in [(0, 0.06, 0.12), (1, 0.08, 0.06)]:
        # Fall back to the pooled pattern in poorly observed color channels.
        values = np.concatenate([aligned[channels == ch], reference[None]])
        bands.append(
            np.clip(np.nanmedian(values, axis=0), reference - low, reference + high)
        )
    detail = np.dstack((bands[0], bands[1], bands[1]))
    return np.uint8(np.clip((1 + detail * 1.95) * BASE_RGB, 0, 255))


def texture(tile):
    xy = np.indices((1400, 1400), dtype="f")[::-1].transpose(1, 2, 0) - 700
    coords = xy @ np.float32(np.linalg.inv(LATTICE[:2, :2]).T)
    rgb = cv2.remap(tile, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    # Draw once in goal coordinates, never inside the repeated tile.
    ink = (104, 25, 30)
    outline = np.rint(render.OUTLINE * 1030 + 700).astype(np.int32)
    cv2.polylines(rgb, [outline], True, ink, 4, cv2.LINE_AA)
    cv2.circle(rgb, tuple(np.array(RETURN) + 700), 15, ink, 4, cv2.LINE_AA)
    return rgb


def hand(images, mask):
    """Register the rigid black tool to the original renderer's silhouette."""
    # Relative to the old wrist mask the December pole shifted 9 pixels right.
    # Use robust dark quantiles to reject glimpses of the moving table at edges.
    sample = np.percentile(images.max(axis=3), 35, axis=0)
    sample = cv2.warpAffine(
        sample,
        np.float32([[1, 0, -9], [0, 1, 0]]),
        camera.SIZE,
        borderMode=cv2.BORDER_REPLICATE,
    )
    neutral = np.clip(sample[..., None] * [0.44, 0.59, 0.87], 0, 255)
    neutral[mask == 0] = 0
    return np.uint8(neutral)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=INPUT)
    parser.add_argument("--out", type=Path, default=BASE / "december/assets")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rig = camera.Cameras(BASE / "assets", "hard")
    exclude = cv2.dilate(rig.mask, np.ones((21, 21), dtype="u1"))
    samples, channels, images, records = [], [], [], []
    for number, center in CENTERS.items():
        rows, info = recording(number, args.source)
        records.append(info)
        for frame, joints, tip in rows:
            world = np.diag([0.001, 0.001, 1.0])
            world[:2, 2] = np.array(center) * 0.001 - tip
            plane = camera.wrist_planes(rig.wrist, joints)[1] @ world
            tile, ch = rectify(frame, plane, exclude)
            images.append(frame)
            samples.append(tile)
            channels.append(ch)
    tile = recover(np.stack(samples), np.array(channels))
    cloth = texture(tile)
    images = np.stack(images)
    tool = hand(images, rig.mask)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "wrist_texture.npy", cloth)
    if not cv2.imwrite(str(out / "wrist.png"), tool[..., ::-1]):
        raise OSError(out / "wrist.png")
    metadata = {
        "condition": "Extra hard",
        "training_checkpoint": "bf713330bb932ee9",
        "date": "2026-12-01",
        "inputs": records,
        "source_stride": STRIDE,
        "joint_lag_frames": 1,
        "rate_hz": 15,
        "basis_columns_mm": REPEAT.tolist(),
        "return_center_mm": RETURN,
        "base_rgb": BASE_RGB,
        "observed_nonhand_rgb": images[:, exclude == 0].mean(axis=(0, 1)).tolist(),
        "texture_rgb": cloth.mean(axis=(0, 1)).tolist(),
        "note": "Goal-relative millimeters. Neutral fabric and hand before existing camera shade, tint and wrist correction. Does not reproduce the full LED extremes.",
        "sha256": {
            p.name: sha(p)
            for p in (
                Path(__file__),
                Path(camera.__file__),
                out / "wrist_texture.npy",
                out / "wrist.png",
            )
        },
    }
    (out / "wrist.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(out, metadata["sha256"])


if __name__ == "__main__":
    main()
