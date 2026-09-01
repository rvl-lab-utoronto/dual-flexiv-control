#!/usr/bin/env python3
"""Render observed-versus-predicted calibration projections for every episode."""

from __future__ import annotations

import html
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from dual_flexiv_control.visualization.geometry import MOUNTS

from camera_calibration_autoresearch.calibrate import CAMERAS
from camera_calibration_autoresearch.calibrate import CONFIGS
from camera_calibration_autoresearch.calibrate import DATASET
from camera_calibration_autoresearch.calibrate import OUTPUT
from camera_calibration_autoresearch.calibrate import PUBLISHED
from camera_calibration_autoresearch.calibrate import apply
from camera_calibration_autoresearch.calibrate import decode_selected
from camera_calibration_autoresearch.calibrate import deproject
from camera_calibration_autoresearch.calibrate import depth_at
from camera_calibration_autoresearch.calibrate import episode_inventory
from camera_calibration_autoresearch.calibrate import feature_matches
from camera_calibration_autoresearch.calibrate import inverse
from camera_calibration_autoresearch.calibrate import pose_world_eef
from camera_calibration_autoresearch.calibrate import project
from camera_calibration_autoresearch.calibrate import rigid_ransac_mask
from camera_calibration_autoresearch.calibrate import transform


LOCAL = OUTPUT / "projections"
PUBLIC = PUBLISHED / "projections"
COLORS = {"left": (65, 95, 255), "right": (80, 235, 80)}
OBSERVED = (60, 220, 60)
PREDICTED = (235, 80, 210)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(value)
    os.replace(tmp, path)


def load_transform(value: dict) -> np.ndarray:
    return transform(
        Rotation.from_quat(value["quaternion_xyzw"]).as_matrix(),
        np.asarray(value["translation_m"], dtype=float),
    )


def inside(image: np.ndarray, uv: np.ndarray, margin: int = 4) -> bool:
    x, y = np.asarray(uv).reshape(2)
    return margin <= x < image.shape[1] - margin and margin <= y < image.shape[0] - margin


def cross_marker(image: np.ndarray, uv: np.ndarray, color: tuple[int, int, int]) -> None:
    x, y = np.round(uv).astype(int)
    cv2.line(image, (x - 6, y), (x + 6, y), color, 2, cv2.LINE_AA)
    cv2.line(image, (x, y - 6), (x, y + 6), color, 2, cv2.LINE_AA)


def header(image: np.ndarray, text: str) -> None:
    cv2.rectangle(image, (0, 0), (image.shape[1], 34), (14, 18, 25), -1)
    cv2.putText(image, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (245, 245, 245), 2, cv2.LINE_AA)


def decode(index: int, camera: str, frames: set[int], *, depth: bool = False) -> dict[int, np.ndarray]:
    if depth:
        path = (
            DATASET / "live_visualization" / f"episode-{index:06d}"
            / f"cam_{camera}_depth.uint16_mm.ffv1.mkv"
        )
        return decode_selected(path, frames, "gray16le")
    feature = CAMERAS[camera].feature
    path = (
        DATASET / "videos" / f"observation.images.{feature}"
        / "chunk-000" / f"file-{index:03d}.mp4"
    )
    return decode_selected(path, frames, "bgr24")


def montage(images: list[np.ndarray], columns: int, tile_width: int) -> np.ndarray:
    tiles = []
    for image in images:
        scale = tile_width / image.shape[1]
        tiles.append(cv2.resize(image, (tile_width, int(round(image.shape[0] * scale))),
                                interpolation=cv2.INTER_AREA))
    height = max(tile.shape[0] for tile in tiles)
    blank = np.full((height, tile_width, 3), (243, 241, 235), dtype=np.uint8)
    while len(tiles) % columns:
        tiles.append(blank.copy())
    rows = []
    for offset in range(0, len(tiles), columns):
        row = []
        for tile in tiles[offset:offset + columns]:
            if tile.shape[0] < height:
                tile = cv2.copyMakeBorder(
                    tile, 0, height - tile.shape[0], 0, 0,
                    cv2.BORDER_CONSTANT, value=(243, 241, 235),
                )
            row.append(tile)
        rows.append(np.hstack(row))
    return np.vstack(rows)


def tcp_projection(
    image: np.ndarray, poses: dict[str, np.ndarray], frame: int, static: np.ndarray,
) -> list[str]:
    notes = []
    camera_points = []
    labels = []
    for side in ("left", "right"):
        world = pose_world_eef(side, poses[side][frame])[:3, 3]
        point = apply(inverse(static), world.reshape(1, 3))[0]
        camera_points.append(point); labels.append(side)
    uv = project(CAMERAS["static"], np.asarray(camera_points), False)
    for side, pixel, point in zip(labels, uv, camera_points):
        if point[2] > 0.05 and inside(image, pixel, 18):
            p = tuple(np.round(pixel).astype(int))
            cv2.circle(image, p, 13, COLORS[side], 3, cv2.LINE_AA)
            cv2.putText(image, f"{side} TCP", (p[0] + 16, p[1] + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[side], 2, cv2.LINE_AA)
        else:
            notes.append(f"{side} out ({pixel[0]:.0f},{pixel[1]:.0f})")
    return notes


def wrist_temporal_projection(
    episode: int, side: str, first: int, second: int,
    poses: np.ndarray, X: np.ndarray, cfg,
) -> tuple[np.ndarray, dict]:
    name = f"wrist_{side}"
    rgb = decode(episode, name, {first, second})
    depth = decode(episode, name, {first, second}, depth=True)
    target = rgb[second].copy()
    uv1, uv2, _ = feature_matches(
        rgb[first], rgb[second], cfg, cross_camera=False,
        first_mask_bottom=cfg.wrist_mask_bottom_fraction,
        second_mask_bottom=cfg.wrist_mask_bottom_fraction,
    )
    d1 = np.asarray([depth_at(depth[first], p) for p in uv1])
    d2 = np.asarray([depth_at(depth[second], p) for p in uv2])
    valid = np.isfinite(d1) & np.isfinite(d2)
    uv1, uv2, d1, d2 = uv1[valid], uv2[valid], d1[valid], d2[valid]
    p1 = deproject(CAMERAS[name], uv1, d1, False)
    p2 = deproject(CAMERAS[name], uv2, d2, False)
    if len(p1) >= 6:
        keep = rigid_ransac_mask(
            p1, p2, cfg.temporal_3d_ransac_m,
            seed=episode * 10007 + first * 101 + (0 if side == "left" else 1),
        )
        uv2, p1 = uv2[keep], p1[keep]
    E1, E2 = pose_world_eef(side, poses[first]), pose_world_eef(side, poses[second])
    predicted_points = apply(inverse(E2 @ X), apply(E1 @ X, p1)) if len(p1) else np.empty((0, 3))
    forward = predicted_points[:, 2] > 0.05 if len(predicted_points) else np.zeros(0, bool)
    predicted = project(CAMERAS[name], predicted_points[forward], False) if forward.any() else np.empty((0, 2))
    observed = uv2[forward]
    error = np.linalg.norm(predicted - observed, axis=1) if len(predicted) else np.empty(0)
    usable = np.flatnonzero(
        np.isfinite(error) & (error <= 35)
        & np.array([inside(target, p, 8) for p in predicted])
        & np.array([inside(target, p, 8) for p in observed])
    )
    if len(usable) > 32:
        usable = usable[np.linspace(0, len(usable) - 1, 32).astype(int)]
    for idx in usable:
        a, b = observed[idx], predicted[idx]
        cv2.line(target, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)),
                 (90, 150, 230), 1, cv2.LINE_AA)
        cv2.circle(target, tuple(np.round(a).astype(int)), 4, OBSERVED, 2, cv2.LINE_AA)
        cross_marker(target, b, PREDICTED)
    rmse = float(np.sqrt(np.mean(error ** 2))) if len(error) else None
    header(target, f"ep {episode:02d}  frame {first}->{second}  RMSE {rmse:.1f}px" if rmse is not None else f"ep {episode:02d}  no matches")
    return target, {"episode": episode, "matches": int(len(error)), "shown": int(len(usable)), "rmse_px": rmse}


def cross_projection(
    episode: int, frame: int, poses: dict[str, np.ndarray],
    wrist: dict[str, np.ndarray], static: np.ndarray, cfg,
) -> tuple[np.ndarray, dict]:
    srgb = decode(episode, "static", {frame})[frame]
    sdepth = decode(episode, "static", {frame}, depth=True)[frame]
    target = srgb.copy()
    all_errors = []
    counts = {}
    for side in ("left", "right"):
        name = f"wrist_{side}"
        wrgb = decode(episode, name, {frame})[frame]
        wdepth = decode(episode, name, {frame}, depth=True)[frame]
        suv, wuv, _ = feature_matches(
            srgb, wrgb, cfg, cross_camera=True,
            second_mask_bottom=cfg.wrist_mask_bottom_fraction,
        )
        sd = np.asarray([depth_at(sdepth, p) for p in suv])
        wd = np.asarray([depth_at(wdepth, p) for p in wuv])
        valid = np.isfinite(sd) & np.isfinite(wd)
        suv, wuv, sd, wd = suv[valid], wuv[valid], sd[valid], wd[valid]
        sp = deproject(CAMERAS["static"], suv, sd, False)
        wp = deproject(CAMERAS[name], wuv, wd, False)
        E = pose_world_eef(side, poses[side][frame])
        sworld, wworld = apply(static, sp), apply(E @ wrist[side], wp)
        metric = np.linalg.norm(sworld - wworld, axis=1)
        predicted_points = apply(inverse(static), wworld)
        projected = project(CAMERAS["static"], predicted_points, False)
        errors = np.linalg.norm(projected - suv, axis=1)
        keep = (
            (metric < cfg.ransac_3d_m) & (predicted_points[:, 2] > 0.05)
            & np.array([inside(target, p, 8) for p in projected])
            & np.array([inside(target, p, 8) for p in suv])
        )
        chosen = np.flatnonzero(keep)
        if len(chosen) > 20:
            chosen = chosen[np.linspace(0, len(chosen) - 1, 20).astype(int)]
        for idx in chosen:
            observed, predicted = suv[idx], projected[idx]
            cv2.line(target, tuple(np.round(observed).astype(int)),
                     tuple(np.round(predicted).astype(int)), COLORS[side], 1, cv2.LINE_AA)
            cv2.circle(target, tuple(np.round(observed).astype(int)), 4, OBSERVED, 2, cv2.LINE_AA)
            cross_marker(target, predicted, PREDICTED)
        all_errors.extend(errors[keep].tolist())
        counts[side] = int(keep.sum())
    notes = tcp_projection(target, poses, frame, static)
    rmse = float(np.sqrt(np.mean(np.asarray(all_errors) ** 2))) if all_errors else None
    suffix = f"cross RMSE {rmse:.1f}px" if rmse is not None else "no tight cross matches"
    if notes:
        suffix += "  ·  " + ", ".join(notes)
    header(target, f"ep {episode:02d}  frame {frame}  {suffix}")
    return target, {"episode": episode, "matches": counts, "rmse_px": rmse, "tcp_notes": notes}


def save_image(name: str, image: np.ndarray) -> None:
    LOCAL.mkdir(parents=True, exist_ok=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(LOCAL / name), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(PUBLIC / name), image, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main() -> int:
    selected = json.loads((OUTPUT / "best_calibration.json").read_text())
    transforms = selected["transforms"]
    static = load_transform(transforms["T_world_static"])
    wrist = {
        "left": load_transform(transforms["T_eef_left_camera"]),
        "right": load_transform(transforms["T_eef_right_camera"]),
    }
    cfg = CONFIGS["static_pnp"]
    episodes = episode_inventory()
    static_tiles, left_tiles, right_tiles = [], [], []
    summary = {"source_run": selected["source_run"], "episodes": {}, "legend": {
        "green_circle": "observed matched pixel",
        "magenta_cross": "predicted reprojection",
        "colored_line": "pixel residual",
        "red_or_green_large_circle": "projected measured TCP",
    }}
    for ordinal, episode in enumerate(episodes, 1):
        table = pq.read_table(
            DATASET / "data/chunk-000" / f"file-{episode:03d}.parquet",
            columns=["viz.left.eef", "viz.right.eef"],
        )
        length = table.num_rows
        poses = {
            side: np.asarray(table[f"viz.{side}.eef"].to_pylist(), dtype=float)
            for side in ("left", "right")
        }
        first = max(1, int(round(length * 0.36)))
        second = min(length - 1, first + max(3, int(round(length * cfg.temporal_gap_fraction))))
        middle = min(length - 1, int(round(length * 0.52)))
        print(f"[{ordinal}/{len(episodes)}] rendering episode {episode:03d}", flush=True)
        cross, cross_stats = cross_projection(episode, middle, poses, wrist, static, cfg)
        left, left_stats = wrist_temporal_projection(
            episode, "left", first, second, poses["left"], wrist["left"], cfg,
        )
        right, right_stats = wrist_temporal_projection(
            episode, "right", first, second, poses["right"], wrist["right"], cfg,
        )
        static_tiles.append(cross); left_tiles.append(left); right_tiles.append(right)
        summary["episodes"][str(episode)] = {
            "cross_static": cross_stats, "wrist_left": left_stats, "wrist_right": right_stats,
        }
    save_image("static_cross_and_tcp.jpg", montage(static_tiles, 4, 360))
    save_image("wrist_left_temporal.jpg", montage(left_tiles, 4, 320))
    save_image("wrist_right_temporal.jpg", montage(right_tiles, 4, 320))
    payload = json.dumps(summary, indent=2) + "\n"
    atomic_text(LOCAL / "summary.json", payload)
    atomic_text(PUBLIC / "summary.json", payload)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DFC calibration projections</title><style>
body{{margin:0;background:#f3f0e8;color:#17202a;font:16px/1.5 system-ui,sans-serif}}main{{max-width:1500px;margin:auto;padding:36px 24px 70px}}h1{{font:700 clamp(32px,5vw,58px)/1.05 Georgia,serif;margin:.2em 0}}h2{{margin-top:42px;font:700 27px Georgia,serif}}p{{max-width:900px;color:#5f6876}}img{{display:block;width:100%;height:auto;background:white;border:1px solid #d7d0c2}}.legend{{display:flex;gap:20px;flex-wrap:wrap;padding:14px 0;font-size:14px}}a{{color:#08706b}}.pcd{{display:inline-block;background:#08706b;color:white;padding:10px 14px;text-decoration:none;border-radius:3px;font-weight:700}}</style></head><body><main>
<a href="../">← Calibration report</a><h1>Observed vs predicted projections</h1>
<p>Selected calibration run #{selected['source_run']}, rendered once for every post-cutoff episode. Green circles are observed matches, magenta crosses are predictions, and connecting lines are residuals. Large red/green rings are measured left/right TCP projections in the static view.</p>
<p><a class="pcd" href="pcd/">Open full point-cloud overlays →</a></p>
<div class="legend"><span>● observed</span><span>✕ predicted</span><span>○ projected TCP</span></div>
<h2>Static camera · cross-camera landmarks + TCPs</h2><img src="static_cross_and_tcp.jpg" alt="Static camera projection montage">
<h2>Left wrist · temporal reprojection</h2><img src="wrist_left_temporal.jpg" alt="Left wrist reprojection montage">
<h2>Right wrist · temporal reprojection</h2><img src="wrist_right_temporal.jpg" alt="Right wrist reprojection montage">
<p><a href="summary.json">Per-episode projection summary JSON</a></p>
</main></body></html>"""
    atomic_text(LOCAL / "index.html", page)
    atomic_text(PUBLIC / "index.html", page)
    print(json.dumps({
        "episodes": len(episodes),
        "public_url": "http://curacao:8766/camera-calibration/projections/",
        "output": str(LOCAL),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
