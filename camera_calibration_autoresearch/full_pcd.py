#!/usr/bin/env python3
"""Publish dense, common-frame RGB-D point-cloud calibration overlays."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from plotly.offline import get_plotlyjs

from camera_calibration_autoresearch.calibrate import CAMERAS
from camera_calibration_autoresearch.calibrate import DATASET
from camera_calibration_autoresearch.calibrate import OUTPUT
from camera_calibration_autoresearch.calibrate import PUBLISHED
from camera_calibration_autoresearch.calibrate import apply
from camera_calibration_autoresearch.calibrate import deproject
from camera_calibration_autoresearch.calibrate import episode_inventory
from camera_calibration_autoresearch.calibrate import inverse
from camera_calibration_autoresearch.calibrate import pose_world_eef
from camera_calibration_autoresearch.calibrate import project
from camera_calibration_autoresearch.visualize import atomic_text
from camera_calibration_autoresearch.visualize import decode
from camera_calibration_autoresearch.visualize import header
from camera_calibration_autoresearch.visualize import load_transform
from camera_calibration_autoresearch.visualize import montage


LOCAL = OUTPUT / "projections" / "pcd"
PUBLIC = PUBLISHED / "projections" / "pcd"
NAMES = ("static", "wrist_left", "wrist_right")
LABELS = {"static": "Static", "wrist_left": "Left wrist", "wrist_right": "Right wrist"}
HEX = {"static": "#54c8e8", "wrist_left": "#ff7956", "wrist_right": "#9bd968"}
BGR = {"static": (232, 200, 84), "wrist_left": (86, 121, 255), "wrist_right": (104, 217, 155)}
CAMERA_ID = {name: index for index, name in enumerate(NAMES)}
VOXEL_M = 0.005
WEB_POINTS_PER_CAMERA = 35_000


def camera_cloud(name: str, rgb: np.ndarray, depth_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deproject every valid depth pixel; return optical points and RGB colors."""
    if rgb.shape[:2] != depth_mm.shape[:2]:
        raise ValueError(f"{name}: RGB {rgb.shape[:2]} != depth {depth_mm.shape[:2]}")
    yy, xx = np.indices(depth_mm.shape, dtype=np.int32)
    depth_m = depth_mm.astype(np.float32) / 1000.0
    valid = np.isfinite(depth_m) & (depth_m >= 0.10) & (depth_m <= 5.0)
    uv = np.c_[xx[valid], yy[valid]].astype(np.float64)
    points = deproject(CAMERAS[name], uv, depth_m[valid], False).astype(np.float32)
    colors = rgb[valid, ::-1].copy()  # BGR -> RGB
    return points, colors


def voxelize(points: np.ndarray, colors: np.ndarray, size: float = VOXEL_M) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic first-return voxel reduction after using all valid pixels."""
    if not len(points):
        return points, colors
    keys = np.floor(points / size).astype(np.int32)
    _, first = np.unique(keys, axis=0, return_index=True)
    first.sort()
    return points[first], colors[first]


def web_indices(length: int) -> np.ndarray:
    if length <= WEB_POINTS_PER_CAMERA:
        return np.arange(length, dtype=np.int64)
    return np.linspace(0, length - 1, WEB_POINTS_PER_CAMERA).astype(np.int64)


def write_ply(path: Path, clouds: dict[str, tuple[np.ndarray, np.ndarray]]) -> int:
    """Write one binary world-frame PLY with source-camera id and RGB."""
    count = sum(len(value[0]) for value in clouds.values())
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("camera_id", "u1"),
    ])
    rows = np.empty(count, dtype=dtype)
    cursor = 0
    for name in NAMES:
        points, colors = clouds[name]
        end = cursor + len(points)
        rows["x"][cursor:end], rows["y"][cursor:end], rows["z"][cursor:end] = points.T
        rows["red"][cursor:end], rows["green"][cursor:end], rows["blue"][cursor:end] = colors.T
        rows["camera_id"][cursor:end] = CAMERA_ID[name]
        cursor = end
    header_text = "\n".join([
        "ply", "format binary_little_endian 1.0",
        "comment calibrated world frame; camera_id 0=static 1=left_wrist 2=right_wrist",
        f"element vertex {count}",
        "property float x", "property float y", "property float z",
        "property uchar red", "property uchar green", "property uchar blue",
        "property uchar camera_id", "end_header", "",
    ]).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        stream.write(header_text)
        rows.tofile(stream)
    os.replace(tmp, path)
    return count


def write_web_json(path: Path, episode: int, frame: int, clouds: dict[str, tuple[np.ndarray, np.ndarray]]) -> int:
    traces = {}
    total = 0
    for name in NAMES:
        source_points, source_colors = clouds[name]
        chosen = web_indices(len(source_points))
        points, colors = source_points[chosen], source_colors[chosen].astype(np.uint32)
        points = np.round(points.astype(np.float64), 4)
        packed_rgb = (colors[:, 0] << 16) | (colors[:, 1] << 8) | colors[:, 2]
        traces[name] = {
            "x": points[:, 0].tolist(), "y": points[:, 1].tolist(), "z": points[:, 2].tolist(),
            "rgb": packed_rgb.tolist(),
        }
        total += len(points)
    atomic_text(path, json.dumps({
        "episode": episode, "frame": frame, "voxel_m": VOXEL_M,
        "display_points": total, "traces": traces,
    }, separators=(",", ":")))
    return total


def balanced_bounds(clouds: dict[str, tuple[np.ndarray, np.ndarray]], axes: tuple[int, int]) -> tuple[float, float, float, float]:
    lows, highs = [], []
    for name in NAMES:
        points = clouds[name][0]
        if len(points):
            values = points[:, axes]
            lows.append(np.quantile(values, 0.01, axis=0))
            highs.append(np.quantile(values, 0.99, axis=0))
    lo, hi = np.min(lows, axis=0), np.max(highs, axis=0)
    extent = np.maximum(hi - lo, 0.25)
    lo, hi = lo - extent * 0.05, hi + extent * 0.05
    return float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])


def plane_panel(
    clouds: dict[str, tuple[np.ndarray, np.ndarray]], axes: tuple[int, int], title: str,
    x_label: str, y_label: str, width: int = 510, height: int = 330,
) -> np.ndarray:
    image = np.full((height, width, 3), (19, 24, 31), dtype=np.uint8)
    left, right, top, bottom = 48, 14, 42, 34
    x0, x1, y0, y1 = balanced_bounds(clouds, axes)
    cv2.rectangle(image, (left, top), (width - right, height - bottom), (38, 45, 56), 1)
    for name in NAMES:
        source_points, source_colors = clouds[name]
        chosen = web_indices(len(source_points))
        points, colors = source_points[chosen], source_colors[chosen]
        x, y = points[:, axes[0]], points[:, axes[1]]
        u = np.round(left + (x - x0) / (x1 - x0) * (width - left - right)).astype(int)
        v = np.round(height - bottom - (y - y0) / (y1 - y0) * (height - top - bottom)).astype(int)
        good = (u >= left) & (u < width - right) & (v >= top) & (v < height - bottom)
        indexes = np.flatnonzero(good)
        # Orthographic z-buffer: retain the return nearest a viewer looking down
        # the omitted positive world axis, while keeping each point's camera RGB.
        omitted = next(axis for axis in (0, 1, 2) if axis not in axes)
        flat = v[indexes] * width + u[indexes]
        order = np.lexsort((-points[indexes, omitted], flat))
        sorted_flat = flat[order]
        visible = indexes[order[np.r_[True, sorted_flat[1:] != sorted_flat[:-1]]]]
        bgr = colors[visible, ::-1]
        for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
            uu, vv = u[visible] + du, v[visible] + dv
            inside = (uu < width - right) & (vv < height - bottom)
            image[vv[inside], uu[inside]] = bgr[inside]
    cv2.putText(image, title, (left, 26), cv2.FONT_HERSHEY_SIMPLEX, .62, (244, 246, 249), 2, cv2.LINE_AA)
    cv2.putText(image, f"{x0:+.2f}", (left, height - 9), cv2.FONT_HERSHEY_SIMPLEX, .38, (166, 176, 190), 1, cv2.LINE_AA)
    cv2.putText(image, f"{x1:+.2f} m  {x_label}", (width - 132, height - 9), cv2.FONT_HERSHEY_SIMPLEX, .38, (166, 176, 190), 1, cv2.LINE_AA)
    cv2.putText(image, f"{y_label} {y1:+.2f}", (4, top + 4), cv2.FONT_HERSHEY_SIMPLEX, .35, (166, 176, 190), 1, cv2.LINE_AA)
    cv2.putText(image, f"{y0:+.2f}", (4, height - bottom), cv2.FONT_HERSHEY_SIMPLEX, .35, (166, 176, 190), 1, cv2.LINE_AA)
    return image


def overview_tile(episode: int, frame: int, clouds: dict[str, tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    top = plane_panel(clouds, (0, 1), "TOP", "world X", "Y")
    side = plane_panel(clouds, (0, 2), "SIDE", "world X", "Z")
    image = np.hstack([top, side])
    header(image, f"episode {episode:02d}  frame {frame}  dense 5 mm voxel PCD")
    return image


def project_cloud_to_image(
    image: np.ndarray, depth_mm: np.ndarray, target_name: str, target_T: np.ndarray,
    sources: tuple[str, ...], clouds: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, dict[str, dict[str, float | int | None]]]:
    """False-color full source clouds over a desaturated target-camera image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    result = cv2.addWeighted(result, 0.64, image, 0.36, 0)
    stats = {}
    target_depth = depth_mm.astype(np.float32) / 1000.0
    for source in sources:
        camera_points = apply(inverse(target_T), clouds[source][0])
        forward = camera_points[:, 2] > 0.08
        camera_points = camera_points[forward]
        if not len(camera_points):
            stats[source] = {"projected_pixels": 0, "depth_comparable": 0, "within_5cm_fraction": None}
            continue
        uv = project(CAMERAS[target_name], camera_points, False)
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        inside = (u >= 0) & (u < image.shape[1]) & (v >= 0) & (v < image.shape[0])
        u, v, z = u[inside], v[inside], camera_points[inside, 2]
        if not len(z):
            stats[source] = {"projected_pixels": 0, "depth_comparable": 0, "within_5cm_fraction": None}
            continue
        # Nearest source return per target pixel provides a conventional z-buffered overlay.
        flat = v * image.shape[1] + u
        order = np.lexsort((z, flat))
        flat_sorted = flat[order]
        chosen = order[np.r_[True, flat_sorted[1:] != flat_sorted[:-1]]]
        u, v, z = u[chosen], v[chosen], z[chosen]
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[v, u] = 255
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        layer = np.empty_like(result); layer[:] = BGR[source]
        alpha = (mask.astype(np.float32) / 255.0 * 0.72)[..., None]
        result = np.round(result * (1.0 - alpha) + layer * alpha).astype(np.uint8)
        observed = target_depth[v, u]
        comparable = (observed >= 0.10) & (observed <= 5.0) & (np.abs(z - observed) <= 0.25)
        fraction = float(np.mean(np.abs(z[comparable] - observed[comparable]) <= 0.05)) if comparable.any() else None
        stats[source] = {
            "projected_pixels": int(len(z)), "depth_comparable": int(comparable.sum()),
            "within_5cm_fraction": fraction,
        }
    return result, stats


def save_image(name: str, image: np.ndarray) -> None:
    for root in (LOCAL, PUBLIC):
        root.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / name), image, [cv2.IMWRITE_JPEG_QUALITY, 91])


def viewer_html(episodes: list[int], source_run: int) -> str:
    options = "".join(f"<option value='{ep}'>Episode {ep:02d}</option>" for ep in episodes)
    colors = json.dumps(HEX)
    labels = json.dumps(LABELS)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dense calibrated PCD overlays</title><script src="plotly.min.js"></script><style>
:root{{--ink:#17202a;--muted:#637083;--paper:#f3f0e8;--card:#fffdf8;--line:#d6d0c4;--accent:#0b6e69}}*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 system-ui,sans-serif}}main{{max-width:1500px;margin:auto;padding:34px 24px 70px}}h1{{font:700 clamp(32px,5vw,58px)/1.05 Georgia,serif;margin:.2em 0}}h2{{font:700 27px Georgia,serif;margin:42px 0 12px}}p{{max-width:950px;color:var(--muted)}}a{{color:var(--accent)}}.toolbar{{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:22px 0}}select,.button{{font:inherit;padding:9px 12px;border:1px solid var(--line);background:white;border-radius:3px}}.button{{text-decoration:none;color:var(--accent);font-weight:700}}#plot{{height:min(78vh,850px);min-height:580px;background:#111820;border:1px solid var(--line)}}.legend{{display:flex;gap:22px;flex-wrap:wrap}}.dot{{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:6px}}img{{width:100%;display:block;border:1px solid var(--line);background:white}}small{{color:var(--muted)}}
</style></head><body><main><a href="../">← Sparse reprojections</a> · <a href="../../">Calibration report</a><h1>Full point-cloud overlays</h1>
<p>Calibration run #{source_run}. Every valid RGB-D pixel is deprojected with its recorded RGB color, transformed through the fitted static pose or rigid EEF offset into one shared 3D space, then reduced only by a 5 mm display voxel. Select an episode to inspect the registered clouds in the viewer's angled world frame.</p>
<div class="legend"><span><i class="dot" style="background:{HEX['static']}"></i>Static</span><span><i class="dot" style="background:{HEX['wrist_left']}"></i>Left wrist</span><span><i class="dot" style="background:{HEX['wrist_right']}"></i>Right wrist</span></div>
<div class="toolbar"><label>Episode <select id="episode">{options}</select></label><label>Point color <select id="color-mode"><option value="rgb">Recorded RGB</option><option value="camera">Source camera</option></select></label><a class="button" id="ply" href="#">Download world-frame RGB PLY</a><small id="status">Loading…</small></div><div id="plot"></div>
<h2>Shared-space RGB orthographic overview · all episodes</h2><img src="world_overview.jpg" alt="RGB point clouds registered in one space, shown in top and side projection">
<h2>Dense clouds projected onto static camera</h2><img src="onto_static.jpg" alt="Wrist point clouds projected onto static camera">
<h2>Dense clouds projected onto left wrist camera</h2><img src="onto_wrist_left.jpg" alt="Static and right point clouds projected onto left wrist camera">
<h2>Dense clouds projected onto right wrist camera</h2><img src="onto_wrist_right.jpg" alt="Static and left point clouds projected onto right wrist camera">
<p><a href="summary.json">Per-episode dense overlay summary</a></p>
<script>const colors={colors},labels={labels};const select=document.getElementById('episode'),mode=document.getElementById('color-mode'),status=document.getElementById('status'),ply=document.getElementById('ply');let current=null;
function cssRgb(values){{return values.map(value=>'#'+value.toString(16).padStart(6,'0'));}}function render(d){{const rgb=mode.value==='rgb';const traces=Object.entries(d.traces).map(([name,p])=>({{type:'scatter3d',mode:'markers',name:labels[name],x:p.x,y:p.y,z:p.z,marker:{{size:1.4,color:rgb?cssRgb(p.rgb):colors[name],opacity:.78}}}}));const tag=String(d.episode).padStart(3,'0');Plotly.react('plot',traces,{{paper_bgcolor:'#111820',plot_bgcolor:'#111820',font:{{color:'#e9eef3'}},margin:{{l:0,r:0,t:45,b:0}},title:`Episode ${{tag}} · frame ${{d.frame}} · ${{d.display_points.toLocaleString()}} RGB points in shared world`,scene:{{aspectmode:'data',xaxis:{{title:'world X (m)',gridcolor:'#33404d'}},yaxis:{{title:'world Y (m)',gridcolor:'#33404d'}},zaxis:{{title:'world Z (m)',gridcolor:'#33404d'}}}},legend:{{orientation:'h'}}}},{{responsive:true}});}}
async function load(){{const ep=Number(select.value),tag=String(ep).padStart(3,'0');status.textContent='Loading episode '+tag+'…';current=await (await fetch('episodes/episode-'+tag+'.json')).json();render(current);ply.href='episodes/episode-'+tag+'.ply';status.textContent='5 mm RGB PCD · drag to orbit · click legend to hide a camera';}}
select.addEventListener('change',load);mode.addEventListener('change',()=>current&&render(current));load();</script></main></body></html>"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, help="render a specific experiment instead of best_calibration.json")
    parser.add_argument("--slug", help="publication directory below projections (default: pcd or pcd-runNN)")
    args = parser.parse_args()
    global LOCAL, PUBLIC
    if args.run is None:
        selected = json.loads((OUTPUT / "best_calibration.json").read_text())
        slug = args.slug or "pcd"
    else:
        paths = sorted((OUTPUT / "experiments").glob(f"{args.run:02d}-*.json"))
        if not paths:
            raise FileNotFoundError(f"experiment run {args.run} not found")
        run = json.loads(paths[-1].read_text())
        if "transforms" not in run:
            raise RuntimeError(f"experiment run {args.run} has no transforms")
        selected = {"source_run": run["number"], "transforms": run["transforms"]}
        slug = args.slug or f"pcd-run{args.run:02d}"
    LOCAL = OUTPUT / "projections" / slug
    PUBLIC = PUBLISHED / "projections" / slug
    values = selected["transforms"]
    static_T = load_transform(values["T_world_static"])
    wrist_X = {
        "left": load_transform(values["T_eef_left_camera"]),
        "right": load_transform(values["T_eef_right_camera"]),
    }
    episodes = episode_inventory()
    for root in (LOCAL, PUBLIC):
        (root / "episodes").mkdir(parents=True, exist_ok=True)
    overview, target_tiles = [], {name: [] for name in NAMES}
    summary = {"source_run": selected["source_run"], "voxel_m": VOXEL_M, "episodes": {}}
    for ordinal, episode in enumerate(episodes, 1):
        table = pq.read_table(
            DATASET / "data/chunk-000" / f"file-{episode:03d}.parquet",
            columns=["viz.left.eef", "viz.right.eef"],
        )
        frame = min(table.num_rows - 1, int(round(table.num_rows * 0.52)))
        pose_rows = {
            side: np.asarray(table[f"viz.{side}.eef"][frame].as_py(), dtype=float)
            for side in ("left", "right")
        }
        transforms = {
            "static": static_T,
            "wrist_left": pose_world_eef("left", pose_rows["left"]) @ wrist_X["left"],
            "wrist_right": pose_world_eef("right", pose_rows["right"]) @ wrist_X["right"],
        }
        images, depths, clouds = {}, {}, {}
        raw_counts = {}
        print(f"[{ordinal}/{len(episodes)}] dense PCD episode {episode:03d} frame {frame}", flush=True)
        for name in NAMES:
            images[name] = decode(episode, name, {frame})[frame]
            depths[name] = decode(episode, name, {frame}, depth=True)[frame]
            optical, colors = camera_cloud(name, images[name], depths[name])
            raw_counts[name] = int(len(optical))
            world = apply(transforms[name], optical).astype(np.float32)
            clouds[name] = voxelize(world, colors)
        overview.append(overview_tile(episode, frame, clouds))
        overlay_stats = {}
        for target in NAMES:
            sources = tuple(name for name in NAMES if name != target)
            tile, stats = project_cloud_to_image(
                images[target], depths[target], target, transforms[target], sources, clouds,
            )
            values_text = []
            for source, value in stats.items():
                frac = value["within_5cm_fraction"]
                values_text.append(f"{LABELS[source]}→{LABELS[target]} " + (f"{100 * frac:.0f}%≤5cm" if frac is not None else "no depth overlap"))
            header(tile, f"ep {episode:02d} frame {frame}  " + " · ".join(values_text))
            target_tiles[target].append(tile)
            overlay_stats[target] = stats
        ply_name = f"episode-{episode:03d}.ply"
        json_name = f"episode-{episode:03d}.json"
        point_count = write_ply(LOCAL / "episodes" / ply_name, clouds)
        display_count = write_web_json(LOCAL / "episodes" / json_name, episode, frame, clouds)
        for name in (ply_name, json_name):
            source = LOCAL / "episodes" / name
            target = PUBLIC / "episodes" / name
            tmp = target.with_suffix(target.suffix + ".tmp")
            with source.open("rb") as reader, tmp.open("wb") as writer:
                while chunk := reader.read(1024 * 1024):
                    writer.write(chunk)
            os.replace(tmp, target)
        summary["episodes"][str(episode)] = {
            "frame": frame, "raw_valid_depth_pixels": raw_counts,
            "voxel_points": {name: int(len(clouds[name][0])) for name in NAMES},
            "combined_ply_points": point_count, "web_display_points": display_count,
            "dense_projection": overlay_stats,
        }
    save_image("world_overview.jpg", montage(overview, 2, 720))
    save_image("onto_static.jpg", montage(target_tiles["static"], 4, 360))
    save_image("onto_wrist_left.jpg", montage(target_tiles["wrist_left"], 4, 320))
    save_image("onto_wrist_right.jpg", montage(target_tiles["wrist_right"], 4, 320))
    payload = json.dumps(summary, indent=2) + "\n"
    page = viewer_html(episodes, selected["source_run"])
    plotly_js = get_plotlyjs()
    for root in (LOCAL, PUBLIC):
        atomic_text(root / "summary.json", payload)
        atomic_text(root / "index.html", page)
        atomic_text(root / "plotly.min.js", plotly_js)
    print(json.dumps({
        "episodes": len(episodes),
        "public_url": f"http://curacao:8766/camera-calibration/projections/{slug}/",
        "output": str(LOCAL),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
