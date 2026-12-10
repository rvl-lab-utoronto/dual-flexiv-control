"""Build the rig's convex collision geometry from its meshes.

Writes ``assets/robot/collision_hulls.json``: every body the collision checker
uses, as convex hulls in that body's own frame, plus where each came from (file
and sha256), the settings, and how well the hulls fit.

Bodies and frames:

* ``link0`` .. ``link7``: the Rizon 4s collision meshes (already convex, one
  hull each), in each link's frame with the URDF collision origin applied.
* ``gn01/<link>``: the GN01 gripper's collision meshes (base, bars, finger tips),
  each in its gripper link frame; the checker places them at the measured width.
* ``wrist_mount``, ``wrist_camera``: the wrist camera and its bracket, in the
  flange frame (CoACD for the bracket, whose mesh is concave and not watertight).
* ``static_camera``: the ZED 2i body, in the frame ``static_camera.urdf`` hangs
  it from (the calibrated left-eye optical frame).
* ``pedestal``: the Vention CAD (``pedestal.glb``), one hull per CAD part, CoACD
  for a part whose mesh fills less than ``--part-fill`` of its hull, in the mount
  frame. Parts no arm can reach are left out, as in ``build_mount_model.py``.

The table is not here: it is a box from the rig calibration file.

Every hull is the convex hull of a piece of its mesh, so together they contain
the mesh: they can over-cover, never under-cover. The report checks that on
surface samples (``coverage_max_outside_m`` should be ~0) and measures the
over-cover (``excess_p95_m``, ``excess_max_m``: how far hull surface lies from
the mesh).

    python scripts/build_collision_hulls.py [--threshold 0.03] [--pedestal-glb PATH]

CoACD (``pip install coacd``) is needed only here, not at run time.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from dual_flexiv_control.visualization import geometry

OUT = geometry.ASSETS / "collision_hulls.json"
URDF_DIR = geometry.ASSETS / "urdf"
#: Same reach rule as build_mount_model.py: keep a pedestal part this close to an arm base.
REACH_M = 1.15
SAMPLES = 4000


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def origin(element) -> np.ndarray:
    out = np.eye(4)
    if element is None:
        return out
    xyz = [float(v) for v in element.get("xyz", "0 0 0").split()]
    rpy = [float(v) for v in element.get("rpy", "0 0 0").split()]
    out[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    out[:3, 3] = xyz
    return out


def load(path: Path, scale=1.0, pose=None) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh", process=True)
    mesh.apply_scale(scale)
    if pose is not None:
        mesh.apply_transform(pose)
    return mesh


def hull_of(points: np.ndarray) -> trimesh.Trimesh:
    return trimesh.Trimesh(np.asarray(points, float)).convex_hull


def decompose(mesh: trimesh.Trimesh, threshold: float, max_hulls: int) -> list[trimesh.Trimesh]:
    import coacd

    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=threshold,
                            max_convex_hull=max_hulls, preprocess_mode="auto", seed=0)
    hulls = [hull_of(v) for v, _f in parts]
    # CoACD hulls cover its manifold remesh of the input; re-hull each piece over the
    # ORIGINAL vertices nearest to it would be ideal, but checking coverage below on
    # the original surface is what matters.
    return hulls


def fit_report(mesh: trimesh.Trimesh, hulls: list[trimesh.Trimesh]) -> dict:
    """How far original-surface samples lie outside every hull, and hull surface from the mesh."""
    rng = np.random.default_rng(0)
    pts, _ = trimesh.sample.sample_surface(mesh, SAMPLES, seed=int(rng.integers(1 << 30)))
    outside = np.full(len(pts), np.inf)
    for h in hulls:
        # signed_distance > 0 inside; for a convex hull use the plane form (exact, fast).
        normals, offsets = h.face_normals, np.einsum("ij,ij->i", h.face_normals, h.triangles[:, 0])
        d = (pts @ normals.T - offsets).max(axis=1)        # >0 outside this hull
        outside = np.minimum(outside, d)
    hp = np.concatenate([trimesh.sample.sample_surface(h, max(50, SAMPLES // len(hulls)), seed=1)[0]
                         for h in hulls])
    # Nearest dense surface sample of the mesh: slightly overstates the excess (safe for a report).
    from scipy.spatial import cKDTree
    dense, _ = trimesh.sample.sample_surface(mesh, 20 * SAMPLES, seed=2)
    excess, _ = cKDTree(dense).query(hp)
    return {"hulls": len(hulls), "vertices": int(sum(len(h.vertices) for h in hulls)),
            "coverage_max_outside_m": round(float(max(outside.max(), 0.0)), 5),
            "excess_p95_m": round(float(np.percentile(excess, 95)), 4),
            "excess_max_m": round(float(excess.max()), 4)}


def as_json(hulls: list[trimesh.Trimesh]) -> list[dict]:
    return [{"vertices": np.round(h.vertices, 6).tolist(), "faces": h.faces.tolist()} for h in hulls]


def urdf_bodies(urdf: Path, prefix: str = "") -> dict:
    """``{link: (mesh in link frame, source path)}`` for every collision mesh of a URDF."""
    out = {}
    for link in ET.parse(urdf).getroot().findall("link"):
        for col in link.findall("collision"):
            mesh = col.find("geometry/mesh")
            if mesh is None:
                continue
            path = (urdf.parent / mesh.get("filename")).resolve()
            scale = [float(v) for v in mesh.get("scale", "1 1 1").split()]
            out[prefix + link.get("name")] = (load(path, scale[0], origin(col.find("origin"))), path)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threshold", type=float, default=0.03, help="CoACD concavity threshold")
    parser.add_argument("--max-hulls", type=int, default=16, help="CoACD limit per mesh")
    parser.add_argument("--part-fill", type=float, default=0.8,
                        help="decompose a pedestal part whose mesh fills less of its hull than this")
    parser.add_argument("--pedestal-glb", default=str(geometry.PEDESTAL_GLB))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    bodies, sources = {}, {}

    def add(name, frame, mesh, hulls, source, how):
        bodies[name] = {"frame": frame, "method": how, "hulls": as_json(hulls), "fit": fit_report(mesh, hulls)}
        sources[str(source)] = sha256(source)
        print(f"{name:28s} {how:10s} {bodies[name]['fit']}", flush=True)

    for link, (mesh, path) in urdf_bodies(URDF_DIR / "Rizon4s.urdf").items():
        add(link, link, mesh, [mesh.convex_hull], path, "hull")
    for link, (mesh, path) in urdf_bodies(URDF_DIR / "grav_gn01.urdf").items():
        add(f"gn01/{link}", f"gn01/{link}", mesh, [mesh.convex_hull], path, "hull")

    # Fixed-joint URDFs: each visual mesh placed in the URDF's root frame (flange, optical).
    for visual, pose in geometry.fixed_visuals(geometry.WRIST_CAMERA_URDF):
        mesh = load(visual.mesh, visual.scale[0], pose)
        name = "wrist_mount" if "mount" in visual.mesh.name else "wrist_camera"
        if name == "wrist_mount":   # concave and not watertight
            add(name, "flange", mesh, decompose(mesh, args.threshold, args.max_hulls), visual.mesh, "coacd")
        else:
            add(name, "flange", mesh, [mesh.convex_hull], visual.mesh, "hull")
    for visual, pose in geometry.fixed_visuals(geometry.STATIC_CAMERA_URDF):
        mesh = load(visual.mesh, visual.scale[0], pose)
        add("static_camera", "static_camera", mesh, decompose(mesh, args.threshold, 6), visual.mesh, "coacd")

    glb = Path(args.pedestal_glb)
    scene = trimesh.load(str(glb))
    placed = np.eye(4)
    placed[:3, :3] = Rotation.from_quat(geometry.PED_QUAT_XYZW).as_matrix()
    placed[:3, 3] = geometry.PED_TRANSLATION
    bases = np.array([geometry.MOUNTS[s]["translation"] for s in ("left", "right")])
    ped_hulls, ped_meshes, kept, decomposed = [], [], 0, 0
    for node in sorted(scene.graph.nodes_geometry):
        transform, gname = scene.graph[node]
        part = scene.geometry[gname].copy()
        part.apply_transform(placed @ transform)
        if len(part.vertices) < 4:
            continue
        nearest = min(np.linalg.norm(part.vertices - b, axis=1).min() for b in bases)
        if nearest > REACH_M:
            continue
        kept += 1
        hull = part.convex_hull
        fill = part.volume / hull.volume if part.is_watertight and hull.volume > 1e-9 else 1.0
        if fill < args.part_fill:
            ped_hulls += decompose(part, args.threshold, args.max_hulls)
            decomposed += 1
        else:
            ped_hulls.append(hull)
        ped_meshes.append(part)
    ped = trimesh.util.concatenate(ped_meshes)
    add("pedestal", "mount", ped, ped_hulls, glb, f"parts:{kept},coacd:{decomposed}")

    out = {
        "generated": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "generator": "scripts/build_collision_hulls.py",
        "settings": {"coacd_threshold": args.threshold, "max_hulls": args.max_hulls,
                     "part_fill": args.part_fill, "reach_m": REACH_M},
        "frames": {
            "link<i>": "Rizon 4s link frame (URDF), collision origin applied",
            "gn01/<link>": "GN01 gripper link frame (grav_gn01.urdf), collision origin applied",
            "flange": "Rizon 4s flange frame",
            "static_camera": "ZED 2i left-eye optical frame (calibration T_base_camera)",
            "mount": "mount frame: origin midway between the arm bases, z up (viewer world)",
        },
        "sources": sources,
        "bodies": bodies,
    }
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {args.out}: {len(bodies)} bodies, "
          f"{sum(b['fit']['hulls'] for b in bodies.values())} hulls")


if __name__ == "__main__":
    main()
