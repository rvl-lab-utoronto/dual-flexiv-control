"""Bake registered training RGB into Panda vertex colors. Run once, offline."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pusht3d as p

from dual_flexiv_control.real2sim.pusht import geometry, identify

VIEWS = {
    "nominal": "nominal_high_right",
    "easy": "easy_aug_right",
    "medium": "medium_aug_left",
}
PARTS = ["link" + str(i) for i in range(8)] + ["hand"]


def obj(folder, name, atlas):
    """Read PyBullet's triangulated Panda OBJs with their material atlas."""
    sub = "collision" if name in ("link0", "link7") else "visual"
    lines = (folder / sub / (name + ".obj")).read_text().splitlines()

    def read(key, dtype, cols):
        return np.fromstring(
            " ".join(row[len(key) :] for row in lines if row.startswith(key))
            .replace("//", "/1/")
            .replace("/", " "),
            sep=" ",
            dtype=dtype,
        ).reshape(-1, cols)

    xyz = read("v ", float, 3)
    faces = read("f ", np.int32, 3) - 1
    if sub == "visual":
        uv = read("vt ", float, 2)
        u, v = (
            np.rint(uv[faces[:, 1]] * (np.array(atlas.shape[1::-1]) - 1)).astype(int).T
        )
        color = np.zeros_like(xyz)
        np.add.at(color, faces[:, 0], atlas[-1 - v, u])
        color /= np.maximum(1, np.bincount(faces[:, 0], minlength=len(xyz)))[:, None]
    else:
        color = np.full_like(xyz, 200 if name == "link0" else 115)
    return xyz, faces[:, 0].reshape(-1, 3), color


def cylinder(radius, start, end, color):
    n = 32
    z = np.linspace(start, end, 1 + max(2, int((end - start) / 0.01)))
    theta = np.arange(n) * 2 * np.pi / n
    xy = radius * np.stack([np.cos(theta), np.sin(theta)], axis=1)
    xyz = np.column_stack((np.tile(xy, (len(z), 1)), np.repeat(z, n)))
    i = np.arange(len(xyz) - n)
    j = i // n * n + (i + 1) % n
    cap = np.arange(1, n - 1)
    face = np.vstack(
        [
            np.c_[i, j, i + n],
            np.c_[i + n, j, j + n],
            np.c_[0 * cap, cap, cap + 1] + len(xyz) - n,
        ]
    )
    return xyz, face, np.full_like(xyz, color)


def housing(center, size, albedo):
    # Coarse boxes for the wrist camera and its window, in the hand frame.
    corners = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ]
    )
    xyz = np.array(center) + corners * size * 0.5
    sides = np.array(
        [
            [3, 2, 1, 0],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ]
    )
    triangles = sides[:, [[0, 1, 2], [2, 3, 0]]].reshape(-1, 3)
    return xyz, triangles, np.full_like(xyz, albedo)


def panda(folder):
    atlas = cv2.imread(str(folder / "visual/colors.png"))[:, :, ::-1]
    parts = []
    for j, name in enumerate(PARTS):
        parts.append((j, *obj(folder, name, atlas)))
    for side in [-1, 1]:
        xyz, face, rgb = obj(folder, "finger", atlas)
        xyz = xyz * [side, side, 1] + [0.0, side * 0.015, 0.0584]
        parts.append((8, xyz, face, rgb))
    parts.append((8, *cylinder(0.026, 0.083, 0.126, 36)))
    parts.append((8, *cylinder(0.0108, 0.122, p.TOOL - 0.107, 25)))
    parts.append((8, *housing([-0.043, 0.033, 0.021], [0.036, 0.090, 0.029], 238)))
    parts.append((8, *housing([-0.062, 0.033, 0.022], [0.003, 0.075, 0.018], 42)))
    xyz, face, rgb, links = [], [], [], []
    count = 0
    for j, x, f, c in parts:
        xyz.append(x)
        face.append(f + count)
        rgb.append(c)
        links.append(np.full(len(x), j, np.uint8))
        count += len(x)
    x = np.vstack(xyz)
    f = np.int32(np.vstack(face))
    a, b, c = x[f].transpose(1, 0, 2)
    normals = np.zeros_like(x)
    np.add.at(normals, f.ravel(), np.cross(b - a, c - a).repeat(3, axis=0))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
    return {
        "xyz": x,
        "normal": normals,
        "faces": f,
        "index": np.concatenate(links),
        "rgb": np.float32(np.vstack(rgb)),
    }


def samples(base, december, key):
    root = base.parent.parent
    m = json.loads((root / "snapshots" / base.name / "manifest.json").read_text())
    correction = m["model"]["registration"]["2026-11-24_live"]["correction"]
    if key == "hard":
        paths = [december / f"clip{i}.npz" for i in range(61, 81)]
        for path in paths:
            with np.load(path) as z:
                q = z["q"]
                tip = identify.transform(geometry.forward(q, 0.25)[:, :2], correction)
                yield z["rgb"], q, tip
    else:
        eps = {
            int(Path(e["id"]).stem[2:]): e
            for e in m["episodes"]
            if e["split"] == "train" and "bgroom-aux" in e["id"]
        }
        folder = base / "frames" / (VIEWS[key] + "_bf713330bb932ee9")
        for path in sorted(folder.glob("external-*.npz")):
            e = eps[int(path.stem.split("-")[-1])]
            with np.load(path) as z, np.load(root / "observations" / e["file"]) as obs:
                q = obs["q"][z["frame"], :7]
                yield z["rgb"], q, z["xy"]


# Approximate vertical vanishing directions from upper-arm silhouettes.
# Refine on multiple poses with the cap plane held fixed.
INITIAL = {
    "nominal": [-154.0, -278.0, -0.56],
    "easy": [-157.0, -367.0, -0.45],
    "medium": [-165.0, -320.0, -0.62],
    "hard": [-171.0, -325.0, -0.62],
}
EXPOSURES = {
    "nominal": [129, 136, 134],
    "easy": [112, 122, 122],
    "medium": [68, 79, 66],
    "hard0": [1, 53, 170],
    "hard": [1, 96, 127],
    "hard2": [65, 18, 26],
}
YAW = 0.029375


def lifted(P, z):
    H = P.copy()
    H[:, 3] += p.HEIGHT * (P[:, 2] - z)
    H[:, 2] = z
    return H


def collect(batches, key, size):
    """Spread views across clips and time, preferring illumination near the plate."""
    views = []
    for rgb, q, tip in batches:
        means = rgb[:, ::8, ::8].mean(axis=(1, 2))
        for group in np.array_split(np.arange(len(q)), min(size, len(q))):
            delta = np.linalg.norm(means[group] - EXPOSURES[key], axis=1)
            i = group[delta.argmin()]
            if delta.min() < (25 if key.startswith("hard") else 54):
                views.append((rgb[i].copy(), q[i].copy(), tip[i].copy()))
    if not views:
        raise ValueError(f"No synchronized training images for {key}")
    return views


def edges(img):
    # Normalize for strongly colored LEDs before extracting edges.
    mono = img.max(axis=2)
    mono = cv2.normalize(mono, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.Canny(cv2.GaussianBlur(mono, (5, 5), 1.0), 30, 65)


def refine(arm, P, views, key):
    """Iteratively align projected contour points to training image edges."""
    from scipy.ndimage import distance_transform_edt
    from scipy.optimize import least_squares

    initial = np.array(INITIAL[key])
    z = initial.copy()
    subset = [
        views[i] for i in np.linspace(0, len(views) - 1, min(14, len(views)), dtype=int)
    ]
    nearest = [
        distance_transform_edt(
            edges(v[0]) == 0, return_distances=False, return_indices=True
        )
        for v in subset
    ]
    for it in range(12):
        H = lifted(P, z)
        src, dst = [], []
        for (img, q, tip), field in zip(subset, nearest, strict=True):
            depth = p.depths()
            arm.draw(np.zeros_like(img), depth, q, tip, H, YAW, arm.rgb)
            mask = np.uint8(np.isfinite(depth))
            border = mask - cv2.erode(mask, np.ones((3, 3), np.uint8))
            border[:2] = border[-2:] = border[:, :2] = border[:, -2:] = 0
            y, x = np.nonzero(border)
            yy, xx = field[:, y, x]
            d = depth[y, x]
            xyz = (np.c_[x * d, y * d, d] - H[:, 3]) @ np.linalg.inv(H[:, :3]).T
            keep = (xyz[:, 2] > 0.12) & (np.abs(x - xx) + np.abs(y - yy) < 22)
            src.append(xyz[keep])
            dst.append(np.c_[xx[keep], yy[keep]])
        src, dst = np.vstack(src), np.vstack(dst)

        def residual(param, src=src, dst=dst):
            uv = p.project(lifted(P, param), src)[:, :2]
            return np.r_[(uv - dst).ravel(), (param - initial) / [1, 1, 0.005]]

        z = least_squares(residual, z, loss="soft_l1", f_scale=6 if it < 6 else 2).x
    return lifted(P, z)


def calibrate(base, december, arm):
    calibrated = {}
    for key in p.VIEWS:
        views = collect(samples(base, december, key), key, 6)
        P = refine(arm, p.projection(base, key), views, key)
        print(key, len(views), "views, vertical", P[:, 2], flush=True)
        calibrated[key] = P.tolist()
    return calibrated


def bake(arm, views, P):
    """Fuse depth-visible samples in link coordinates without storing any frames."""
    values = np.full((len(views), len(arm.xyz), 3), np.nan, np.float32)
    # Use a robust material prior to keep the arm coherent on newly exposed faces.
    for k, (img, q, tip) in enumerate(views):
        depth = p.depths()
        uvz = arm.draw(np.zeros_like(img), depth, q, tip, P, YAW, arm.rgb)
        u, v = np.int32(np.rint(uvz[:, :2])).T
        keep = np.flatnonzero((u > 1) & (v > 1) & (u < 446) & (v < 250))
        interior = cv2.erode(
            np.isfinite(depth).astype(np.uint8), np.ones((5, 5), np.uint8)
        )
        x, y = u[keep], v[keep]
        visible = (interior[y, x] > 0) & (np.abs(depth[y, x] - uvz[keep, 2]) < 0.005)
        ids = keep[visible]
        values[k, ids] = cv2.remap(
            img, np.float32(uvz[ids, None, :2]), None, cv2.INTER_LINEAR
        )[:, 0]

    count = np.isfinite(values[:, :, 0]).sum(axis=0)
    seen = count > 0
    observed = np.zeros_like(arm.rgb)
    observed[seen] = np.nanmedian(values[:, seen], axis=0)
    light = np.percentile(observed[(count >= 3) & (arm.rgb[:, 0] > 235)], 65, axis=0)
    prior = arm.rgb / 255 * light
    # The black tool and dark joint trim occupy only a few pixels. Bound stray
    # cloth samples near the silhouette and keep their original material contrast.
    weight = 0.72 * np.minimum(count[:, None] / 5, 1.0)
    delta = np.clip(observed - prior, -0.46 * light - 3, 0.38 * light + 3)
    weight[arm.rgb[:, 0] < 50] *= 0.24
    baked = prior + weight * delta
    print(
        f"{len(views)} frames, {seen.sum()} sampled vertices, white {light.round()}",
        flush=True,
    )
    return np.float32(baked), count.astype(np.uint16)


def main():
    import pusht3d_backgrounds
    import pusht3d_block

    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("outputs/real2sim/pusht")
    parser.add_argument(
        "--base", type=Path, default=root / "closed_loop/1fcac7ed9149d815"
    )
    parser.add_argument(
        "--december", type=Path, default=root.parent / "pusht-work/perclip/extra/static"
    )
    parser.add_argument(
        "--panda",
        type=Path,
        default=Path(".venv/lib/python3.12/site-packages/pybullet_data/franka_panda"),
    )
    opts = parser.parse_args()
    cv2.setNumThreads(1)
    dest = opts.base / "mesh/assets"
    dest.mkdir(exist_ok=True, parents=True)
    data = panda(opts.panda / "meshes")
    arm = p.Arm(data)
    cal = calibrate(opts.base, opts.december, arm)
    for key in p.VIEWS:
        batches = list(samples(opts.base, opts.december, key))
        for name in ["hard0", "hard", "hard2"] if key == "hard" else [key]:
            print(name, flush=True)
            views = collect(batches, name, 6)
            data["rgb_" + name], data["count_" + name] = bake(
                arm, views, np.array(cal[key])
            )
        del batches
    np.savez_compressed(dest / "panda.npz", **data, yaw=YAW)
    (dest / "projection.json").write_text(json.dumps(cal, indent=2) + "\n")
    pusht3d_block.extract(opts.base)
    pusht3d_backgrounds.build(opts.base, dest)


if __name__ == "__main__":
    main()
