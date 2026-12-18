"""Articulated Panda and textured, depth-tested Push-T observations for Jeju."""

import json
import math

import cv2
import eval_pusht_closed_loop  # noqa: F401 -- load the offline environments before numba
import numpy as np
from numba import njit

from dual_flexiv_control.real2sim.pusht import render
from dual_flexiv_control.real2sim.pusht.closed_loop import camera, controller

VIEWS = {
    "nominal": "nominal",
    "easy": "easy_aug_right",
    "medium": "medium",
    "hard": "hard",
}
SIZE = camera.SIZE
TOOL = 0.2100 + 0.2504
HEIGHT = 0.032


def projection(base, key):
    """Lift the fitted cap-plane projection to a pinhole camera in robot XYZ."""
    top = (
        np.load(base / "december/assets/static_top.npy")
        if key == "hard"
        else np.array(camera.TOP[VIEWS[key]])
    )
    K = np.array([[360.0, 0, 224], [0, 360, 126], [0, 0, 1]])
    a, b = np.linalg.solve(K, top)[:, :2].T
    z = K @ np.cross(a, b) / np.linalg.norm(a)
    return np.column_stack(
        (top[:, :2], z, top[:, 2] - top[:, :2] @ camera.ORIGIN - HEIGHT * z)
    )


@njit(cache=True)
def transforms(q, tip, yaw):
    """Link-local to table coordinates. Follow the controller's Rx(alpha) Rz(q)."""
    links = np.zeros((9, 3, 4))
    c, s = math.cos(yaw), math.sin(yaw)
    links[0, 0, 0], links[0, 1, 1], links[0, 2, 2] = c, c, 1.0
    links[0, 0, 1], links[0, 1, 0] = -s, s
    for j in range(8):
        c, s = (
            (math.cos(q[j]), math.sin(q[j]))
            if j < 7
            else (math.sqrt(0.5), -math.sqrt(0.5))
        )
        for i in range(3):
            x, y, z, p = links[j, i]
            if j < 7:
                off = controller.OFFSETS[j]
                p += off[0] * x + off[1] * y + off[2] * z
                k = controller.ROLL[j]
                if k:
                    y, z = k * z, -k * y
            else:
                p += 0.107 * z
            links[j + 1, i, 0], links[j + 1, i, 1] = c * x + s * y, c * y - s * x
            links[j + 1, i, 2], links[j + 1, i, 3] = z, p
    for i in range(2):
        delta = tip[i] - (links[7, i, 3] + TOOL * links[7, i, 2])
        links[:, i, 3] += delta
    return links


@njit(cache=True)
def vertices(xyz, normals, index, links, proj, rgb):
    """Project vertices, retaining depth and lighting for texture baking."""
    n = len(xyz)
    uvz = np.empty((n, 3), np.float64)
    colors = np.empty((n, 3), np.float32)
    for v in range(n):
        x, y, z = xyz[v]
        a, b, c = normals[v]
        T = links[index[v]]
        light = 0.0
        for i in range(3):
            r = T[i]
            pos = r[0] * x + r[1] * y + r[2] * z + r[3]
            light += (0.24, -0.35, 0.9)[i] * (r[0] * a + r[1] * b + r[2] * c)
            uvz[v, i] = pos
        for i in range(3):
            colors[v, i] = rgb[v, i] * (0.90 + 0.14 * light)
        x, y, z = uvz[v]
        for i in range(3):
            uvz[v, i] = proj[i, 0] * x + proj[i, 1] * y + proj[i, 2] * z + proj[i, 3]
        if uvz[v, 2] > 0:
            uvz[v, 0] /= uvz[v, 2]
            uvz[v, 1] /= uvz[v, 2]
    return uvz, colors


@njit(cache=True)
def raster(image, depth, uvz, faces, attrs, texture):
    """Perspective-correct barycentric color or UV, smaller homogeneous depth wins."""
    height, width = depth.shape
    for face in faces:
        i, j, k = face
        ax, ay, az = uvz[i]
        bx, by, bz = uvz[j]
        cx, cy, cz = uvz[k]
        if min(az, bz, cz) < 0.01:
            continue
        x0 = max(0, math.ceil(min(ax, bx, cx)))
        x1 = min(width - 1, math.floor(max(ax, bx, cx)))
        if x0 > x1:
            continue
        y0 = max(0, math.ceil(min(ay, by, cy)))
        y1 = min(height - 1, math.floor(max(ay, by, cy)))
        if y0 > y1:
            continue
        dx, dy, ex, ey = bx - ax, by - ay, cx - ax, cy - ay
        det = dx * ey - dy * ex
        if abs(det) < 1e-10:
            continue
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                b = ((x - ax) * ey - (y - ay) * ex) / det
                c = ((y - ay) * dx - (x - ax) * dy) / det
                a = 1 - b - c
                if min(a, b, c) < -1e-7:
                    continue
                a /= az
                b /= bz
                c /= cz
                z = 1 / (a + b + c)
                if z >= depth[y, x]:
                    continue
                depth[y, x] = z
                if texture is None:
                    for h in range(3):
                        val = (a * attrs[i, h] + b * attrs[j, h] + c * attrs[k, h]) * z
                        image[y, x, h] = min(255.0, max(0.0, val + 0.5))
                else:
                    u = round((a * attrs[i, 0] + b * attrs[j, 0] + c * attrs[k, 0]) * z)
                    v = round((a * attrs[i, 1] + b * attrs[j, 1] + c * attrs[k, 1]) * z)
                    for h in range(3):
                        image[y, x, h] = texture[v, u, h]


class Arm:
    def __init__(self, data):
        self.xyz, self.normal, self.index, self.faces, self.rgb = (
            data[k] for k in ("xyz", "normal", "index", "faces", "rgb")
        )

    def draw(self, img, depth, q, tip, P, yaw, rgb):
        links = transforms(q, tip, yaw)
        screen, color = vertices(self.xyz, self.normal, self.index, links, P, rgb)
        raster(img, depth, screen, self.faces, color, None)
        return screen


def depths():
    return np.full((SIZE[1], SIZE[0]), np.inf)


def project(P, xyz):
    coords = xyz @ P[:, :3].T + P[:, 3]
    coords[:, :2] /= coords[:, 2, None]
    return coords


def rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


class Block:
    def __init__(self, data, gain):
        self.top = np.clip(data["top"] * gain, 0, 255).astype(np.uint8)
        x0, y0, x1, y1 = data["bounds"]
        self.uv = np.float32(
            (render.OUTLINE - [x0, y0])
            / [x1 - x0, y1 - y0]
            * (np.array(self.top.shape[1::-1]) - 1)
        )
        self.lit = data["side"] * gain
        self.dark = data["side_shadow"] * gain
        self.cap = np.int32([[0, 1, 6], [0, 6, 7], [2, 3, 4], [2, 4, 5]])
        self.walls = np.int32(
            [
                [i, j, j + 8, i + 8]
                for i, j in zip(range(8), [1, 2, 3, 4, 5, 6, 7, 0], strict=True)
            ]
        )
        self.tris = np.arange(8, dtype=np.int32)[:, None, None] * 4 + np.int32(
            [[0, 1, 2], [0, 2, 3]]
        )

    def draw(self, img, depth, pose, P):
        xy = render.world(pose)
        xyz = np.column_stack((np.tile(xy, (2, 1)), np.repeat([HEIGHT, 0.0], 8)))
        screen = project(P, xyz)
        tangent = np.roll(xy, -1, axis=0) - xy
        light = (tangent @ [0.75, 0.66]) / np.linalg.norm(tangent, axis=1)
        color = self.dark + (0.5 + 0.48 * light[:, None]) * (self.lit - self.dark)
        # Soften the contact shadow on the cloth, before drawing any geometry.
        base = np.int32(np.rint(screen[8:, :2]))
        shadow = np.zeros(depth.shape, np.uint8)
        cv2.fillPoly(shadow, [base + [1, 3]], 70)
        shadow = cv2.GaussianBlur(shadow, (13, 13), 3)
        cv2.multiply(
            img,
            cv2.cvtColor(255 - shadow, cv2.COLOR_GRAY2RGB),
            dst=img,
            scale=1 / 255.0,
        )
        raster(
            img,
            depth,
            screen[self.walls].reshape(-1, 3),
            self.tris.reshape(-1, 3),
            np.float32(color.repeat(4, axis=0)),
            None,
        )
        raster(img, depth, screen, self.cap, self.uv, self.top)


class MeshCameras:
    """One fixed table per view, indexed only by the December lighting clock."""

    def __init__(self, base, name):
        from eval_pusht_december import WRIST
        from pusht3d_wrist import Wrist

        assets = base / "mesh/assets"
        key = {v: k for k, v in VIEWS.items()}[name]
        self.anchor = np.array(json.loads((assets / "goals.json").read_text())[key])
        self.P = np.array(json.loads((assets / "projection.json").read_text())[key])
        with np.load(assets / "panda.npz") as data:
            self.arm = Arm(data)
            self.yaw = float(data["yaw"])
            phases = ["hard0", "hard", "hard2"] if key == "hard" else [key]
            self.colors = [data["rgb_" + phase] for phase in phases]
        self.plates = []
        self.blocks = []
        self.wrists = []
        with np.load(assets / "block.npz") as f:
            block = dict(f)
        for i, phase in enumerate(phases):
            img = cv2.imread(str(assets / (phase + ".png")))
            if img is None or img.shape != (252, 448, 3):
                raise ValueError(f"Invalid plate {phase}")
            bg = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            self.plates.append(bg)
            if key == "hard":
                path = base / "december/assets"
                fabric = (
                    np.load(path / "wrist_texture.npy", mmap_mode="r")[::10, ::10].mean(
                        (0, 1)
                    )
                    * 0.85
                )
                tint = np.maximum(WRIST[i], 2) / fabric
                gain = np.array(
                    [[0.01, 0.66, 1.55], [0.01, 0.64, 0.94], [0.42, 0.037, 0.04]]
                )[i]
            else:
                path = base / "assets"
                white = bg[::9, ::9].mean((0, 1)) + 10.0
                tint = white / white.mean()
                gain = tint * {"nominal": 1.0, "easy": 0.91, "medium": 0.77}[key]
            self.blocks.append(Block(block, gain))
            self.wrists.append(Wrist(path, block, name, tint))

    def external(self, pose, tip, goal, q, phase=0):
        # Apply one rigid transform to the entire dynamic scene so the painted
        # goal on the plate stays coincident with this rollout's goal.
        yaw = self.anchor[2] - goal[2]
        R = rotation(yaw)
        mapped = np.empty(3)
        mapped[:2] = self.anchor[:2] + R @ (pose[:2] - goal[:2])
        mapped[2] = pose[2] + yaw
        foot = self.anchor[:2] + R @ (tip - goal[:2])
        img = self.plates[phase].copy()
        depth = depths()
        # Short soft shadow cast by the tool on the cloth.
        uv = project(self.P, np.array([[*foot, 0.0], [*(foot + [0.022, 0.047]), 0.0]]))[
            :, :2
        ]
        shadow = np.zeros(depth.shape, np.uint8)
        cv2.line(shadow, *np.rint(uv).astype(np.int32), 72, 8, cv2.LINE_AA)
        shadow = cv2.GaussianBlur(shadow, (17, 17), 4)
        cv2.multiply(
            img,
            cv2.cvtColor(255 - shadow, cv2.COLOR_GRAY2RGB),
            dst=img,
            scale=1 / 255.0,
        )
        self.blocks[phase].draw(img, depth, mapped, self.P)
        self.arm.draw(img, depth, q, foot, self.P, self.yaw + yaw, self.colors[phase])
        return img

    def draw(self, pose, tip, goal, *, q, wrist_state=None, phase=0):
        img = self.external(pose, tip, goal, q, phase)
        wp, wt, wq = wrist_state if wrist_state is not None else (pose, tip, q)
        wrist = self.wrists[phase].draw(wp, wt, goal, wq)
        return np.stack(
            [
                cv2.resize(
                    cv2.GaussianBlur(img, (5, 5), 0.95),
                    (224, 126),
                    interpolation=cv2.INTER_AREA,
                ),
                cv2.resize(
                    cv2.GaussianBlur(wrist, (3, 3), 0.57),
                    (224, 126),
                    interpolation=cv2.INTER_AREA,
                ),
            ]
        )
