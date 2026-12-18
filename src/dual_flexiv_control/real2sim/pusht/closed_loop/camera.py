"""Policy cameras in 448 x 252 pixels, downsampled before network letterboxing."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .. import geometry, render

# Planar homographies fitted to T silhouettes in training camera coordinates.
# Static origins are (.48, 0) m. The wrist origin moves with the pusher.
TOP = {
    "nominal": [
        [334.90, -124.53, 230.33],
        [-108.74, -56.14, 144.49],
        [0.5481, 0.5472, 1],
    ],
    "easy_aug_right": [
        [437.26, 61.43, 293.31],
        [-84.15, -6.82, 193.23],
        [0.363, 1.059, 1],
    ],
    "easy_aug_left": [
        [-201.26, -415.53, 227.71],
        [-51.91, 130.49, 146.23],
        [0.600, -0.787, 1],
    ],
    "medium": [
        [-190.33, -404.12, 237.97],
        [-53.90, 129.49, 146.20],
        [0.596, -0.775, 1],
    ],
    "hard": [[-197.62, -388.62, 238.85], [-54.03, 136.39, 146.23], [0.570, -0.715, 1]],
    "wrist": [
        [-431.66, -1302.92, 276.09],
        [-1344.98, -41.71, 40.57],
        [-2.231, 0.239, 1],
    ],
}
ORIGIN = np.array([0.48, 0])
SIZE = (448, 252)


def view(condition, camera):
    return condition + "_" + camera if condition == "easy" else condition


def planes(name):
    top = np.array(TOP[name])
    bottom = top.copy()
    if name == "nominal":
        bottom = np.array(
            [[327.77, -121.88, 231.06], [-106.42, -54.95, 151.74], [0.5364, 0.5355, 1]]
        )
    else:
        # Recover the third axis from the first two columns of K^-1 H.
        f = 347 if name == "wrist" else 360
        k = np.array([[f, 0, 224], [0, f, 126], [0, 0, 1]])
        a, b = (np.linalg.inv(k) @ top)[:, :2].T
        bottom[:, 2] -= 0.032 * (k @ np.cross(a, b)) / np.linalg.norm(a)
    return top, bottom


def polygon(h, xy):
    return np.rint(geometry.project(h, xy)).astype(np.int32)


def block(img, hs, xy, color, *, wrist=False):
    top, base = [polygon(h, xy) for h in hs]
    # Fill each side quad before the turquoise cap.
    cv2.fillPoly(img, [base], (172, 94, 14), cv2.LINE_AA)
    for i in range(8):
        cv2.fillConvexPoly(
            img,
            np.array([top[i - 1], top[i], base[i], base[i - 1]]),
            (180, 107, 17) if wrist else (234, 154, 43),
            cv2.LINE_AA,
        )
    if wrist:
        cv2.polylines(img, [top], True, (88, 50, 20), 5, cv2.LINE_AA)
        cv2.fillPoly(img, [top], color, cv2.LINE_AA)
        return
    cv2.fillPoly(img, [top], color, cv2.LINE_AA)
    cv2.polylines(img, [top], True, tuple(int(x * 0.85) for x in color), 1, cv2.LINE_AA)


def wrist_texture(name):
    """Gingham fabric has separate light and dark bands along both axes.

    The wrist footage gives four median colors per lighting setting. The
    reference T and return marker use the same millimeter coordinates.
    """
    y, x = np.indices((1400, 1400))
    colors = {
        "easy_aug_right": [
            [16, 24, 23],
            [88, 93, 90],
            [120, 129, 130],
            [224, 225, 226],
        ],
        "nominal": [[33, 39, 39], [118, 120, 116], [166, 166, 165], [252, 253, 252]],
        "medium": [[10, 15, 11], [65, 62, 55], [90, 90, 83], [178, 172, 164]],
    }
    palette = np.uint8(colors.get(name, colors["easy_aug_right"]))
    X = (np.cos((x - 700 - 35) * np.pi / 37.5) > 0).astype(int)
    Y = (np.cos((y - 700 - 30) * np.pi / 37.5) > 0).astype(int)
    tex = palette[2 * X + Y]
    cv2.polylines(
        tex,
        [np.rint(render.OUTLINE * 1030 + [705, 700]).astype(np.int32)],
        True,
        (145, 25, 21),
        5,
        cv2.LINE_AA,
    )
    cv2.circle(tex, (729, 1035), 14, (155, 32, 25), 5)
    return tex


def wrist_planes(reference, q):
    """Rotate and translate both calibrated planes with the simulated flange.

    The origin is the tool tip, already tracked in XY. Recover the camera's
    normal axis from the plane axes and apply the change from the measured
    tool frame to the orientation used for calibration. Retain measured height.
    """
    from . import controller

    p, r, _ = controller.forward(q)
    rotation = controller.LOCK @ r.T
    ztip = p[2] + 0.2504 * r[2, 2]
    nominal = 0.265 + 0.2504 * controller.LOCK[2, 2]
    k = np.array([[347.0, 0, 224], [0, 347, 126], [0, 0, 1]])
    result = []
    for h, z in zip(reference, (0.032, 0.0), strict=True):
        u, v = np.linalg.solve(k, h[:, :2]).T
        normal = k @ np.cross(u, v) / np.linalg.norm(u)
        axes = np.column_stack((h[:, :2], normal)) @ rotation
        origin = h[:, 2] - (z - nominal) * normal + (z - ztip) * axes[:, 2]
        result.append(np.column_stack((axes[:, :2], origin)))
    return tuple(result)


class Cameras:
    def __init__(self, path, name):
        self.name = name
        self.static = planes(name)
        # The ground homography is calibrated against the independent 75 mm
        # brightness periods of the fabric. The cap plane uses T silhouettes.
        self.wrist = (
            planes("wrist")[0],
            np.array(
                [
                    [-392.16, -1155.06, 268.11],
                    [-1187.30, -71.37, 32.55],
                    [-2.053, 0.0209, 1.0],
                ]
            ),
        )
        self.texture = wrist_texture(name)
        self.hand = cv2.imread(str(path / "wrist.png"))[:, :, ::-1].copy()
        mask = np.zeros((252, 448), np.uint8)
        poly = np.array(
            [
                [135, 251],
                [166, 215],
                [171, 182],
                [217, 182],
                [217, 175],
                [236, 175],
                [236, 152],
                [275, 151],
                [251, 42],
                [253, 26],
                [264, 19],
                [276, 20],
                [284, 28],
                [333, 150],
                [403, 150],
                [447, 201],
                [447, 251],
            ]
        )
        cv2.fillPoly(mask, [poly], 255)
        self.mask = mask
        # The physical wrist has soft illumination, a shadow next to the
        # tool and fine cloth texture. Keep the texture fixed across requests.
        y, x = np.indices((252, 448))
        shade = (
            1
            - 0.30 * np.exp(-(((x - 277 - y * 0.22) / 58) ** 2))
            - 0.12 * ((x - 170) / 260) ** 2
        )
        grain = np.random.default_rng(13).normal(1, 0.095, (252, 448))
        self.shade = np.float32((grain * shade)[:, :, None])
        data = np.load(path / (name + ".npz"))
        self.images = data["rgb"]
        self.goals = data["goal"]
        self.tips = data["xy"]
        self.tree = cKDTree(
            np.c_[self.tips - self.goals[:, :2], 0.32 * self.goals[:, :2]]
        )

    def draw(self, pose, tip, goal, *, wrist_state=None):
        _, idx = self.tree.query(np.r_[tip - goal[:2], 0.32 * goal[:2]])
        # The target painted on the sampled table defines its world origin.
        ref = self.goals[idx]
        xy = render.world(pose) - goal[:2] + ref[:2] - ORIGIN
        img = self.images[idx].copy()
        # Color temperature follows the reference room lighting.
        white = img[::9, ::9].mean(axis=(0, 1))
        tint = np.clip((white + 10) / (white.mean() + 10), 0.65, 1.35)
        color = tuple(int(v) for v in np.array([10, 167, 157]) * tint)
        block(img, self.static, xy, color)
        # Keep the visible pusher in front of the block.
        foot = polygon(self.static[0], (tip - goal[:2] + ref[:2] - ORIGIN)[None])[0]
        pole = polygon(self.static[0], (self.tips[idx] - ORIGIN)[None])[0]
        # Above the tool there is a wrist in front of the tabletop.
        u, v = pole
        if v > 42 and u > 0:
            sl = np.s_[: v - 42, max(0, u - 32) : u + 32]
            img[sl] = self.images[idx][sl]
        if np.linalg.norm(foot - pole) > 12:
            # Avoid a second stick in areas with sparse arm samples.
            foot = pole
        cv2.line(
            img,
            tuple(foot),
            tuple(pole + [int((pole[0] - 224) * 0.07), -42]),
            (24, 24, 22),
            9,
            cv2.LINE_AA,
        )
        wrist_planes_now = self.wrist
        if wrist_state is not None:
            pose, tip, q = wrist_state
            wrist_planes_now = wrist_planes(self.wrist, q)
        delta = goal[:2] - tip
        c, s = np.cos(goal[2]), np.sin(goal[2])
        transform = np.eye(3)
        transform[:2, :2] = np.array([[c, -s], [s, c]]) * 0.001
        transform[:2, 2] = delta - transform[:2, :2] @ [700, 700]
        wrist = cv2.warpPerspective(
            self.texture,
            wrist_planes_now[1] @ transform,
            SIZE,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if np.linalg.norm(pose[:2] - tip) < 0.39:
            block(
                wrist,
                wrist_planes_now,
                render.world(pose) - tip,
                (9, 166, 159),
                wrist=True,
            )
        cv2.copyTo(self.hand, self.mask, wrist)
        wrist = np.clip(wrist * self.shade * np.float32(tint), 0, 255).astype(np.uint8)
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
