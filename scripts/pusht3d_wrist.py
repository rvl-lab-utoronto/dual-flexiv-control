"""Full-resolution Jeju wrist view from the tool pose and a rectified T cap."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dual_flexiv_control.real2sim.pusht import render
from dual_flexiv_control.real2sim.pusht.closed_loop import camera

# Calibrated independently of the cap using the 75 mm gingham period.
GROUND = np.array(
    [
        [-392.16, -1155.06, 268.11],
        [-1187.30, -71.37, 32.55],
        [-2.053, 0.0209, 1.0],
    ]
)
HAND = np.array(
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
    ],
    dtype=np.int32,
)


def relative(pose, tip):
    """Map object or goal coordinates in metres to the tool's XY origin."""
    x, y, angle = pose
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, x - tip[0]], [s, c, y - tip[1]], [0, 0, 1]])


class Wrist:
    def __init__(self, assets, block, name, tint):
        path = Path(assets)
        if path.is_dir():
            path /= "wrist.png"
        hand = cv2.imread(str(path))
        if hand is None or hand.shape != (*camera.SIZE[::-1], 3):
            raise ValueError(f"Expected a 448 × 252 wrist reference at {path}")
        self.hand = cv2.cvtColor(hand, cv2.COLOR_BGR2RGB)
        self.mask = np.zeros(hand.shape[:2], np.uint8)
        cv2.fillPoly(self.mask, [HAND], 255)
        self.planes = (np.array(camera.TOP["wrist"]), GROUND)
        self.fabric = (
            np.load(path.parent / "wrist_texture.npy")
            if name == "hard"
            else camera.wrist_texture(name)
        )
        self.fabric_xy = np.array([[0.001, 0, -0.7], [0, 0.001, -0.7], [0, 0, 1]])
        self.top = block["top"]
        h, w = self.top.shape[:2]
        x0, y0, x1, y1 = block["bounds"]
        self.top_xy = np.array(
            [[(x1 - x0) / (w - 1), 0, x0], [0, (y1 - y0) / (h - 1), y0], [0, 0, 1]]
        )

        # Match the fixed grain and tool shadow in the Jeju wrist calibration.
        y, x = np.indices(self.mask.shape)
        shade = (
            1
            - 0.30 * np.exp(-(((x - 277 - y * 0.22) / 58) ** 2))
            - 0.12 * ((x - 170) / 260) ** 2
        )
        grain = np.random.default_rng(13).normal(1, 0.095, self.mask.shape)
        self.shade = (grain * shade).astype(np.float32)[..., None]
        self.tint = np.asarray(tint, np.float32).reshape(3)

    def draw(self, pose, tip, goal, q):
        """Return a 252 × 448 × 3 uint8 RGB image before policy preprocessing."""
        planes = camera.wrist_planes(self.planes, q) if q is not None else self.planes
        wrist = cv2.warpPerspective(
            self.fabric,
            planes[1] @ relative(goal, tip) @ self.fabric_xy,
            camera.SIZE,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if np.linalg.norm(np.subtract(pose[:2], tip)) < 0.39:
            xy = render.world(pose) - tip
            # Cull blocks behind the camera before the perspective divide.
            if all(np.all(xy @ h[2, :2] + h[2, 2] > 0.01) for h in planes):
                camera.block(wrist, planes, xy, (9, 166, 159), wrist=True)
                cap = camera.polygon(planes[0], xy)
                mask = np.zeros_like(self.mask)
                cv2.fillPoly(mask, [cap], 255)
                texture = cv2.warpPerspective(
                    self.top,
                    planes[0] @ relative(pose, tip) @ self.top_xy,
                    camera.SIZE,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                cv2.copyTo(texture, mask, wrist)
        cv2.copyTo(self.hand, self.mask, wrist)
        return np.clip(wrist * self.shade * self.tint, 0, 255).astype(np.uint8)
