"""A lightweight high-right RGB observation model for closed-loop policy tests."""

import cv2
import numpy as np

from .geometry import BACK, project

OUTLINE = np.array(
    [
        (0, -0.10),
        (0.05, -0.10),
        (0.05, -0.025),
        (0.20, -0.025),
        (0.20, 0.025),
        (0.05, 0.025),
        (0.05, 0.10),
        (0, 0.10),
    ]
) + [BACK, 0.0]


def world(pose, local=OUTLINE):
    x, y, a = pose
    c, s = np.cos(a), np.sin(a)
    return local @ [[c, s], [-s, c]] + [x, y]


def coverage(pose, goal):
    """Fraction of target area covered by the object, both with nonoverlapping parts."""
    return float(coverages(np.asarray(pose)[None], goal)[0])


def coverages(poses, goal):
    """Intersect disjoint T rectangles in the goal frame in millimetres.

    OpenCV uses absolute tolerances. Metre-scale inputs occasionally return a
    whole box for nearly coincident edges instead of a sliver.
    """
    poses = np.asarray(poses) - goal
    cs, sn = np.cos(goal[2]), np.sin(goal[2])
    x, y = (poses[:, :2] @ [[cs, -sn], [sn, cs]]).T
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    parts = (OUTLINE[[0, 1, 6, 7]], OUTLINE[[2, 3, 4, 5]])
    targets = [(part * 1000).astype(np.float32) for part in parts]
    areas = np.zeros(len(poses))
    for part in parts:
        u, v = part.T
        corners = np.stack(
            [
                x[:, None] + np.outer(c, u) - np.outer(s, v),
                y[:, None] + np.outer(s, u) + np.outer(c, v),
            ],
            axis=-1,
        )
        corners = (corners * 1000).astype(np.float32)
        for target in targets:
            areas += np.fromiter(
                (cv2.intersectConvexConvex(box, target)[0] for box in corners),
                float,
                count=len(corners),
            )
    # Float32 polygon intersections may round an identical pose just below
    # 100% and spuriously eliminate the 1.00 IoU candidate during calibration.
    areas[np.all(poses == 0, axis=1)] = 50**2 * 7
    return np.clip(areas / (50**2 * 7), 0, 1)


def palette(jpeg):
    frame = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("missing Jeju reference image")
    # Per-channel statistics from the lit working surface only. No image
    # of the original T or the original arm is pasted into a rollout.
    roi = frame[180:330, 180:530, ::-1].reshape(-1, 3)
    return np.percentile(roi, [15, 85], axis=0)


def locate(jpeg, plane, expected):
    """Local template match when the sparse first mask is unusable.

    Rectify to 4 mm per pixel near the position prior. Favor a smooth T top
    with sharp edges and a distinct color from its surrounding ring.
    """
    image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
    n = 128
    scale = 250.0
    shift = np.array(
        [
            [scale, 0, n / 2 - scale * expected[0]],
            [0, scale, n / 2 - scale * expected[1]],
            [0, 0, 1.0],
        ]
    )
    warped = cv2.warpPerspective(image, shift @ plane @ np.diag([2.0, 2.0, 1.0]), (n, n))
    v = warped.astype("f") / 255
    mean = cv2.blur(v, (3, 3))
    texture = np.sqrt(np.maximum(cv2.blur(v * v, (3, 3)) - mean * mean, 0).mean(axis=2))
    texture = np.minimum(texture, 0.25)
    result = []
    for da in [-0.14, -0.07, 0.0, 0.07, 0.14]:
        a = expected[2] + da
        shape = np.zeros((91, 91), np.uint8)
        poly = world([0, 0, a])
        cv2.fillPoly(shape, [np.rint(poly * scale + 45).astype("i")], 1)
        inside = cv2.erode(shape, np.ones((5, 5), "uint8")).astype("f")
        ring = (
            cv2.dilate(shape, np.ones((5, 5), "uint8")) - cv2.erode(shape, np.ones((3, 3), "uint8"))
        ).astype("f")
        norm = inside / inside.sum()
        kernel = ring / ring.sum() - norm
        gradient = cv2.matchTemplate(texture, kernel, cv2.TM_CCORR)
        var = cv2.matchTemplate(np.sum(v * v, axis=2), norm, cv2.TM_CCORR) - sum(
            cv2.matchTemplate(v[:, :, i], norm, cv2.TM_CCORR) ** 2 for i in range(3)
        )
        chrom = np.sqrt(
            sum(cv2.matchTemplate(v[:, :, i], kernel, cv2.TM_CCORR) ** 2 for i in range(3))
        )
        score = gradient + 0.4 * chrom - 0.8 * var
        y, x = np.unravel_index(np.argmax(score), score.shape)
        result.append(
            (
                score[y, x],
                [(x + 45 - 64) / scale + expected[0], (y + 45 - 64) / scale + expected[1], a],
            )
        )
    return max(result, key=lambda item: item[0])


class Renderer:
    def __init__(self, plane, colors, conditions, goal):
        self.plane = np.linalg.inv(plane)
        self.view = "novel_view" in conditions
        low, high = np.array(colors, dtype=float)
        if "relighting" in conditions:
            high *= [1, 0.55, 0.42]
        self.light = high / 230
        self.canvas = np.empty((360, 640, 3), np.uint8)
        self.canvas[:] = self.color(
            [25, 27, 31] if "black_curtains" in conditions else [55, 59, 64]
        )
        # A high-right approximation, with lighting sampled at reset. Clutter
        # changes the observation and has no unmeasured contact parameters.
        plain = "background_replacement" in conditions or "hard" in conditions
        grid = np.mgrid[-2:21, -13:14].transpose(1, 2, 0) * 0.05
        uv = self.pixel(grid.reshape(-1, 2)).reshape(*grid.shape)
        for i in range(len(uv) - 1):
            for j in range(uv.shape[1] - 1):
                q = uv[i : i + 2, j : j + 2].reshape(4, 2)[[0, 1, 3, 2]]
                value = high * 0.90 if plain else (high if (i + j) % 2 else low)
                cv2.fillConvexPoly(self.canvas, q, tuple(value), cv2.LINE_AA)
        if plain:
            for xy in self.pixel(grid[::2, ::2].reshape(-1, 2) + [0.025, 0.025]):
                cv2.drawMarker(
                    self.canvas, xy, self.color([172, 146, 157]), cv2.MARKER_TILTED_CROSS, 5
                )
        n = 8 if "hard" in conditions else 4 if set(conditions) & {"medium", "distractor"} else 0
        places = [
            [0.72, -0.30],
            [0.69, 0.24],
            [0.28, -0.35],
            [0.27, 0.31],
            [0.8, 0.04],
            [0.77, -0.12],
            [0.48, -0.4],
            [0.81, 0.2],
        ]
        for j, xy in enumerate(self.pixel(np.array(places[:n]).reshape(-1, 2))):
            color = ([189, 44, 39], [247, 240, 219], [242, 194, 41], [83, 143, 105])[j % 4]
            cv2.ellipse(
                self.canvas, xy, (19, 14), 0, 0, 360, self.color([60, 60, 70]), -1, cv2.LINE_AA
            )
            cv2.rectangle(self.canvas, xy - [19, 27], xy + [19, 0], self.color(color), -1)
            cv2.ellipse(
                self.canvas, xy - [0, 27], (19, 10), 0, 0, 360, self.color(color), -1, cv2.LINE_AA
            )
            cv2.ellipse(
                self.canvas,
                xy - [0, 27],
                (15, 7),
                0,
                0,
                360,
                self.color(np.array(color) * 0.6),
                -1,
                cv2.LINE_AA,
            )
        cv2.polylines(
            self.canvas, [self.pixel(world(goal))], True, self.color([225, 45, 70]), 2, cv2.LINE_AA
        )

    def color(self, base):
        return tuple(np.clip(self.light * base, 0, 255).tolist())

    def pixel(self, xy):
        if self.view:
            xy = (xy - [0.475, 0]) @ [[0.866, 0.5], [-0.5, 0.866]] + [0.475, 0]
        return np.rint(project(self.plane, xy) / 2).astype(np.int32)

    def draw(self, pose, tip):
        frame = self.canvas.copy()
        poly = self.pixel(world(pose))
        for k in range(9, 0, -1):
            cv2.fillPoly(frame, [poly + [0, k]], self.color([241, 162, 52]), cv2.LINE_AA)
        cv2.fillPoly(frame, [poly], self.color([20, 174, 169]), cv2.LINE_AA)
        cv2.polylines(frame, [poly], True, self.color([15, 115, 120]), 1, cv2.LINE_AA)
        xy = self.pixel(tip[None])[0]
        head = xy + [(xy[0] - 320) // 8, -83]
        cv2.line(frame, xy, head, (22, 22, 25), 10, cv2.LINE_AA)
        cv2.line(frame, head, head - [27, 23], self.color([178, 182, 184]), 29, cv2.LINE_AA)
        return frame
