"""Numbered block registration and a matching projection of the simulated outcome."""

import cv2
import numpy as np

from ..camera_geometry import cameras_from

_COLORS = ((78, 228, 201), (255, 181, 83), (171, 157, 255), (255, 130, 157), (176, 222, 95))
_INK = (16, 24, 37)


def preview(parameters, rgb, initial, final, paths):
    """Return uint8 RGB. Poses are tabletop xyz + wxyz, tool paths are tabletop xyz."""
    tracks = {s: np.asarray(p) for s, p in paths.items()
              if len(p) > 1 and np.ptp(p, axis=0).max() > .0005}
    table = parameters["table"]
    size = np.asarray(table["size"])
    aspect = rgb.shape[0] / rgb.shape[1] if rgb is not None else size[1] / size[0]
    width = min(960, int((450 if tracks else 930) / aspect))
    height = round(width * aspect)
    if rgb is not None:
        camera = cameras_from(parameters)["static"]
        pose = np.linalg.solve(camera.pose(), table["pose"])
        pose[:3, 3] += pose[:3, 2] * size[2] / 2
        projection = camera.intrinsics((height, width)) @ pose[:3]
    else:
        # A plan view needs no camera calibration.
        scale = width / size[0]
        projection = np.array([[scale, 0, 0, width / 2], [0, -scale, 0, height / 2], [0, 0, 0, 1]])

    def pixels(xyz):
        uvz = xyz @ projection[:, :3].T + projection[:, 3]
        return np.rint(uvz[:, :2] / np.maximum(uvz[:, 2:], 1e-5)).clip(-1e5, 1e5).astype(np.int32)

    corners = np.array([[x, y, z] for z in (-1, 1) for x, y in
                        ((-1, -1), (1, -1), (1, 1), (-1, 1))]) * parameters["block_size_m"] / 2

    def panel(title, poses, photo=None, trails=None):
        canvas = np.full((height + 30, width, 3), _INK, np.uint8)
        image = canvas[30:]
        if photo is not None:
            image[:] = cv2.resize(photo, (width, height), interpolation=cv2.INTER_AREA)
        else:
            for axis in (0, 1):
                n = int(size[axis] * 5)
                for tick in range(-n, n + 1):
                    line = np.zeros((2, 3))
                    line[:, axis] = tick / 10
                    line[:, 1 - axis] = size[1 - axis] * np.array([-.5, .5])
                    cv2.polylines(image, [pixels(line)], False, (40, 55, 74), 1, cv2.LINE_AA)
        cv2.putText(canvas, title, (10, 21), 0, .55, (235, 242, 251), 1, cv2.LINE_AA)
        for i, row in enumerate(np.asarray(poses)):
            # Rotate the eight local corners by the body's unit quaternion.
            q = row[4:]
            cross = 2 * np.cross(q, corners)
            box = pixels(row[:3] + corners + row[3] * cross + np.cross(q, cross))
            color = _COLORS[i % len(_COLORS)]
            hull = cv2.convexHull(box)
            if photo is None:
                cv2.fillConvexPoly(image, hull, tuple(c // 3 for c in color), cv2.LINE_AA)
            cv2.polylines(image, [hull, box[4:]], True, color, 2, cv2.LINE_AA)
        for side, path in (trails or {}).items():
            color, x = ((86, 188, 255), width - 234) if side == "left" else ((255, 120, 83), width - 122)
            cv2.putText(canvas, side + " TCP", (x, 21), 0, .55, color, 1, cv2.LINE_AA)
            points = pixels(path)
            cv2.polylines(image, [points], False, color, 2, cv2.LINE_AA)
            cv2.circle(image, points[0], 5, color, 1, cv2.LINE_AA)
            cv2.circle(image, points[-1], 5, color, -1, cv2.LINE_AA)
        for i, (x, y) in enumerate(pixels(np.asarray(poses).reshape(-1, 7)[:, :3])):
            cv2.circle(image, (x, y), 12, _INK, -1, cv2.LINE_AA)
            color = _COLORS[i % len(_COLORS)]
            cv2.putText(image, str(i), (x - 5 * len(str(i)), y + 5), 0, .5, color, 2, cv2.LINE_AA)
        return canvas

    start = panel("Registered blocks" if rgb is not None else "Initial blocks", initial, rgb)
    if not tracks and np.allclose(initial, final, atol=.0005):
        return start
    return np.vstack((start, panel("Simulated end   /   10 cm grid", final, trails=tracks)))
