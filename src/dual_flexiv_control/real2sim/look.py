"""What the simulated table looks like, photographed from recorded rollouts.

The simulator draws where things are; the look of the rig is in its recordings. From some of them
this makes one file (``LOOK``, under the runtime folder: it holds pictures of the room, so it is not
in the repository) with

* the empty table and the room behind it through the static camera, as if nothing ever stood on it:
  every pixel's usual colour over many moments with the blocks, the arms and their shadows left out;
* the wooden blocks' faces, each one straightened out of a start picture in which it is in full view,
  using the poses ``start_layout`` found.

``dfc_sim_world.look`` shades the simulator's pictures with it. ``scripts/sim_look.py`` makes it.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

LOOK = Path("agent/sim/look/look.npz")      # under the runtime folder
EVERY_S = 6.                                # how far apart the moments of a rollout are
FACES = {"top": (0, 1, 2), "side": (0, 2, 1), "end": (1, 2, 0)}      # along, across, out of the face
PX_PER_M = 1400.                            # of a straightened face
PER_KIND = 9


def moments(path: str, seconds: float, every_s: float = EVERY_S, size=(1280, 720)) -> np.ndarray:
    """Pictures of a video that far apart, over its first ``seconds``."""
    done = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-t", f"{seconds:.2f}", "-vf", f"fps=1/{every_s}",
                           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
    return np.frombuffer(done.stdout, dtype=np.uint8).reshape(-1, size[1], size[0], 3)


def far_edge(middle: np.ndarray) -> np.ndarray:
    """The row at which each column of a picture passes from the room to the table: a straight line,
    laid through where the columns change the most in the upper fifth."""
    import cv2

    grey = cv2.GaussianBlur(middle.astype(np.float32).mean(axis=-1), (0, 0), 1.5)
    rows = len(grey) // 5
    # The table side is even: the last row, going up from it, that is unlike the table just below.
    level = np.median(grey[rows:rows + 40], axis=0)
    step = np.abs(np.diff(grey[:rows], axis=0))
    at = np.array([rows - 1 - int(np.argmax(step[::-1, x] > .06 * level[x])) for x in range(grey.shape[1])], dtype=float)
    x = np.arange(len(at), dtype=float)
    keep = at > 3
    for _ in range(12):
        line = np.polyfit(x[keep], at[keep], 1)
        off = np.abs(at - np.polyval(line, x))
        keep = off <= max(2., np.median(off[keep]) * 1.5)
    return np.polyval(line, x)


def empty_table(pictures: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The table with nothing on it, and which of its pixels are table.

    Beyond the table's far edge every pixel is the middle of all moments. On the table only moments count
    in which neither wood nor anything dark is near, and of those the brighter ones (the others are in a
    shadow); where there are too few, a smooth surface through all the others stands in."""
    import cv2

    height, width = pictures.shape[1:3]
    middle = np.median(pictures, axis=0)
    edge = far_edge(middle)
    table = np.arange(height)[:, None] > edge[None] + 1.5
    clear = np.empty(pictures.shape[:3], dtype=bool)
    for i, picture in enumerate(pictures):
        light, dark = picture.max(axis=-1).astype(int), picture.min(axis=-1).astype(int)
        thing = table & ((light - dark > 30) | (light > 185) | (light < 45))
        thing = cv2.morphologyEx(thing.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))
        clear[i] = table & (cv2.dilate(thing, np.ones((41, 41))) == 0)
    count = clear.sum(axis=0)
    seen = np.zeros((height, width, 3), dtype=np.float32)
    for top in range(0, height, 90):        # in strips: every moment at once would not fit in memory
        strip = slice(top, top + 90)
        values = np.where(clear[:, strip, :, None], pictures[:, strip].astype(np.float32), np.nan)
        with np.errstate(all="ignore"):
            seen[strip] = np.nan_to_num(np.nanpercentile(values, 65, axis=0))
    known = table & (count >= max(6, .12 * len(pictures)))
    y, x = np.mgrid[0:height, 0:width]
    u, v = x / width * 2 - 1, y / height * 2 - 1
    terms = np.stack([u ** i * v ** j for i in range(4) for j in range(9)], axis=-1)
    pick = np.flatnonzero(known.ravel())[::37]
    smooth = np.empty_like(seen)
    for c in range(3):
        fit, *_ = np.linalg.lstsq(terms.reshape(-1, terms.shape[-1])[pick], seen[..., c].ravel()[pick], rcond=None)
        smooth[..., c] = terms @ fit
    # What was seen, less the camera's noise, fading into the surface where nothing was.
    inner = cv2.erode(known.astype(np.uint8), np.ones((7, 7))).astype(np.float32)
    weight = cv2.GaussianBlur(inner, (0, 0), 5)[..., None]
    apart = cv2.GaussianBlur((seen - smooth).clip(-9, 9) * inner[..., None], (0, 0), 5)
    out = np.where(table[..., None], smooth + apart, middle)
    return out.clip(0, 255).astype(np.uint8), table


def _corners(pose, size, face: str, sign: float) -> np.ndarray:
    """The four corners of one face of a block, tabletop frame, in the straightened picture's order:
    rows go up the face's second axis, columns along its first so that writing is not mirrored."""
    from scipy.spatial.transform import Rotation

    along, across, out = FACES[face]
    turn = Rotation.from_quat([*pose[4:7], pose[3]]).as_matrix()
    half = np.array(size, dtype=float) / 2
    corners = []
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        at = np.zeros(3)
        at[along], at[across], at[out] = a * half[along], b * half[across], sign * half[out]
        corners.append(np.array(pose[:3]) + turn @ at)
    # Seen from outside, one of a block's two opposite faces runs the other way round.
    handed = sign * (1. if (along, across, out) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)) else -1.)
    return np.array(corners if handed < 0 else [corners[1], corners[0], corners[3], corners[2]])


def faces(parameters: dict, camera: np.ndarray, poses, picture: np.ndarray, depth: np.ndarray) -> list:
    """Every block face in full view of a picture, straightened: ``(kind, sharpness, picture)``."""
    import cv2

    K, size = np.array(parameters["K"], dtype=float), [float(v) for v in parameters["block_size_m"]]
    see, found = np.linalg.inv(camera), []
    for pose in poses:
        if len(pose) != 7:
            continue
        for kind, (along, across, _) in FACES.items():
            for sign in (-1., 1.):
                corners = _corners(pose, size, kind, sign)
                normal = np.cross(corners[1] - corners[0], corners[3] - corners[0])
                middle = corners.mean(axis=0)
                normal *= np.sign(normal @ (middle - np.array(pose[:3])))
                ray = camera[:3, 3] - middle
                facing = float(normal @ ray / (np.linalg.norm(normal) * np.linalg.norm(ray)))
                if facing < .25:
                    continue
                at = corners @ see[:3, :3].T + see[:3, 3]
                px = at @ K.T
                px = px[:, :2] / px[:, 2:]
                if (px < 6).any() or (px > np.array(parameters["image_size"]) - 7).any():
                    continue
                w, h = round(size[along] * PX_PER_M), round(size[across] * PX_PER_M)
                square = np.array([(0, 0), (w, 0), (w, h), (0, h)], dtype=np.float32)
                into = cv2.getPerspectiveTransform(px.astype(np.float32), square)
                flat = cv2.warpPerspective(picture, into, (w, h), flags=cv2.INTER_CUBIC)
                # In full view: the depth picture has the face itself all over it.
                seen = cv2.warpPerspective(np.nan_to_num(depth).astype(np.float32), into, (w, h), flags=cv2.INTER_NEAREST)
                v, u = np.mgrid[0:h, 0:w]
                spot = (corners[0] + (corners[1] - corners[0]) * (u[..., None] + .5) / w
                        + (corners[3] - corners[0]) * (v[..., None] + .5) / h)
                there = (spot @ see[:3, :3].T + see[:3, 3])[..., 2]
                inner = (slice(h // 8, -(h // 8)), slice(w // 16, -(w // 16)))
                if np.mean(np.abs(seen - there)[inner] < .008) < .93:
                    continue
                area = cv2.contourArea(px.astype(np.float32))
                found.append((kind, area, flat))
    return found


def choose(found: list, kind: str, count: int = PER_KIND) -> np.ndarray:
    """The ``count`` largest faces of one kind, no two alike."""
    import cv2

    kept, marks = [], []
    for _, _, flat in sorted((f for f in found if f[0] == kind), key=lambda f: -f[1]):
        if (flat.min(axis=-1) > 235).mean() > .15:
            continue    # too bright for the camera: no grain left
        mark = cv2.resize(flat, (48, 16), interpolation=cv2.INTER_AREA).astype(float).mean(axis=-1)
        mark = (mark - mark.mean()) / (mark.std() + 1e-6)
        if any(max((mark * m).mean(), (mark[::-1, ::-1] * m).mean()) > .75 for m in marks):
            continue    # the same block again, perhaps turned round
        kept.append(flat)
        marks.append(mark)
        if len(kept) == count:
            break
    if not kept:
        raise ValueError(f"no {kind} face of a block is in full view in any start picture")
    return np.stack(kept)


def reflectance(kinds: dict) -> dict:
    """Faces as photographed turned into what the wood itself gives back, linear, 1 being a face looking
    up in full light at its usual brightness: tops against each other, sides and ends (which get hardly
    any light) each by its own grain around the tops' colour."""
    out = {}
    for name, faces in kinds.items():
        h, w = faces.shape[1:3]
        trim = (slice(None), slice(round(h * .09), -round(h * .09)), slice(round(w * .04), -round(w * .04)))
        linear = np.power(faces[trim].astype(np.float32) / 255., 2.2)
        if name != "top":
            level = np.median(linear, axis=(1, 2), keepdims=True)
            fine = (level.max(axis=(1, 2, 3)) < .35) & (np.percentile(linear, 97, axis=(1, 2, 3)) < 2.5 * level.max(axis=(1, 2, 3)))
            linear, level = linear[fine], level[fine]
            tops = np.median(out["top"], axis=(0, 1, 2))
            linear = np.clip(linear / np.maximum(level, 1e-4), .45, 1.5) * tops
        out[name] = linear.astype(np.float32)
    return out
