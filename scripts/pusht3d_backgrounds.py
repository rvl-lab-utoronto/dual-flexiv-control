"""Extract fixed external camera plates from the frozen Push T training bank.

The masks and frame indices are calibrated for revision 1fcac7ed9149d815.
Use disjoint robot positions within each view, keeping one exposure and
one reference frame across the whole goal. The bank's RGB frames already
exclude the movable block, but some have inconsistent patch illumination.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = (
    Path(__file__).resolve().parents[1]
    / "outputs/real2sim/pusht/closed_loop/1fcac7ed9149d815"
)
Y, X = np.indices((252, 448), dtype=np.float32)


def blend(base, patch, points, sigma=1.5):
    """Feather a hand-labelled region of unobscured pixels."""
    mask = np.zeros(X.shape, dtype=np.float32)
    cv2.fillPoly(mask, [np.int32(points)], 1.0)
    alpha = cv2.GaussianBlur(mask, (0, 0), sigma)[:, :, None]
    return base + alpha * (patch - base)


def sample(frame, x, y):
    return cv2.remap(frame, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def nominal(front, right, left):
    # The pusher is north of the table in right and clear of the left edge
    # in left. Keep the unobscured goal and lower right from front.
    out = blend(front, right, [(111, 36), (212, 37), (219, 123), (126, 131)])
    out = blend(out, left, [(30, 135), (86, 102), (129, 117), (101, 168), (50, 161)])

    # Extrapolate only the corner behind the fixed base. Register crossings
    # of the printed check pattern, then sample four columns across in the
    # same row so the replacement follows both perspective and cloth grain.
    grid = np.float32([(0, 0), (9, 0), (0, 2), (9, 2), (3, 5), (9, 5), (4, 6), (9, 6)])
    px = np.float32(
        [
            (67, 123),
            (198, 111),
            (57, 142),
            (198, 131),
            (92, 174),
            (200, 165),
            (106, 188),
            (200, 177),
        ]
    )
    h, _ = cv2.findHomography(grid, px)
    warp = h @ np.array([[1, 0, 4], [0, 1, 0], [0, 0, 1]]) @ np.linalg.inv(h)
    uv = cv2.perspectiveTransform(np.dstack((X, Y)), warp)
    fabric = sample(out, uv[:, :, 0], uv[:, :, 1])
    out = blend(
        out,
        fabric,
        [(0, 119), (49, 119), (77, 160), (124, 187), (129, 218), (144, 251), (0, 251)],
    )
    # Extend an unobstructed strip of the dark curtain past the arm mount.
    curtain = sample(front, 185 + np.abs((X % 70) - 35), Y * 0.23)
    return blend(
        out,
        curtain,
        [(0, 0), (214, 0), (214, 33), (165, 52), (17, 134), (104, 251), (0, 251)],
        0.8,
    )


def easy(front, right):
    # Use right for the back wall, chair, and RH end of the cloth. The
    # overlap between these frames is to the right of the goal outline.
    out = blend(
        front,
        right,
        [
            (278, 0),
            (447, 0),
            (447, 251),
            (393, 251),
            (354, 193),
            (294, 143),
            (300, 95),
            (289, 43),
        ],
    )
    # The end of the whiteboard and plain wall are permanently hidden by
    # the base. Extend the visible wall parallel to the marker ledge.
    sx = 149 + np.abs(X % 68 - 34)
    sy = Y + (X - sx) * 0.255
    wall = sample(front, sx, sy)
    preserve = np.clip(np.minimum(X - 118, 183 - X) / 8, 0, 1)
    wall += preserve[:, :, None] * (front - wall)
    # Borrow texture for large uninterrupted stretches above and below
    # the ledge, with a gentle peripheral falloff matching this camera.
    height = Y + 0.255 * X - 110
    rng = np.random.default_rng(1076)
    for y, weight in [(44, (-height - 13) / 6), (100, (height - 16) / 8)]:
        # Resample measured RGB variation without repeating any writing.
        patch = front[y : y + 12, 137:178].reshape(-1, 3)
        texture = patch[rng.integers(len(patch), size=X.shape)]
        texture = cv2.GaussianBlur(texture, (3, 3), 0.8)
        wall += np.clip(weight, 0, 1)[:, :, None] * (texture - wall)
    wall *= (1 - 0.08 * ((X - 215) / 215) ** 2)[:, :, None]
    out = blend(
        out,
        wall,
        [(0, 0), (287, 0), (286, 43), (255, 93), (100, 146), (117, 251), (0, 251)],
        5.5,
    )
    return blend(
        out, wall, [(0, 0), (245, 0), (237, 67), (103, 147), (119, 251), (0, 251)], 1.0
    )


def medium(front, right):
    # The complementary gripper passes to the left of the green toy.
    return blend(front, right, [(299, 0), (447, 0), (447, 126), (290, 101)])


def hard(front, right):
    # Match exposure so both parts of the mallet retain its texture.
    return blend(front, right, [(303, 0), (447, 0), (447, 125), (301, 120)])


VIEWS = {
    "nominal": ("assets/nominal.npz", (749, 80, 92), nominal),
    "easy": ("assets/easy_aug_right.npz", (1076, 800), easy),
    "medium": ("assets/medium.npz", (128, 256), medium),
}

# Preserve the three light phases and the same physical reset in all three.
HARD_PHASES = {"hard0": (332, 1624), "hard": (149, 598), "hard2": (154, 1301)}


def write_plate(out, name, merge, layers):
    if layers.shape[1:] != (252, 448, 3):
        raise ValueError(f"unexpected camera bank dimensions for {name}")
    rgb = np.clip(merge(*layers.astype(np.float32)).round(), 0, 255).astype(np.uint8)
    target = out / f"{name}.png"
    if not cv2.imwrite(str(target), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not write {target}")
    print(target)


def build(root, out):
    out.mkdir(parents=True, exist_ok=True)
    goals = {}
    for name, (path, frames, merge) in VIEWS.items():
        with np.load(root / path, allow_pickle=False) as bank:
            goals[name] = bank["goal"][frames[0]].tolist()
            write_plate(out, name, merge, bank["rgb"][list(frames)])
    with np.load(root / "december/assets/hard.npz", allow_pickle=False) as bank:
        goals["hard"] = bank["goal"][HARD_PHASES["hard"][0]].tolist()
        rgb = bank["rgb"]
        for name, frames in HARD_PHASES.items():
            write_plate(out, name, hard, rgb[list(frames)])
    (out / "goals.json").write_text(json.dumps(goals, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    build(args.root, args.out or args.root / "mesh/assets")
