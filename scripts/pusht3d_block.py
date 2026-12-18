"""Rectify the T cap and sample its walls from a nominal training frame."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))

from dual_flexiv_control.real2sim.pusht import geometry, render
from dual_flexiv_control.real2sim.pusht.closed_loop import camera

# The first frame has both broad walls visible and the pusher well clear.
SOURCE = "frames/nominal_high_right_7fe273b13dfdb278/external-0.npz"


def cap(rgb, pose, plane):
    """Sample a 1 mm grid, increasing local x by column and y by row."""
    outline = render.OUTLINE
    lo, hi = outline.min(axis=0), outline.max(axis=0)
    width, height = np.rint((hi - lo) * 1000).astype(int) + 1
    yy, xx = np.indices((height, width))
    local = lo + np.stack((xx, yy), axis=-1) * 0.001
    xy = render.world(pose, local.reshape(-1, 2)) - camera.ORIGIN
    uv = geometry.project(plane, xy).reshape(local.shape).astype(np.float32)
    inside = np.zeros((height, width), np.uint8)
    cv2.fillPoly(inside, [np.rint((outline - lo) * 1000).astype(np.int32)], 1)
    inside = inside.astype(bool)

    # Normalize bilinear interpolation by the turquoise weight so the
    # gingham background and yellow sidewalls cannot bleed onto the cap.
    r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
    mask = ((np.minimum(g, b) - r > 80) & (g > 135)).astype(np.float32)
    weight = cv2.remap(mask, uv, None, cv2.INTER_LINEAR)
    raw = cv2.remap(rgb * mask[..., None], uv, None, cv2.INTER_LINEAR)
    seen = inside & (weight > 0.1)
    coverage = seen.sum() / inside.sum()
    distance, nearest = distance_transform_edt(~seen, return_indices=True)
    max_gap = distance[inside].max()
    if coverage < 0.95 or max_gap > 5:
        raise ValueError(
            f"Unreliable cap registration ({coverage:.2%}, {max_gap:.2f} mm)"
        )
    # Pad edges for texture filtering. Keep separate masks for actual
    # observations and physical geometry, even outside the T silhouette.
    raw[seen] /= weight[seen, None]
    texture = np.rint(raw[tuple(nearest)]).clip(0, 255).astype(np.uint8)
    print(f"Cap coverage {coverage:.2%}, maximum edge fill {max_gap:.2f} mm")
    return {"top": texture, "bounds": np.r_[lo, hi], "seen": seen, "inside": inside}


def wall(rgb, top, bottom, i, j):
    """Median of the exposed interior of one projected, gold-colored wall."""
    mask = np.zeros(rgb.shape[:2], np.uint8)
    quad = np.array([top[i], top[j], bottom[j], bottom[i]])
    cv2.fillConvexPoly(mask, quad, 1)
    cv2.fillPoly(mask, [top], 0)
    interior = cv2.erode(mask, np.ones((3, 3), np.uint8))
    pixels = rgb[interior > 0].astype(float)
    r, g, b = pixels.T
    gold = pixels[(r > g) & (g - b > 20)]
    if len(gold) < 30:
        raise ValueError("Insufficient exposed sidewall")
    color = np.rint(np.median(gold, axis=0)).astype(np.uint8)
    print(f"Wall {i}–{j} from {len(gold)} pixels, RGB {color}")
    return color


def extract(root):
    with np.load(root / SOURCE) as data:
        if data["frame"][0] != 0:
            raise ValueError("Expected frame zero of the nominal training clip")
        rgb, pose = data["rgb"][0], data["pose"][0]
    planes = camera.planes("nominal")
    xy = render.world(pose) - camera.ORIGIN
    top, bottom = (camera.polygon(h, xy) for h in planes)
    asset = cap(rgb, pose, planes[0])
    asset.update(
        side=wall(rgb, top, bottom, 7, 0),
        side_shadow=wall(rgb, top, bottom, 2, 3),
        source=SOURCE,
        frame=0,
        pose=pose,
    )
    dest = root / "mesh/assets/block.npz"
    dest.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest, **asset)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=BASE / "outputs/real2sim/pusht/closed_loop/1fcac7ed9149d815",
    )
    print(extract(parser.parse_args().root))
