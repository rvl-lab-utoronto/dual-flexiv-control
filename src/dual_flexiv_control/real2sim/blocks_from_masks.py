"""Where each block of a picture is, from a mask for each block and the depth.

Depth alone does not say where one block ends and the next begins, and in a heap that is what goes
wrong. Given which pixels are whose, every block can be placed by itself: it has to cover its own
pixels, and to show nowhere else. Where another block is seen it may be behind it, never in front.

The masks are SAM 3's (``scripts/block_masks.py``).
"""

from __future__ import annotations

import numpy as np

from . import blocks_from_depth as single
from . import start_layout
from .blocks_from_depth import STRIDE, turned
from .start_layout import OVERLAP, Layout, _box, _pose

FRONT_M = .005      # a box this much nearer than what is seen there would have hidden it
DEPTH = .5          # what a pixel counts whose depth is start_layout.WRONG_M or more off, against one that is not covered
SMALLEST = 40       # pixels of the worked picture a mask needs
INSIDE_MM = 10.     # blocks standing this far in one another, all together: the masks are not one for each block
SAME = .6           # masks sharing this much of the smaller one are of one block
RIVALS = 8          # how many unlike poses are kept for a block until they are all chosen together


def labels(masks, scores, shape) -> list:
    """The masks as pixels of the worked picture, each pixel only the surest one's, without repeats."""
    import cv2

    taken = np.zeros(shape, dtype=bool)
    out: list = []
    for index in np.argsort(scores)[::-1]:
        mask = np.asarray(masks[index], dtype=bool)[::STRIDE, ::STRIDE]
        if mask.sum() < SMALLEST or any((mask & other).sum() > SAME * min(mask.sum(), other.sum()) for other in out):
            continue
        mask = cv2.morphologyEx((mask & ~taken).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        if mask.sum() >= SMALLEST:
            out.append(mask)
            taken |= mask
    return out


class Masked:
    """The picture as each block's own mask sees it."""

    def __init__(self, layout: Layout, masks: list, ignore=None):
        self.layout, self.view, self.masks = layout, layout.view, list(masks)
        self.hidden = (np.zeros(self.view.depth.shape, dtype=bool) if ignore is None
                       else np.asarray(ignore, dtype=bool)[::STRIDE, ::STRIDE])
        self.known = np.isfinite(self.view.depth)
        self.depth = np.nan_to_num(self.view.depth, nan=0.)
        self.any = np.any(self.masks, axis=0) if self.masks else np.zeros_like(self.hidden)
        self.rivals: list = []      # for each mask the poses that explain it

    def cost(self, box, mask, total=None) -> float:
        """Pixels of the mask the box leaves out, pixels it shows in that are not the mask's, and how far off
        its depth is on those that are."""
        shown = self.view.cast(*box)
        total = float(mask.sum()) if total is None else total
        if shown is None:
            return total + 1e4
        part, depth = shown
        on = np.isfinite(depth)
        mine, known = mask[part], self.known[part]
        both = on & mine
        out = total - float(both.sum())
        out += float((on & ~self.any[part] & ~self.hidden[part]).sum())
        out += float((on & ~mine & self.any[part] & known & (depth < self.depth[part] - FRONT_M)).sum())
        apart = np.abs(depth[both & known] - self.depth[part][both & known])
        return out + DEPTH * float(np.minimum(apart, start_layout.WRONG_M).sum() / start_layout.WRONG_M)

    def refine(self, box, mask, others=(), evaluations: int = 250, near: float = .5):
        from scipy.optimize import minimize

        centre, R = box
        total = float(mask.sum())

        def moved(x):
            return centre + .003 * x[:3], R @ single._twist(.03 * x[3:])

        def cost(x):
            at = moved(x)
            return self.cost(at, mask, total) + OVERLAP * 1000 * self.layout.overlap(at, others) + near * float(x @ x)

        still = cost(np.zeros(6))
        best = minimize(cost, np.zeros(6), method="Powell", options={"maxfev": evaluations, "xtol": 1e-2, "ftol": 1e-4})
        return (moved(best.x), float(best.fun)) if best.fun < still else (box, still)

    def poses(self, mask, proposed=()) -> list:
        """The unlike poses that explain one mask, best first: ``(cost, box)``."""
        view, rng = self.view, np.random.default_rng(0)
        pool = [box for face in single.faces(view, mask & self.known, smallest=SMALLEST) for box in single.proposals(view, face)]
        pool += list(proposed)
        pixels = np.argwhere(mask)
        for row, column in pixels[rng.integers(len(pixels), size=900)]:
            up = (2, 2, 1, 0)[rng.integers(4)]
            side = {2: 1, 1: 2, 0: 1}[up]
            long = 3 - up - side
            depth = view.depth[row, column]
            point = (view.o + view.rays[row, column] * depth if np.isfinite(depth)
                     else view.o + view.rays[row, column] * (view.size[up] - view.o[2]) / view.rays[row, column][2])
            yaw, turn = rng.uniform(0, 2 * np.pi), np.zeros((3, 3))
            turn[:, long], turn[:, side], turn[:, up] = ([np.cos(yaw), np.sin(yaw), 0.], [-np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.])
            if np.linalg.det(turn) < 0:
                turn[:, up] *= -1
            # The pixel is somewhere on the top or on a side; the block lies on the table or on others.
            at = point - turn[:, long] * rng.uniform(-.5, .5) * view.size[long] - turn[:, side] * rng.uniform(-.5, .5) * view.size[side]
            low = view.size[up] / 2
            at[2] = low if rng.random() < .6 else max(low, point[2] - rng.uniform(-.5, .5) * view.size[up])
            pool.append((at, turn))
        costs = np.array([self.cost(box, mask) for box in pool])
        found: list = []
        tried = 0
        for index in np.argsort(costs)[:300]:
            box = pool[index]
            if any(np.linalg.norm(box[0] - other[0]) < .012 and alike(box, other) for _, other in found):
                continue
            box, cost = self.refine(box, mask, evaluations=200)
            tried += 1
            if not any(np.linalg.norm(box[0] - other[0]) < .006 and alike(box, other, 5.) for _, other in found):
                found.append((cost, box))
            if tried == 24:
                break
        return sorted(found, key=lambda one: one[0])[:RIVALS]


def alike(a, b, degrees: float = 12.) -> bool:
    return turned(_pose(a), _pose(b)) < np.radians(degrees)


def join(seen: Masked, found: list, count: int) -> list:
    """One block seen on both sides of another can have two masks: put together the pairs one box explains."""
    masks = list(seen.masks)
    while len(masks) > 1:
        best = None
        for a in range(len(masks)):
            for b in range(a):
                both = masks[a] | masks[b]
                small = min(masks[a].sum(), masks[b].sum())
                for cost, box in (*found[a][:4], *found[b][:4]):
                    if seen.cost(box, both) > cost + 1.2 * small:
                        continue
                    box, now = seen.refine(box, both)
                    apart = found[a][0][0] + found[b][0][0]
                    extra = now - apart
                    if extra < .15 * small and (best is None or extra < best[0]):
                        best = extra, a, b, both
        if best is None or (len(masks) <= count and best[0] > 0.):
            break
        _, a, b, both = best
        masks[b], found[b] = both, seen.poses(both, [box for _, box in found[a] + found[b]])
        del masks[a], found[a]
    seen.masks = masks
    return found


def choose(seen: Masked, found: list) -> list:
    """One pose for every mask such that no block stands in another."""
    price = lambda a, b: OVERLAP * 1000 * seen.layout.overlap(a, [b])     # noqa: E731
    picked = [0] * len(found)
    clash = {}

    def cost(index, option):
        out = found[index][option][0]
        for other, choice in enumerate(picked):
            if other != index:
                key = (index, option, other, choice)
                if key not in clash:
                    clash[key] = price(found[index][option][1], found[other][choice][1])
                out += min(400., clash[key])
        return out

    for _ in range(10):
        before = list(picked)
        for index in range(len(found)):
            picked[index] = min(range(len(found[index])), key=lambda option: cost(index, option))
        if picked == before:
            break
    return [found[index][option][1] for index, option in enumerate(picked)]


def fit(layout: Layout, masks: list, count: int, *, proposed=(), ignore=None) -> Masked:
    """Give ``layout`` one box for each mask (at most ``count``, the largest). Returns the masks as used,
    in the boxes' order."""
    seen = Masked(layout, masks, ignore)
    found = join(seen, [seen.poses(mask, proposed) for mask in seen.masks], count)
    order = np.argsort([-mask.sum() for mask in seen.masks])[:count]
    seen.masks, seen.rivals = [seen.masks[index] for index in order], [found[index] for index in order]
    layout.boxes = choose(seen, seen.rivals)
    for evaluations in (200, 200, 300):
        refine_all(layout, seen, evaluations)
    return seen


def believable(layout: Layout) -> bool:
    """Whether the masks can have been one for each block. Where blocks lie flush in a slab SAM 3 may cut
    it across them, and boxes that cover such pieces stand in one another."""
    return 1000 * sum(layout.overlap(box, layout.boxes[:index]) for index, box in enumerate(layout.boxes)) < INSIDE_MM


def refine_all(layout: Layout, seen: Masked, evaluations: int) -> None:
    for index, mask in enumerate(seen.masks):
        layout.boxes[index], _ = seen.refine(layout.boxes[index], mask, layout.others(index), evaluations)


def apart(layout: Layout, seen: Masked) -> float:
    """How far the layout is from the masks, in wrong pixels. Boxes past the masks' own are those nobody saw."""
    out = sum(seen.cost(box, mask) for box, mask in zip(layout.boxes, seen.masks))
    for index, box in enumerate(layout.boxes):
        out += OVERLAP * 1000 * layout.overlap(box, layout.boxes[:index])
        if index >= len(seen.masks) and (shown := layout.view.cast(*box)) is not None:
            part, depth = shown
            on = np.isfinite(depth) & ~seen.hidden[part]
            out += float((on & (~seen.any[part] | (depth < seen.depth[part] - FRONT_M) & seen.known[part])).sum())
    return out


def settle(layout: Layout, seen: Masked, drop, rounds: int = 5) -> dict:
    """Make the layout one that rests: let it settle in the simulator (``drop``), put every block back to its
    own pixels from where it came to lie, and so on. A block that falls was in a pose that only looks
    right, so its other poses are tried. Leaves the settled layout nearest the masks."""
    def rested(boxes):
        put = [_pose(box) for box in boxes]
        after = drop(put)
        moved = [float(np.linalg.norm(np.subtract(a[:3], b[:3]))) for a, b in zip(put, after)]
        layout.boxes = [_box(pose) for pose in after]
        return apart(layout, seen), list(layout.boxes), moved

    held = list(layout.boxes)
    best = rested(held)
    from_ = held, best
    for _ in range(rounds):
        held, (_, after, moved) = from_
        fell = [index for index, far in enumerate(moved) if far > start_layout.FELL_M and index < len(seen.masks)]
        layout.boxes = [held[index] if moved[index] > start_layout.FELL_M else box for index, box in enumerate(after)]
        refine_all(layout, seen, 150)
        tries = [list(layout.boxes)]
        for index in sorted(fell, key=lambda one: -moved[one])[:2]:
            for cost, box in seen.rivals[index][:6]:
                if cost < seen.rivals[index][0][0] + 80. and not (alike(box, held[index]) and np.linalg.norm(box[0] - held[index][0]) < .012):
                    tries.append([*tries[0][:index], box, *tries[0][index + 1:]])
        now = min(((boxes, rested(boxes)) for boxes in tries), key=lambda one: one[1][0])
        from_ = now
        if now[1][0] < best[0]:
            best = now[1]
    off, layout.boxes, moved = best
    return {"apart_px": round(off), "moved_mm": round(1000 * max(moved, default=0.), 1)}
