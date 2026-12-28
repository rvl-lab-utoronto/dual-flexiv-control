"""Where every block of a recorded rollout was at its start, as a layout that rests in the simulator.

``blocks_from_depth.reconstruct`` takes the blocks of one picture one at a time, so one block read
wrongly early spoils the ones after it, and what the picture does not show stays missing. A replay
that is left to itself never recovers from either. Here the whole start is read together, from more
than its first picture:

1. All the blocks are held against the start picture at once (:class:`Layout`): the picture they
   would give, against the one the camera took. Blocks are added, taken out again and replaced as
   long as that brings the two closer (:func:`fit`). Where the stereo camera has no depth (a strip
   along one side of its picture) the colour picture still says what is wood.
2. A block behind others shows once those are gone. Every pose a later look shows a block in is
   tried at the start too (:func:`later_poses`), and one the start picture cannot rule out, because
   something hides it there, was there all along (:func:`add_hidden`).
3. The real blocks were at rest. A block that falls in the simulator was held up by one nobody
   saw: one still missing is put under it, where the picture could not have shown it
   (:func:`add_supports`).
4. The layout is dropped into the simulator and left to settle, the settled one is moved to fit the
   picture again, and so on. Of the settled layouts the one nearest the picture is the start
   (:func:`settle`).

With a mask for each block (SAM 3's, ``blocks_from_masks``) the first step places every block by itself on
its own pixels, and the last one puts it back there. That needs no depth, tells flush blocks apart, and
is what a measurement does; step 1 as above is for when there are none, or none to believe.

How far two pictures are apart is counted in pixels of the worked picture that are wrong.
"""

from __future__ import annotations

import numpy as np

from . import blocks_from_depth as single
from . import fidelity
from .blocks_from_depth import STRIDE, View, quaternion, rotation, turned

WRONG_M = .012      # a pixel seen this far or further from the depth measured is wrong; nearer, partly
OVERLAP = 60.       # what a millimetre of one block inside another counts, in wrong pixels
OVERLAP_FREE_M = .001
SEAM = 40.          # what a pixel of a seam running across a block counts (see blocks_from_depth.SEAM)
MISSING = 100.      # what a block that is known to exist and was not placed counts
LEAST = 60.         # a block is placed when it puts at least this many pixels right
LATER_LOOKS = 20    # how many of the looks after the start are read for hidden blocks
SETTLE_S = 3.
SETTLE_ROUNDS = 4
FELL_M = .02        # a block that settles further than this from where it was read was read wrongly


def _box(pose):
    return np.array(pose[:3], dtype=float), rotation(pose[3:7])


def _pose(box) -> list:
    return [*(float(v) for v in box[0]), *quaternion(box[1])]


def wood_by_colour(view: View, colour) -> np.ndarray | None:
    """Which pixels look like wood, learnt from the part of the same picture where the depth says what is
    a block and what is table. None when the picture has too little of either."""
    pixels = np.asarray(colour)[::STRIDE, ::STRIDE].astype(float)
    features = np.stack([pixels.mean(-1), pixels[..., 0] - pixels[..., 2]], -1)
    table = np.isfinite(view.depth) & (np.abs(view.points[..., 2]) < single.ABOVE_M)
    if view.wood.sum() < 500 or table.sum() < 500:
        return None
    wood, bare = features[view.wood], features[table]
    direction = np.linalg.solve(np.cov(wood.T) + np.cov(bare.T) + 1e-6 * np.eye(2), wood.mean(0) - bare.mean(0))
    a, b = wood @ direction, bare @ direction
    cut = (np.median(a) * b.std() + np.median(b) * a.std()) / max(1e-9, a.std() + b.std())
    return features @ direction > cut


def not_wood(parameters: dict, depth, colour) -> np.ndarray:
    """The pixels of what stands on the table and does not look like wood (an arm, a hand), with a rim."""
    import cv2

    none = np.zeros(np.shape(depth), dtype=bool)
    if colour is None:
        return none
    view = View(parameters, depth, None, colour)
    looks = wood_by_colour(view, colour)
    if looks is None:
        return none
    looks = cv2.morphologyEx(looks.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
    other = cv2.morphologyEx((view.wood & ~looks).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if other.sum() < 400:       # print on a block, a shadow
        return none
    other = np.kron(cv2.dilate(other, np.ones((7, 7), np.uint8)), np.ones((STRIDE, STRIDE), np.uint8))
    return other[:none.shape[0], :none.shape[1]].astype(bool)


class Layout:
    """Blocks held against one picture all at once. ``boxes`` are ``(centre, rotation)`` each."""

    def __init__(self, parameters: dict, depth, *, ignore=None, colour=None):
        self.view = view = View(parameters, depth, ignore, colour)
        half = np.array(parameters["table"]["size"][:2], dtype=float) / 2
        down = np.where(np.abs(view.rays[..., 2]) < 1e-9, -1e-9, view.rays[..., 2])
        reach = -view.o[2] / down
        on_table = (reach > 0) & (np.abs((view.o + view.rays * reach[..., None])[..., :2]) < half).all(-1)
        self.known = np.isfinite(view.depth)
        # What is seen where no block is: the table, and past its edge whatever was measured there.
        beyond = self.known & ~view.wood & (np.abs(view.points[..., 2]) > single.ABOVE_M)
        self.bare = np.where(beyond, view.depth, np.where(on_table, reach, np.inf))
        self.looks = None if colour is None else wood_by_colour(view, colour)
        ignored = (np.zeros(view.depth.shape, dtype=bool) if ignore is None
                   else np.asarray(ignore, dtype=bool)[::STRIDE, ::STRIDE])
        # No depth there, so all that can be asked is whether wood is seen. Only in the rows the table is
        # seen in: the table's own calibrated size goes on past its real far edge.
        rows = (self.known & (np.abs(view.points[..., 2]) < single.ABOVE_M)).sum(1) > 50
        self.blind = ~self.known & on_table & ~ignored & rows[:, None] & (self.looks is not None)
        # The wood blocks are to account for: what stands on the table and has wood's colour. The depth is
        # rough near the table's far edge and shows heights there that nothing has.
        self.wood = view.wood
        if self.looks is not None:
            import cv2

            self.wood = view.wood & cv2.dilate(self.looks.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        self.boxes: list = []

    def wrong(self, seen, part=(slice(None), slice(None))) -> np.ndarray:
        """How wrong each pixel is, 0 to 1, if what is seen in it were ``seen`` metres away."""
        known = self.known[part]
        apart = np.abs(np.where(np.isfinite(seen), seen, 1e3) - np.where(known, self.view.depth[part], 0.))
        out = np.where(known, np.minimum(apart, WRONG_M) / WRONG_M, 0.)
        if self.looks is not None:      # colour alone says less than a depth does
            out = np.where(self.blind[part], .5 * ((seen < self.bare[part] - 1e-6) != self.looks[part]), out)
        return out

    def seen(self, without=()) -> np.ndarray:
        """The depth picture the layout gives, leaving out the boxes numbered ``without``."""
        picture = self.bare.copy()
        for index, box in enumerate(self.boxes):
            shown = None if index in without else self.view.cast(*box)
            if shown is not None:
                picture[shown[0]] = np.minimum(picture[shown[0]], shown[1])
        return picture

    def others(self, index: int) -> list:
        return self.boxes[:index] + self.boxes[index + 1:]

    def overlap(self, box, others) -> float:
        """How far a box reaches into others and into the table, in metres added up."""
        centre, R = box
        half = self.view.size / 2
        deep = max(0., -(centre[2] - (np.abs(R[2]) * half).sum()) - .002)
        for other, turn in others:
            gap = other - centre
            if gap @ gap > (2 * half) @ (2 * half):
                continue
            # Two boxes are apart when some face's or edge pair's direction separates them; the least
            # they overlap along any of these is how far one is inside the other.
            axes = np.vstack([R.T, turn.T, np.cross(R.T[:, None], turn.T[None]).reshape(-1, 3)])
            length = np.linalg.norm(axes, axis=1)
            axes = axes[length > 1e-3] / length[length > 1e-3][:, None]
            inside = (np.abs(axes @ R) @ half + np.abs(axes @ turn) @ half - np.abs(axes @ gap)).min()
            deep += max(0., inside - OVERLAP_FREE_M)
        return float(deep)

    def gained(self, box, picture, wrong) -> float:
        """How many pixels of wood adding a box puts right."""
        shown = self.view.cast(*box)
        if shown is None:
            return 0.
        part, depth = shown
        wood = self.wood[part] | (self.blind[part] & self.looks[part] if self.looks is not None else False)
        return float((wrong[part] - self.wrong(np.minimum(depth, picture[part]), part))[wood].sum())

    def seams(self, box, shown, picture) -> float:
        """The seams of the colour picture that run across a box's visible faces, as wrong pixels."""
        view = self.view
        if view.seams is None:
            return 0.
        part, depth = shown
        crossed = (view.seams[part] & (np.abs(depth - np.nan_to_num(view.depth[part], nan=-9.)) < single.AGREE_M)
                   & (depth <= picture[part]))
        if not crossed.any():
            return 0.
        points = view.o + view.rays[part][crossed] * depth[crossed][:, None]
        inset = np.sort(view.size / 2 - np.abs((points - box[0]) @ box[1]), axis=-1)[:, 1]
        return SEAM * float(np.clip((inset - single.SEAM_WIDE_M) / single.SEAM_M, 0., 1.).sum())

    def change(self, box, picture, wrong, others, shown=None, overlap: float = 1.) -> float:
        """What adding a box to a layout that gives ``picture`` does to the pixels that are wrong: fewer is
        negative. ``overlap`` is how much of the full price standing in another block costs."""
        shown = shown or self.view.cast(*box)
        if shown is None:
            return 1e6
        part, depth = shown
        out = float((self.wrong(np.minimum(depth, picture[part]), part) - wrong[part]).sum())
        out += self.seams(box, shown, picture)
        return out + (overlap * OVERLAP * 1000 * self.overlap(box, others) if overlap else 0.)

    def apart(self, count: int = 0) -> float:
        """How far the layout is from the picture, in wrong pixels."""
        out = float(self.wrong(self.seen()).sum()) + MISSING * max(0, count - len(self.boxes))
        for index, box in enumerate(self.boxes):
            out += OVERLAP * 1000 * self.overlap(box, self.boxes[:index])
            shown = self.view.cast(*box)
            if shown is not None and self.view.seams is not None:
                out += self.seams(box, shown, self.seen((index,)))
        return out

    def refine(self, box, picture, wrong, others, evaluations: int = 300, overlap: float = 1.):
        """Move a box to where it leaves the fewest pixels wrong, starting from a proposal."""
        from scipy.optimize import minimize

        centre, R = box

        def moved(x):
            return centre + .002 * x[:3], R @ single._twist(.02 * x[3:])

        def cost(x):        # a direction the picture leaves open keeps the box where it was proposed
            return self.change(moved(x), picture, wrong, others, overlap=overlap) + .5 * float(x @ x)

        still = cost(np.zeros(6))
        best = minimize(cost, np.zeros(6), method="Powell", options={"maxfev": evaluations, "xtol": 1e-2, "ftol": 1e-4})
        return (moved(best.x), float(best.fun)) if best.fun < still else (box, still)

    def refine_all(self, evaluations: int) -> None:
        for index in range(len(self.boxes)):
            picture = self.seen((index,))
            self.boxes[index], _ = self.refine(self.boxes[index], picture, self.wrong(picture), self.others(index),
                                               evaluations)


def _lying(layout: Layout, picture, tries: int = 1500) -> list:
    """Boxes lying on the table over wood nothing accounts for, whether its depth shows or its colour alone."""
    import cv2

    view = layout.view
    seen = np.where(np.isfinite(picture), picture, 1e3)
    left = layout.wood & (np.abs(seen - np.nan_to_num(view.depth, nan=0.)) > single.THROUGH_M)
    if layout.looks is not None:
        left |= layout.blind & layout.looks & (picture >= layout.bare - 1e-6)
    left = cv2.morphologyEx(left.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    pixels = np.argwhere(left)
    if len(pixels) < LEAST:
        return []
    rng, found = np.random.default_rng(0), []
    for row, column in pixels[rng.integers(len(pixels), size=tries)]:
        up = (2, 2, 2, 1)[rng.integers(4)]                   # lying flat, or now and then on its side
        side, height = 3 - up, view.size[up] / 2
        ray, yaw = view.rays[row, column], rng.uniform(0, np.pi)
        point = view.o + ray * (height * rng.uniform(.6, 2.) - view.o[2]) / ray[2]
        R = np.zeros((3, 3))
        R[:, 0], R[:, side], R[:, up] = [np.cos(yaw), np.sin(yaw), 0.], [-np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]
        if np.linalg.det(R) < 0:
            R[:, up] *= -1
        centre = (point + R[:, 0] * rng.uniform(-.45, .45) * view.size[0]
                  + R[:, side] * rng.uniform(-.4, .4) * view.size[side])
        found.append((np.array([centre[0], centre[1], height]), R))
    return found


def _shown(layout: Layout, boxes) -> list:
    return [(box, shown) for box in boxes if (shown := layout.view.cast(*box)) is not None]


def _fill(layout: Layout, proposed: list, count: int, only: bool = False) -> None:
    """Add boxes one at a time, each the one that puts the most pixels right once moved to fit, up to
    ``count``. Besides ``proposed`` (boxes with how they show), the wood not yet accounted for
    proposes its own, unless ``only``."""
    view = layout.view

    def judge(pool):
        # A proposal is a few millimetres out, so standing in a neighbour does not yet count in full.
        return np.array([layout.change(box, picture, wrong, layout.boxes, shown, overlap=.3) for box, shown in pool])

    while len(layout.boxes) < count:
        picture = layout.seen()
        wrong = layout.wrong(picture)
        pool = list(proposed)
        if not only:
            seen = np.where(np.isfinite(picture), picture, 1e3)
            left = layout.wood & (np.abs(seen - np.nan_to_num(view.depth, nan=0.)) > single.AGREE_M)
            pool += _shown(layout, [box for face in single.faces(view, left) for box in single.proposals(view, face)])
        gains = judge(pool) if pool else np.zeros(0)
        if not only and (not len(gains) or gains.min() > -600):       # no face stands out: feel for it
            more = _shown(layout, _lying(layout, picture))
            if more:
                pool, gains = pool + more, np.concatenate([gains, judge(more)])
        tried, best = [], None
        for index in np.argsort(gains)[:200]:
            centre, R = pool[index][0]
            if any(np.linalg.norm(centre - other) < .012 and np.trace(R.T @ turn) > 2.8 for other, turn in tried):
                continue                                              # the same box again
            tried.append((centre, R))
            box, gain = layout.refine((centre, R), picture, wrong, layout.boxes, overlap=.4)
            if best is None or gain < best[1]:
                best = box, gain
            if len(tried) == 3:
                break
        if best is None or best[1] > -LEAST or layout.gained(best[0], picture, wrong) < LEAST:
            return
        layout.boxes.append(best[0])


def fit(layout: Layout, count: int, *, readings=(), later=(), rounds: int = 40) -> float:
    """Fill ``layout`` with the up to ``count`` blocks its picture shows. Returns how far it is from the picture.

    ``readings`` are whole layouts others read from the same picture and ``later`` poses blocks were
    seen in at other times: both propose boxes, and the search begins from each as well as from
    nothing. Then it takes out one or two boxes near what is still wrong, fills up again, and keeps
    what comes nearer the picture, until nothing does."""
    view = layout.view
    seen_later = _shown(layout, later)
    proposed = (_shown(layout, [box for face in single.faces(view, layout.wood) for box in single.proposals(view, face)])
                + seen_later + _shown(layout, [box for reading in readings for box in reading]))
    begun = []
    for start in ([], *([None] if seen_later else []), *readings):
        layout.boxes = list(start or [])
        if start is None:
            _fill(layout, seen_later, count, only=True)
        _fill(layout, proposed, count)
        layout.refine_all(150)
        begun.append((layout.apart(count), list(layout.boxes)))
    best, layout.boxes = min(begun, key=lambda one: one[0])
    tried = set()
    for _ in range(rounds):
        wrong, blame = layout.wrong(layout.seen()), []
        for index, box in enumerate(layout.boxes):
            around, shown = view.cast(*box, pad=12), view.cast(*box)
            blame.append(0. if shown is None else float(wrong[around[0]].sum())
                         + OVERLAP * 1000 * layout.overlap(box, layout.others(index))
                         + layout.seams(box, shown, layout.seen((index,))))
        worst = [int(index) for index in np.argsort(blame)[::-1]]
        outs = [(a,) for a in worst[:6]] + [(b, a) for at, a in enumerate(worst[:5]) for b in worst[:at]]
        for out in outs:
            if (out, round(best)) in tried:
                continue
            tried.add((out, round(best)))
            kept = list(layout.boxes)
            layout.boxes = [box for index, box in enumerate(kept) if index not in out]
            _fill(layout, proposed, count)
            now = layout.apart(count)
            if now < best + 150:            # nearly as near, before the others have moved to make room
                layout.refine_all(80)
                now = layout.apart(count)
            if now < best - 20:
                best = now
                break
            layout.boxes = kept
        else:
            break
    layout.refine_all(300)
    return layout.apart(count)


def later_poses(parameters: dict, looks, count: int) -> list:
    """The poses blocks are seen in at later looks: ``pose`` and in how many looks (``looks``), first seen at
    ``t``. What does not look like wood (an arm) is left out of each picture."""
    chosen = sorted({round(at) for at in np.linspace(0, len(looks) - 1, min(len(looks), LATER_LOOKS))}) if looks else []
    found: list = []
    for look in (looks[at] for at in chosen):
        depth, colour = look.picture()
        blocks, report = single.reconstruct(parameters, depth, ignore=not_wood(parameters, depth, colour), colour=colour, count=count)
        for block, row in zip(blocks, report["each"]):
            if row["fit_mm"] is None or row["fit_mm"] > 2.5 or row["seen_pixels"] < 2 * single.SMALLEST:
                continue
            known = next((one for one in found if np.linalg.norm(np.subtract(one["pose"][:3], block[:3])) < .008
                          and turned(one["pose"], block) < np.radians(6.)), None)
            if known is None:
                found.append({"pose": block, "looks": 1, "t": look.t})
            else:
                known["looks"] += 1
    return found


def add_hidden(layout: Layout, count: int, later: list) -> int:
    """Add the blocks later looks show where the picture could not have shown them: behind what is in it
    already, and not standing in it. Returns how many."""
    added = 0
    while len(layout.boxes) < count:
        picture = layout.seen()
        wrong, best = layout.wrong(picture), None
        for one in later:
            box = _box(one["pose"])
            shown = layout.view.cast(*box)
            if shown is None:
                continue
            on = np.isfinite(shown[1])
            hidden = float((shown[1] > picture[shown[0]] + .0005)[on].mean())
            against = layout.change(box, picture, wrong, layout.boxes, shown, overlap=0.)
            inside = 1000 * layout.overlap(box, layout.boxes)
            if hidden > .5 and against < 80. and inside < 12.:
                worth = 50. * one["looks"] - against - 20. * inside
                if best is None or worth > best[0]:
                    best = worth, box
        if best is None:
            break
        layout.boxes.append(layout.refine(best[1], picture, wrong, layout.boxes)[0])
        added += 1
    return added


def _supports(layout: Layout, block, tries: int = 1500, keep: int = 6) -> list:
    """Boxes lying on the table that would hold ``block`` (a box) up from below, where the picture could not
    have shown them: hidden behind what is there, or outside it. The few that fit best, unlike each other."""
    view, picture = layout.view, layout.seen()
    wrong, rng, found = layout.wrong(picture), np.random.default_rng(0), []
    centre, R = block
    for _ in range(tries):
        up = (2, 2, 1)[rng.integers(3)]
        side, yaw = 3 - up, rng.uniform(0, np.pi)
        turn = np.zeros((3, 3))
        turn[:, 0], turn[:, side], turn[:, up] = [np.cos(yaw), np.sin(yaw), 0.], [-np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]
        if np.linalg.det(turn) < 0:
            turn[:, up] *= -1
        # Somewhere under the block, itself held anywhere along its own length and width.
        under = centre + R @ (rng.uniform(-.5, .5, 3) * view.size)
        at = under[:2] - (turn[:, 0] * rng.uniform(-.45, .45) * view.size[0] + turn[:, side] * rng.uniform(-.45, .45) * view.size[side])[:2]
        box = (np.array([at[0], at[1], view.size[up] / 2]), turn)
        inside = 1000 * layout.overlap(box, layout.boxes)
        if inside > 4. or layout.overlap((box[0] + [0., 0., .004], turn), [block]) <= 0.:
            continue                    # stands in something, or does not reach the block
        shown = view.cast(*box)
        against = 0. if shown is None else layout.change(box, picture, wrong, layout.boxes, shown, overlap=0.)
        if against < 80.:
            # The nearer under its middle, the better it holds.
            found.append((against + 20. * inside + 1000. * float(np.linalg.norm(box[0][:2] - centre[:2])), box))
    chosen: list = []
    for _, box in sorted(found, key=lambda one: one[0]):
        if all(np.linalg.norm(box[0] - other) > .02 or np.trace(box[1].T @ turn) < 2.8 for other, turn in chosen):
            chosen.append(box)
        if len(chosen) == keep:
            break
    return chosen


def _fallen(layout: Layout, drop) -> tuple[list, list]:
    """Which boxes fall when the layout is left to itself, and where all of them end up."""
    put = [_pose(box) for box in layout.boxes]
    rested = drop(put)
    return [index for index, (a, b) in enumerate(zip(put, rested))
            if np.linalg.norm(np.subtract(a[:3], b[:3])) > FELL_M or turned(a, b) > np.radians(20.)], rested


def add_supports(layout: Layout, count: int, drop) -> int:
    """Blocks still missing, put under those that fall without them. Returns how many."""
    added = 0
    while len(layout.boxes) < count:
        fell, _ = _fallen(layout, drop)
        best = None
        for index in fell:
            for box in _supports(layout, layout.boxes[index]):
                layout.boxes.append(box)
                still, _ = _fallen(layout, drop)
                layout.boxes.pop()
                if len(still) < len(fell) and (best is None or len(still) < best[0]):
                    best = len(still), box
            if best is not None:
                break
        if best is None:
            break
        layout.boxes.append(best[1])
        added += 1
    return added


def settle(layout: Layout, count: int, drop, *, proposed=()) -> dict:
    """Make the layout one that rests: ``drop`` (poses in, poses once at rest out) lets it settle in the
    simulator, and what settled is fitted to the picture again. Leaves the settled layout nearest the
    picture. Returns how near it came and how far settling last moved any block (``moved_mm``)."""
    best = None
    pool = _shown(layout, proposed)
    for round_ in range(SETTLE_ROUNDS):
        put = [_pose(box) for box in layout.boxes]
        rested = drop(put)
        moved = [float(np.linalg.norm(np.subtract(a[:3], b[:3]))) for a, b in zip(put, rested)]
        layout.boxes = [_box(pose) for pose in rested]
        apart = layout.apart(count)
        if best is None or apart < best[0]:
            best = apart, list(layout.boxes), max(moved, default=0.)
        if round_ + 1 == SETTLE_ROUNDS:
            break
        fell = [index for index, far in enumerate(moved) if far > FELL_M]
        if fell:        # read wrongly, or something under it is not there: look again with the others at rest
            layout.boxes = [box for index, box in enumerate(layout.boxes) if index not in fell]
            _fill(layout, pool, count)
        layout.refine_all(120)
    apart, layout.boxes, moved = best
    return {"apart_px": round(apart), "moved_mm": round(1000 * moved, 1)}


def find(parameters: dict, interface: dict, trace, count: int, *, device: str = "cpu", physics: dict | None = None,
         log=None, masks=None) -> tuple[list, dict]:
    """Every block's place at the start of a recorded ``trace``, and a report.

    ``trace.looks`` are the recording's, the first one the start. A block that neither the start
    nor a later look places waits at a far corner of the table (``fidelity.parking``) and is missing
    from the simulation. ``masks`` (each block's own pixels in the start picture, and how sure each is)
    places every block by itself (``blocks_from_masks``). The simulator is asked where in the start picture the arms are, and what
    the layout does when it is left alone with the arms where they were."""
    from .table_backend import TableBackend

    start = trace.looks[0]
    depth, colour = start.picture()
    waiting = [fidelity.parking(parameters, index) for index in range(count)]
    world = fidelity.world_of(trace, physics)
    backend = TableBackend(interface, parameters, waiting, sides=trace.sides, rate_hz=trace.rate_hz, device=device,
                           log=log, **world)
    try:
        backend.serve({"op": "start"})
        arms = {side: [float(v) for v in trace.q[side][0]] for side in trace.sides}
        ignore = (fidelity._around(parameters, fidelity.simulated_look(parameters, backend, 0.).arm_pixels, depth)
                  | not_wood(parameters, depth, colour))

        def drop(poses):
            backend.place(poses + waiting[len(poses):])
            for _ in range(round(SETTLE_S * trace.rate_hz)):
                backend.step(arms, {}, {})
            return [list(block) for block in backend.blocks][:len(poses)]

        first, _ = single.reconstruct(parameters, depth, ignore=ignore, colour=colour, count=count)
        later = later_poses(parameters, trace.looks[1:], count)
        proposed = [_box(one["pose"]) for one in later]
        layout = Layout(parameters, depth, ignore=ignore, colour=colour)
        by_masks = False
        if masks is not None:
            from . import blocks_from_masks

            seen_by = blocks_from_masks.fit(layout, blocks_from_masks.labels(*masks, layout.view.depth.shape), count,
                                            proposed=[*proposed, *(_box(block) for block in first)], ignore=ignore)
            by_masks = blocks_from_masks.believable(layout)
        if not by_masks:
            fit(layout, count, readings=[[_box(block) for block in first]], later=proposed)
        hidden = add_hidden(layout, count, later)
        supports = add_supports(layout, count, drop)
        settled = (settle(layout, count, drop, proposed=proposed) if not by_masks
                   else blocks_from_masks.settle(layout, seen_by, drop))
    finally:
        backend.close()
    poses = [_pose(box) for box in layout.boxes]
    view, picture = layout.view, layout.seen()
    seen = np.where(np.isfinite(picture), picture, 1e3)
    wood = max(1, int(layout.wood.sum()))
    left = layout.wood & (np.abs(seen - np.nan_to_num(view.depth, nan=0.)) > .008)
    each = []
    for index, box in enumerate(layout.boxes):
        shown = view.cast(*box)
        on = None if shown is None else np.isfinite(shown[1])
        each.append({"share_seen": 0. if shown is None or not on.any() else
                     round(float((shown[1] <= picture[shown[0]] + .0005)[on].mean()), 2)})
    report = {"blocks": len(poses), "of": int(count), "from_later_looks": hidden, "as_supports": supports,
              "table_level_mm": round(1000 * view.level, 1), "wood_accounted_for": round(1. - float(left.sum()) / wood, 3),
              "by_masks": by_masks, "settled": settled, "each": each, "poses": [[round(v, 5) for v in pose] for pose in poses]}
    return poses + waiting[len(poses):], report
