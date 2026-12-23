"""Where the blocks are in one depth picture of the table, whatever way up they lie.

A block is a box of known size, so what the camera sees of one is up to three flat faces. The
picture is cut into flat faces (:func:`faces`), every face proposes the boxes it could be a face of
(:func:`proposals`), and boxes are taken one at a time, each the one that accounts for the most of
the picture not yet accounted for (:func:`reconstruct`). A box accounts for a pixel when the depth
it would be seen at there is the depth the camera measured. It is held against the same picture in
two more ways: it may not stand where the camera saw something further away through it, and it may
not stand inside the table or inside a box already taken. Each box taken is then moved to where it
fits the picture best (:func:`_refine`).

This places blocks that lean on each other in a heap, blocks cut by the picture's edge and blocks
partly behind others. Blocks lying flush against each other with their faces level show the depth
one face larger than any block has: the same camera's colour picture shows the gaps between them as
thin dark lines (:func:`seams`), which cut such a face into each block's own, and where a reading
is given of where the blocks were thought to be (``expected``), a block the picture still shows
there is taken from there first. What one picture cannot say stays unsaid: a block wholly behind
others is not placed, and without seams or an earlier reading which way flush blocks run is a
guess. The report says how much of the wood in the picture the boxes account for, and for each box
how much of it was seen and how well it fits.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from . import fidelity

# The picture is worked on at every STRIDE-th pixel: a millimetre a pixel at the table, which the
# camera's own depth error is no finer than.
STRIDE = 2
ABOVE_M = .004       # what stands this far above the table is not the table
AGREE_M = .004       # a box accounts for a pixel when its depth there is within this of the measured one
THROUGH_M = .006     # the camera saw through a box where it measured this much further than the box's face
SMALLEST = 200       # pixels (of the worked picture) a box must newly account for to be taken
TABLE_M = .005       # how far into the table a proposed box may reach (the table's own level is a fit)
INSIDE = .06         # the share of a box that may lie inside boxes already taken
SEAM_M = .008        # a seam this far in from a box's edges runs across its face, not along an edge
SEAM_WIDE_M = .003   # a seam's line is about this wide in the picture: this near an edge it is on the edge
SEAM = 60            # what one pixel of such a seam counts against a box, in pixels accounted for


def rotation(quat) -> np.ndarray:
    w, x, y, z = quat
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quaternion(R) -> list:
    """``w x y z`` of a rotation matrix."""
    t = np.trace(R)
    if t > 0:
        s = 2 * np.sqrt(1 + t)
        q = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(max(1e-12, 1 + R[i, i] - R[j, j] - R[k, k]))
        q = [0., 0., 0., 0.]
        q[0], q[1 + i] = (R[k, j] - R[j, k]) / s, s / 4
        q[1 + j], q[1 + k] = (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    q = np.array(q) / np.linalg.norm(q)
    return [float(v) for v in (q if q[0] >= 0 else -q)]


def _twist(vector) -> np.ndarray:
    """The rotation a rotation vector stands for."""
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = np.asarray(vector) / angle
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def turned(first, second) -> float:
    """The angle between two block poses, in radians. A block looks the same turned half round any of its axes."""
    A, B = rotation(first[3:7]), rotation(second[3:7])
    best = np.pi
    for flip in (np.diag([1., 1., 1.]), np.diag([1., -1., -1.]), np.diag([-1., 1., -1.]), np.diag([-1., -1., 1.])):
        best = min(best, float(np.arccos(np.clip((np.trace(A.T @ B @ flip) - 1) / 2, -1, 1))))
    return best


def seams(colour, depth) -> np.ndarray:
    """The thin dark straight lines in a colour picture that the depth picture runs smoothly across.

    Where two blocks lie flush against each other the depth shows one face, and the gap between
    them shows only as such a line. A line at a step in the depth is an edge the depth shows
    already, or the shadow along one; a short one is print on the wood."""
    import cv2

    grey = cv2.cvtColor(np.ascontiguousarray(colour), cv2.COLOR_RGB2GRAY)
    dark = cv2.morphologyEx(grey, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    lines = cv2.HoughLinesP((dark > 22).astype(np.uint8) * 255, 1, np.pi / 180, threshold=25,
                            minLineLength=45, maxLineGap=3)
    found = np.zeros(grey.shape, dtype=np.uint8)
    for x1, y1, x2, y2 in (np.asarray(lines).reshape(-1, 4) if lines is not None else []):
        cv2.line(found, (int(x1), int(y1)), (int(x2), int(y2)), 1, 4)
    depth = np.asarray(depth, dtype=np.float32)
    known = np.isfinite(depth) & (depth > 0)
    filled = np.where(known, depth, 0.)
    step = ~known
    for axis in (0, 1):
        step |= np.abs(np.roll(filled, 3, axis) - np.roll(filled, -3, axis)) > .008
    step = cv2.dilate(step.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    return found.astype(bool) & ~step


class View:
    """One depth picture, as points over the table, with the camera's rays to hold a box against it."""

    def __init__(self, parameters: dict, depth, ignore=None, colour=None, stride: int = STRIDE):
        import cv2

        self.seams = None
        if colour is not None:
            lines = seams(colour, depth).astype(np.uint8)
            self.seams = cv2.dilate(lines, np.ones((stride, stride), np.uint8))[::stride, ::stride].astype(bool)
        depth = np.asarray(depth, dtype=float)[::stride, ::stride]
        self.depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
        K = np.array(parameters["K"], dtype=float)
        self.f, self.c = K[[0, 1], [0, 1]] / stride, K[:2, 2] / stride
        camera = fidelity.camera_on_table(parameters)
        self.R, self.o = camera[:3, :3], camera[:3, 3].copy()
        v, u = np.indices(self.depth.shape)
        rays = np.stack([(u - self.c[0]) / self.f[0], (v - self.c[1]) / self.f[1], np.ones(self.depth.shape)], -1)
        self.rays = rays @ self.R.T                       # where a pixel's point goes for each metre of depth
        seen = np.isfinite(self.depth)
        points = self.o + self.rays * np.nan_to_num(self.depth, nan=1.)[..., None]
        near = seen & (np.abs(points[..., 2]) < .01)
        self.level = float(np.median(points[..., 2][near])) if near.any() else 0.
        self.o[2] -= self.level                           # heights are above the table as this picture shows it
        self.points = points - [0., 0., self.level]
        half = np.array(parameters["table"]["size"][:2], dtype=float) / 2
        self.wood = seen & (self.points[..., 2] > ABOVE_M) & (np.abs(self.points[..., :2]) < half).all(-1)
        if ignore is not None:
            self.wood &= ~np.asarray(ignore, dtype=bool)[::stride, ::stride]
            self.depth = np.where(np.asarray(ignore, dtype=bool)[::stride, ::stride], np.nan, self.depth)
        self.size = np.array([float(v) for v in parameters["block_size_m"]])

    def cast(self, centre, R, pad: int = 0):
        """The depth a box would be seen at, over the part of the picture it could show in.

        Returns the part as two slices and the depths there (inf where the box does not show), or
        None when the box is out of the picture.
        """
        half = self.size / 2
        corners = centre + (np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * half) @ R.T
        seen = (corners - self.o) @ self.R
        if (seen[:, 2] < .05).any():
            return None
        pixel = seen[:, :2] / seen[:, 2:] * self.f + self.c
        low = np.maximum(np.floor(pixel.min(0)).astype(int) - pad, 0)
        high = np.minimum(np.ceil(pixel.max(0)).astype(int) + 1 + pad, self.depth.shape[::-1])
        if (high <= low).any():
            return None
        part = (slice(low[1], high[1]), slice(low[0], high[0]))
        along = self.rays[part] @ R
        along = np.where(np.abs(along) < 1e-12, 1e-12, along)
        start = (self.o - centre) @ R
        first, second = (-half - start) / along, (half - start) / along
        enter, leave = np.minimum(first, second).max(-1), np.maximum(first, second).min(-1)
        return part, np.where((enter <= leave) & (enter > 0), enter, np.inf)

    def outside(self, points, centre, R) -> np.ndarray:
        """How far each point is outside a box (negative: that deep inside)."""
        local = np.abs((points - centre) @ R) - self.size / 2
        return np.linalg.norm(np.maximum(local, 0.), axis=-1) + np.minimum(local.max(-1), 0.)


def _corners(flatland: np.ndarray, rim: float) -> list:
    """The square corners of a flat patch's outline: each the corner and the two directions its
    sides leave it in, in the patch's own two coordinates. ``rim`` is how far short of its true edge
    the patch is seen."""
    import cv2

    cell, pad = .001, 12
    low = flatland.min(0)
    at = np.rint((flatland - low) / cell).astype(int) + pad
    mask = np.zeros(at.max(0)[::-1] + pad + 1, dtype=np.uint8)
    mask[at[:, 1], at[:, 0]] = 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))   # far pixels lie millimetres apart
    outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not outlines:
        return []
    outline = cv2.approxPolyDP(max(outlines, key=cv2.contourArea), 4., True)[:, 0].astype(float)
    corners = []
    for i, vertex in enumerate(outline):
        back, on = outline[i - 1] - vertex, outline[(i + 1) % len(outline)] - vertex
        lengths = np.linalg.norm(back), np.linalg.norm(on)
        if min(lengths) < 18.:
            continue
        back, on = back / lengths[0], on / lengths[1]
        if abs(back @ on) > np.sin(np.radians(20.)):
            continue
        inward = np.rint(vertex + 6. * (back + on)).astype(int)
        if not (0 <= inward[1] < mask.shape[0] and 0 <= inward[0] < mask.shape[1] and mask[inward[1], inward[0]]):
            continue            # a notch, where something else's corner covers this patch
        first = on if lengths[1] >= lengths[0] else back
        other = back if lengths[1] >= lengths[0] else on
        second = other - (other @ first) * first
        second /= np.linalg.norm(second)
        corner = (vertex - pad) * cell + low - (first + second) * rim / 2
        corners.append((corner, first, second))
    return corners


def faces(view: View, within=None, smallest: int = 150) -> list:
    """The flat faces of the wood in the picture (of the part of it ``within``): each a centre, a
    normal toward the camera, two axes along its sides, how long it is seen to be along each, and
    the square corners of its outline."""
    import cv2

    if not view.wood.any():
        return []
    # The camera's depth is rough from pixel to pixel (it is stored to the millimetre, and at the far
    # side of the table the camera looks along the faces): normals are taken from the depth smoothed
    # over what is within a few millimetres of each pixel, so not across an edge.
    far = float(view.depth[view.wood].max()) + .05          # nothing past the wood matters, and it must not be averaged in
    smooth = cv2.bilateralFilter(np.minimum(np.nan_to_num(view.depth, nan=far), far).astype(np.float32), 7, .004, 3.)
    P, k = view.o + view.rays * smooth[..., None].astype(float), 2
    ok = view.wood.copy()
    across = np.full(P.shape, np.nan)
    down = np.full(P.shape, np.nan)
    across[:, k:-k] = P[:, 2 * k:] - P[:, :-2 * k]
    down[k:-k] = P[2 * k:] - P[:-2 * k]
    for shift in ((0, k), (0, -k), (k, 0), (-k, 0)):
        ok &= np.roll(view.wood, shift, axis=(0, 1))
    normal = np.cross(down, across)
    length = np.linalg.norm(normal, axis=-1)
    ok &= np.isfinite(length) & (length > 0)
    normal = np.where(ok[..., None], normal / np.where(ok, length, 1.)[..., None], 0.)
    normal *= np.where((normal * (view.o - P)).sum(-1) < 0, -1., 1.)[..., None]
    rng = np.random.default_rng(0)
    if within is not None:
        ok &= within
    if view.seams is not None:
        ok &= ~view.seams
    left, found = ok.copy(), []
    close, wide = np.cos(np.radians(7.)), np.cos(np.radians(12.))
    for _ in range(80):
        where = np.argwhere(left)
        if len(where) < smallest:
            break
        # The plane most of what is left lies in: the direction most normals point, then the level
        # most of those pixels are at.
        n, p = normal[left], P[left]
        some = n[rng.choice(len(n), size=min(len(n), 4000), replace=False)]
        votes = (some[rng.choice(len(some), size=min(len(some), 80), replace=False)] @ some.T > close)
        towards = some[votes[int(votes.sum(1).argmax())]].mean(0)
        towards /= np.linalg.norm(towards)
        facing = n @ towards > wide
        level = p[facing] @ towards
        bins = np.floor(level / .001).astype(int)
        counts = np.bincount(bins - bins.min())
        heap = np.convolve(counts, np.ones(4), mode="same")
        at = (int(heap.argmax()) + bins.min()) * .001
        flat = np.zeros(len(n), dtype=bool)
        flat[facing] = np.abs(level - at) < .003
        mask = np.zeros(left.shape, dtype=np.uint8)
        mask[where[flat, 0], where[flat, 1]] = 1
        left[where[flat, 0], where[flat, 1]] = False        # whatever becomes of them, they are not looked at again
        count, labels = cv2.connectedComponents(mask, connectivity=8)
        for label in range(1, count):
            pixels = np.argwhere(labels == label)
            if len(pixels) < smallest:
                continue
            q = view.points[pixels[:, 0], pixels[:, 1]]
            centre = q.mean(0)
            direction = np.linalg.svd(q - centre, full_matrices=False)[2][2]
            direction *= 1. if direction @ (view.o - centre) > 0 else -1.
            first = np.cross(direction, [0., 0., 1.] if abs(direction[2]) < .9 else [1., 0., 0.])
            first /= np.linalg.norm(first)
            second = np.cross(direction, first)
            flatland = np.stack([(q - centre) @ first, (q - centre) @ second], -1).astype(np.float32)
            corners = cv2.boxPoints(cv2.minAreaRect(flatland * 1000.)) / 1000.
            middle = corners.mean(0)
            sides = [corners[1] - corners[0], corners[2] - corners[1]]
            # A pixel needs its neighbours on the same face to have a normal, so a face is seen
            # short of its edges by that many pixels at each end.
            rim = 2 * k * float(np.linalg.norm(centre - view.o)) / float(view.f[0])
            if min(np.linalg.norm(side) for side in sides) + rim < .5 * view.size.min():
                continue        # a sliver: an edge the depth has rounded off, not a face
            axes = [(side[0] * first + side[1] * second) / max(1e-9, np.linalg.norm(side)) for side in sides]
            found.append({"centre": centre + middle[0] * first + middle[1] * second, "normal": direction,
                          "axes": axes, "seen": [float(np.linalg.norm(side)) + rim for side in sides],
                          "corners": [(centre + corner[0] * first + corner[1] * second,
                                       a[0] * first + a[1] * second, b[0] * first + b[1] * second)
                                      for corner, a, b in _corners(flatland, rim)],
                          "pixels": pixels})
    return found


def _places(seen: float, size: float, slack: float = .006):
    """Where along one side of a face a box of ``size`` could sit, as its centre's offset from the
    face's. None when the face is longer than the box: then it is more than one block's face."""
    spare = (size - seen) / 2
    if abs(spare) < slack / 2:
        return [0.]
    if spare < 0:
        return None
    return [-spare, 0., spare]      # the face is cut short: it goes on past either end, or both


def proposals(view: View, face: dict) -> list:
    """The boxes a face could be a face of, as centre and rotation each.

    A face as long and wide as it is seen is one box's face, or part of one that goes on where
    something hides it. Blocks that lie flush show as one face larger than any block has: there each
    square corner of the outline is a corner of some block, lying one way or the other.
    """
    boxes = []

    def propose(axes, order, centre):
        R = np.zeros((3, 3))
        R[:, order[0]], R[:, order[1]], R[:, order[2]] = axes[0], axes[1], face["normal"]
        if np.linalg.det(R) < 0:
            R[:, order[2]] *= -1
        if centre[2] - (np.abs(R[2]) * view.size / 2).sum() >= -TABLE_M:
            boxes.append((centre, R))

    for order in permutations(range(3)):                  # which of the block's sizes runs along each axis
        along = [view.size[order[0]], view.size[order[1]], view.size[order[2]]]
        deep = face["normal"] * along[2] / 2
        firsts, seconds = _places(face["seen"][0], along[0]), _places(face["seen"][1], along[1])
        for first in firsts or []:
            for second in seconds or []:
                propose(face["axes"], order,
                        face["centre"] + first * face["axes"][0] + second * face["axes"][1] - deep)
        for corner, a, b in face["corners"]:
            propose((a, b), order, corner + a * along[0] / 2 + b * along[1] / 2 - deep)
    return boxes


def _inside(view: View, centre, R, taken) -> float:
    """The share of a box (its core, a few millimetres in from each face) that lies inside boxes already taken."""
    if not taken:
        return 0.
    grid = np.stack(np.meshgrid(*(np.linspace(-1, 1, n) for n in (9, 5, 3)), indexing="ij"), -1).reshape(-1, 3)
    core = centre + (grid * (view.size / 2 - .004)) @ R.T
    within = np.zeros(len(core), dtype=bool)
    for other, turn in taken:
        within |= view.outside(core, other, turn) < -.002
    return float(within.mean())


def _weigh(view: View, box, shown, free) -> tuple:
    """What a box seen at depths ``shown`` accounts for, where the camera saw through it, how much
    of the free wood it accounts for, and what counts against it: the pixels seen through it, and
    the seams that run across its faces (a seam is where two blocks meet, so along a box's edge)."""
    part, depth = shown
    measured = view.depth[part]
    both = np.isfinite(depth) & np.isfinite(measured)
    off = np.where(both, depth - measured, 0.)
    agree = both & (np.abs(off) < AGREE_M)
    through = both & (off < -THROUGH_M)
    against = float(through.sum())
    if view.seams is not None:
        crossed = agree & view.seams[part]
        if crossed.any():
            centre, R = box
            inset = np.sort(view.size / 2 - np.abs((view.points[part][crossed] - centre) @ R), axis=-1)[:, 1]
            against += SEAM * float(np.clip((inset - SEAM_WIDE_M) / SEAM_M, 0., 1.).sum())
    return agree, through, int((agree & free[part]).sum()), against


def _refine(view: View, centre, R, free, evaluations: int = 500):
    """Move a box to where it fits the picture best, starting from a proposal."""
    from scipy.optimize import minimize

    shown = view.cast(centre, R, pad=8)
    if shown is None:
        return centre, R
    part = shown[0]
    # The wood this box is to account for: what lies at its faces as proposed. Counting a
    # neighbour's would let a box slide over onto a block lying flush against it at no cost.
    loose = free[part] & view.wood[part] & (np.abs(view.outside(view.points[part], centre, R)) < AGREE_M)
    measured, rays = view.depth[part], view.rays[part]
    known = np.isfinite(measured)
    half = view.size / 2
    seam = view.seams[part] & view.wood[part] if view.seams is not None else None
    wanted = int(loose.sum())

    def cost(x):
        at, turn = centre + .002 * x[:3], R @ _twist(.02 * x[3:])
        along = rays @ turn
        along = np.where(np.abs(along) < 1e-12, 1e-12, along)
        start = (view.o - at) @ turn
        first, second = (-half - start) / along, (half - start) / along
        enter, leave = np.minimum(first, second).max(-1), np.maximum(first, second).min(-1)
        hit = (enter <= leave) & (enter > 0)
        off = np.where(hit & known, enter - measured, 0.)
        # In front of what was measured costs what it is off by. Behind it costs the same up to the
        # depth error and then less and less: far behind is a box hidden by something, which is no fault.
        behind = np.where(off < AGREE_M, off, np.maximum(0., AGREE_M * (1.5 - .5 * off / AGREE_M)))
        price = np.where(off < 0, np.minimum(-off, .015), behind)
        across = 0.
        if seam is not None:
            crossed = seam & hit & (np.abs(off) < AGREE_M)
            if crossed.any():       # a seam lies along a box's edge: one further in costs as much as that many loose pixels
                inset = np.sort(half - np.abs(start + enter[crossed][:, None] * along[crossed]), axis=-1)[:, 1]
                across = SEAM * AGREE_M * float(np.clip((inset - SEAM_WIDE_M) / SEAM_M, 0., 1.).sum())
        # Where the picture leaves a direction open (a block flush between two others can slide
        # along them unseen) the box stays where it was proposed: a pull that weak costs a direction
        # the picture does settle a few hundredths of a millimetre.
        stay = .005 * float(x @ x) * AGREE_M * wanted
        return float(price.sum() + across + stay + AGREE_M * (loose & ~hit).sum()
                     + 10. * max(0., -TABLE_M - (at[2] - (np.abs(turn[2]) * half).sum())) * loose.size)

    # A proposal is within a couple of centimetres and a few degrees, or it is not this block.
    best = minimize(cost, np.zeros(6), method="Powell", options={"maxfev": evaluations, "xtol": 5e-3, "ftol": 1e-5})
    x = best.x if best.fun < cost(np.zeros(6)) and np.abs(best.x).max() < 12. else np.zeros(6)
    return centre + .002 * x[:3], R @ _twist(.02 * x[3:])


def reconstruct(parameters: dict, depth, *, ignore=None, colour=None, count: int | None = None,
                expected=None) -> tuple[list, dict]:
    """The blocks one depth picture shows, as ``x y z`` and ``w x y z`` each on the tabletop, and a report.

    ``ignore`` marks the pixels of what is neither table nor block (an arm). ``colour`` is the same
    camera's colour picture, which shows where blocks lying flush meet. ``count`` is how many
    blocks there are, when that is known: no more are placed. ``expected`` is where blocks were
    thought to be (an earlier look, a simulation): each one the picture still shows there is taken
    first, from there, which also settles what one picture leaves open (which way blocks lying flush
    run). The report's ``each`` says for every block which expected one it is (``was``), or None.
    """
    import cv2

    view = View(parameters, depth, ignore, colour)
    free = view.wood.copy()                                # the wood no box accounts for yet
    taken, rows = [], []

    def take(centre, R, was=None, least=SMALLEST) -> bool:
        if _inside(view, centre, R, taken) > INSIDE:
            return False
        centre, R = _refine(view, centre, R, free)
        shown = view.cast(centre, R)
        if shown is None or _inside(view, centre, R, taken) > INSIDE:
            return False
        agree, through, gain, _ = _weigh(view, (centre, R), shown, free)
        if gain < least or gain <= through.sum():
            return False
        taken.append((centre, R))
        part, cast = shown
        # Its own pixels, and the rounded rim the camera's depth leaves around them.
        near = view.wood[part] & (np.abs(view.outside(view.points[part], centre, R)) < .005)
        free[part] &= ~(agree | near)
        off = (cast - view.depth[part])[agree]
        rows.append({"was": was, "seen_pixels": int(agree.sum()), "seen_through_pixels": int(through.sum()),
                     "fit_mm": round(1000 * float(np.sqrt(np.mean(off ** 2))), 2) if len(off) else None,
                     "share_seen": round(float(agree.sum() / max(1, np.isfinite(cast).sum())), 2)})
        return True

    hidden = []
    for number, block in enumerate(expected or []):
        centre, R = np.array(block[:3], dtype=float), rotation(block[3:7])
        shown = view.cast(centre, R)
        if shown is None:
            hidden.append(number)
            continue
        part, cast = shown
        measured = view.depth[part]
        both = np.isfinite(cast) & np.isfinite(measured)
        open_to_view = both & (cast - measured < AGREE_M)       # not behind something nearer
        agree = both & (np.abs(cast - measured) < AGREE_M)
        if open_to_view.sum() < SMALLEST:
            hidden.append(number)
        elif agree.sum() >= .8 * open_to_view.sum():
            take(centre, R, was=number)
    for _ in range(4):          # a block's neighbours taken, what is left of a flush face is its own
        before = len(taken)
        candidates = [box for face in faces(view, free) for box in proposals(view, face)]
        shows = [view.cast(centre, R) for centre, R in candidates]
        alive = [shown is not None for shown in shows]
        while (count is None or len(taken) < count) and any(alive):
            best, best_score = None, -np.inf
            for index, shown in enumerate(shows):
                if not alive[index]:
                    continue
                agree, through, gain, against = _weigh(view, candidates[index], shown, free)
                if gain < SMALLEST or gain <= through.sum():
                    alive[index] = False                   # the free wood only shrinks: it will never do
                    continue
                # A seam across a face only puts a box behind the others: a shadow's edge is such a
                # line too, and the box under it is still the best account of what is there.
                score = gain - against
                if score > best_score:
                    best, best_score = index, score
            if best is None:
                break
            alive[best] = False
            take(*candidates[best])
        if len(taken) == before or (count is not None and len(taken) >= count):
            break
    blocks = [[*(float(v) for v in centre), *quaternion(R)] for centre, R in taken]
    # What is left once thin slivers (rims, the depth's rounded edges) are rubbed out is wood no box explains.
    left = cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    pixel = float(np.nanmedian(view.depth[view.wood])) ** 2 / float(view.f[0] * view.f[1]) if view.wood.any() else 0.
    report = {"table_level_mm": round(1000 * view.level, 1), "blocks": len(blocks), "each": rows,
              "expected_hidden": hidden,
              "wood_accounted_for": round(1. - float(left.sum()) / max(1, int(view.wood.sum())), 3),
              # Roughly: the picture's area left over, as so many broad faces seen square on.
              "wood_not_placed_blocks": round(float(left.sum()) * pixel / float(view.size[0] * view.size[1]), 2)}
    return blocks, report


def picture(parameters: dict, depth, blocks, stride: int = STRIDE) -> np.ndarray:
    """The depth picture with the boxes' outlines drawn on it, to look at."""
    import cv2

    view = View(parameters, depth, stride=stride)
    grey = np.nan_to_num((view.depth - np.nanmin(view.depth)) / max(1e-6, np.nanmax(view.depth) - np.nanmin(view.depth)))
    image = cv2.applyColorMap((255 * (1 - np.clip(grey * 3, 0, 1))).astype(np.uint8), cv2.COLORMAP_BONE)
    image[~np.isfinite(view.depth)] = 0
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
    left = view.wood.copy()
    for block in blocks:
        left &= np.abs(view.outside(view.points, np.array(block[:3]), rotation(block[3:7]))) > .005
    image[left] = (40, 40, 235)                             # wood no box accounts for
    for number, block in enumerate(blocks):
        R, centre = rotation(block[3:7]), np.array(block[:3])
        corners = centre + (np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * view.size / 2) @ R.T
        seen = (corners - view.o) @ view.R
        pixel = (seen[:, :2] / seen[:, 2:] * view.f + view.c).astype(int)
        colour = tuple(int(v) for v in cv2.applyColorMap(np.uint8([[number * 28 % 256]]), cv2.COLORMAP_HSV)[0, 0])
        for a, b in edges:
            cv2.line(image, tuple(pixel[a]), tuple(pixel[b]), colour, 1, cv2.LINE_AA)
    return image
