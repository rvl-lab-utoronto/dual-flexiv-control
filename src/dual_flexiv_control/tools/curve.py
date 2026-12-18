"""Local, CPU-only reconstruction of one cable from registered depth and a mask."""

from operator import index

import numpy as np

from ..camera_geometry import back_project, transform_points
from .geometry import _cloud, _intrinsics, _length
from .kinematics import transform


def _skeleton(mask):
    """Zhang-Suen thinning on the foreground crop. Encode neighbours clockwise from north."""
    from scipy.ndimage import correlate

    rows, cols = np.nonzero(mask)
    if not len(rows):
        return np.empty((0, 2), dtype=int)
    top, left = rows.min(), cols.min()
    image = mask[top:rows.max() + 1, left:cols.max() + 1].astype(np.uint8)
    kernel = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]])
    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little")
    n, e, s, w = bits[:, ::2].T.astype(bool)
    degree = bits.sum(axis=1)
    transitions = (bits != np.roll(bits, 1, axis=1)).sum(axis=1)
    boundary = (degree >= 2) & (degree <= 6) & (transitions == 2)
    passes = (boundary & ~(e & s & (n | w)), boundary & ~(w & n & (s | e)))
    while True:
        changed = False
        for delete in passes:
            code = correlate(image, kernel, mode="constant")
            remove = delete[code] & (image != 0)
            if remove.any():
                image[remove] = 0
                changed = True
        if not changed:
            return np.argwhere(image) + [top, left]


def _chains(pixels):
    """Split the 8-connected skeleton at junctions, ignoring diagonal shortcuts."""
    lookup = {tuple(p): i for i, p in enumerate(pixels)}
    links = [[] for _ in pixels]
    for i, (r, c) in enumerate(pixels):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            j = lookup.get((r + dr, c + dc))
            if j is None or (dr and dc and ((r + dr, c) in lookup or (r, c + dc) in lookup)):
                continue
            links[i].append(j)
            links[j].append(i)
    visited = set()
    for start, neighbours in enumerate(links):
        if len(neighbours) == 2:
            continue
        for nxt in neighbours:
            if (start, nxt) in visited:
                continue
            path = [start, nxt]
            while len(links[path[-1]]) == 2:
                a, b = links[path[-1]]
                path.append(b if a == path[-2] else a)
            visited.add((path[-1], path[-2]))
            if len(path) >= 4:
                yield pixels[path]


def _trace(mask):
    """Join fragments through crossings and short gaps by tangent continuity."""
    from scipy.spatial import cKDTree

    paths = list(_chains(_skeleton(mask)))
    if not paths:
        return np.empty((0, 2), dtype=int)
    if len(paths) == 1:
        return paths[0]

    # Endpoint 2*i is the start of path i, 2*i+1 its end. Each can join once.
    ends = [p[::step] for p in paths for step in (1, -1)]
    tips = np.array([p[0] for p in ends])
    axes = np.array([p[0] - p[min(8, len(p) // 2)] for p in ends], dtype=float)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    candidates = []
    gap = min(80, 0.3 * np.hypot(*mask.shape))
    for i, j in cKDTree(tips).query_pairs(gap):
        if i // 2 == j // 2 or axes[i] @ axes[j] > -0.4:
            continue
        delta = tips[j] - tips[i]
        distance = np.linalg.norm(delta)
        if distance > 5 and min(axes[i] @ delta, -axes[j] @ delta) < 0.6 * distance:
            continue
        candidates.append((distance + 12 * (1 + axes[i] @ axes[j]), i, j))
    joins = {}
    for _, i, j in sorted(candidates):
        if i not in joins and j not in joins:
            joins[i], joins[j] = j, i

    best = max(paths, key=len)
    used = set()
    for start in range(len(ends)):
        if start in joins or start // 2 in used:
            continue
        pieces = []
        current = start
        while current is not None:
            used.add(current // 2)
            pieces.append(ends[current])
            current = joins.get(current ^ 1)
        chain = np.concatenate(pieces)
        if len(chain) > len(best):
            best = chain
    return best


def _curve_frame(mask, depth, intrinsics, camera_pose):
    mask = np.asarray(mask, dtype=bool)
    depth = np.asarray(depth, dtype=float)
    if mask.ndim != 2 or depth.shape != mask.shape:
        raise ValueError("mask and depth must be aligned (H,W) arrays")
    return mask, depth, _intrinsics(intrinsics), transform(camera_pose, "camera_pose")


def _axis(points, radius):
    """Depth measures the front surface. Move one radius away from the lens."""
    return points * (1 + radius / np.linalg.norm(points, axis=1, keepdims=True))


def _distances(points):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def _resample(points, nodes):
    distance = _distances(points)
    targets = np.linspace(0, distance[-1], nodes)
    return np.column_stack([np.interp(targets, distance, axis) for axis in points.T])


def _centerline(points, radius):
    return dict(points=points, arclength_m=float(_distances(points)[-1]),
                radius_m=float(radius), nodes=len(points), ordered=bool(len(points)))


class RobotCurve:
    """Fit and follow one open cable, rope or hose in a common 3D frame."""

    def fit_centerline(self, mask, depth, intrinsics, camera_pose, nodes=40, smooth=2.0):
        """Fit a cable from an HxW mask, aligned depth in metres, 3x3 K and 4x4 T_base_camera.

        Returns ordered XYZ points (nodes,3) in base metres, nodes, arclength_m,
        radius_m and ordered. The initial direction is arbitrary. Check ordered
        before indexing points. Gaps and crossings are resolved heuristically.
        smooth sets the spline's RMS tolerance in pixels, zero for interpolation.
        """
        from scipy.interpolate import splev, splprep

        mask, depth, K, pose = _curve_frame(mask, depth, intrinsics, camera_pose)
        nodes = index(nodes)
        if nodes < 3 or not np.isfinite(smooth) or smooth < 0:
            raise ValueError("need at least three nodes and finite nonnegative smooth")
        chain = _trace(mask)
        z = depth[tuple(chain.T)]
        valid = np.isfinite(z) & (z > 0)
        if valid.sum() < 4:
            return _centerline(np.empty((0, 3)), 0.)
        # Back-project in traversal order, including repeated visits to a crossing.
        pixels = np.column_stack((chain[valid, ::-1], np.ones(valid.sum())))
        points = np.linalg.solve(K, pixels.T).T * z[valid, None]
        points = points[np.r_[True, np.diff(_distances(points)) > 1e-9]]
        if len(points) < 4:
            return _centerline(np.empty((0, 3)), 0.)
        pixel = np.median(points[:, 2]) / np.sqrt(K[0, 0] * K[1, 1])
        spline, _ = splprep(points.T, s=len(points) * (smooth * pixel) ** 2)
        dense = np.array(splev(np.linspace(0, 1, max(len(points), nodes * 4)), spline)).T
        length = _distances(dense)[-1]
        if length < 1e-9:
            return _centerline(np.empty((0, 3)), 0.)
        radius = mask.sum() * pixel ** 2 / (2 * length)
        axis = _resample(_axis(dense, radius), nodes)
        return _centerline(transform_points(pose, axis), radius)

    def track_centerline(self, prior, mask, depth, intrinsics, camera_pose, radius=None):
        """Update a previous fit or (N,3) points using a new frame in the same base.

        Pass aligned mask and metric depth, K and the new 4x4 T_base_camera.
        radius in metres overrides the previous fit's estimate. Returns the fit
        fields plus tracked=True and visibility (per-node support from 0 to 1).
        Unseen points are predictions. With no support the previous points stay
        fixed. Fewer than three prior points trigger a fresh fit without visibility.
        """
        from scipy.spatial import cKDTree

        if isinstance(prior, dict):
            if radius is None:
                radius = prior.get("radius_m")
            prior = prior["points"]
        points = np.asarray(prior, dtype=float)
        if points.shape == (0,) or len(_cloud(points)) < 3:
            return self.fit_centerline(mask, depth, intrinsics, camera_pose)
        length = _distances(points)[-1]
        if length < 1e-9:
            raise ValueError("prior must have nonzero length")
        mask, depth, K, pose = _curve_frame(mask, depth, intrinsics, camera_pose)
        cloud, _ = back_project(depth, K, mask)
        if radius is None:
            z = np.median(cloud[:, 2]) if len(cloud) else 0.
            radius = mask.sum() * z ** 2 / (2 * length * K[0, 0] * K[1, 1])
        radius = _length(radius)
        visibility = np.zeros(len(points))
        if len(cloud) >= 4:
            tree = cKDTree(transform_points(pose, _axis(cloud, radius)))
            points, visibility = _follow(points, length, tree, radius)
        return dict(_centerline(points, radius), tracked=True, visibility=visibility)


def _follow(points, length, tree, radius):
    """Interpolate local motion along the cable, then enforce its original length."""
    from scipy.ndimage import gaussian_filter1d

    # Limit the neighbourhood so a large mask never needs a nodes x pixels matrix.
    for step in range(7):
        distances, neighbours = tree.query(points, k=min(96, tree.n))
        sigma = max(0.006, radius, 0.020 * 0.7 ** step)
        weights = np.exp(-0.5 * (distances / sigma) ** 2)
        support = weights.mean(axis=1)
        support[distances[:, 0] > 3 * sigma] = 0
        if step == 6 or not support.any():
            break
        target = np.einsum("ij,ijk->ik", weights, tree.data[neighbours])
        target /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        width = max(1., len(points) * 0.10)
        motion = gaussian_filter1d((target - points) * support[:, None], width, axis=0)
        mass = gaussian_filter1d(support, width)
        updated = points + 0.75 * motion / np.maximum(mass[:, None], 1e-6)
        updated = _resample(updated, len(points))
        span = _distances(updated)[-1]
        if span < 1e-9:
            break
        center = updated.mean(axis=0)
        points = center + (updated - center) * (length / span)
    return points, support
