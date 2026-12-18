"""Local geometry for DFC policies. No camera reads, motion or model servers."""

import math
from operator import index

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from .. import camera_geometry
from .kinematics import transform, vector


def _cloud(points, minimum=0):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < minimum or not np.isfinite(p).all():
        raise ValueError(f"expected finite (N,3) points with N >= {minimum}")
    return p


def _length(value, *, positive=False):
    value = float(value)
    if not np.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError("invalid length in metres")
    return value


def _unit(direction):
    v = vector(direction, 3, "direction")
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        raise ValueError("zero direction")
    return v / norm


def _orient(axis, hint):
    reference = _unit(hint) if hint is not None else np.eye(3)[np.argmax(abs(axis))]
    return -axis if axis @ reference < 0 else axis


def _frame(center, z, x=None):
    z = _unit(z)
    if x is None:
        x = np.eye(3)[np.argmin(abs(z))]
    y = _unit(np.cross(z, x))
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((np.cross(y, z), y, z))
    pose[:3, 3] = vector(center, 3, "center")
    return pose


def _box_data(obb):
    pose = transform(obb["pose"])
    size = vector(obb["size"], 3, "size")
    if np.any(size < 0) or not np.allclose(pose[:3, 2], [0, 0, 1], atol=1e-6):
        raise ValueError("expected an upright box with nonnegative full sizes")
    return pose, size


def _intrinsics(K):
    K = np.asarray(K, dtype=float)
    if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
            or K[1, 0] != 0 or not np.allclose(K[2], [0, 0, 1])):
        raise ValueError("expected a pinhole 3x3 K with positive focal lengths")
    return K


def _partition(p, limit):
    """Bisect the widest remaining group until the budget is reached."""
    groups = [p]
    widths = [np.ptp(p, axis=0)]
    while len(groups) < limit:
        i, axis = np.unravel_index(np.argmax(widths), (len(groups), 3))
        if widths[i][axis] < 1e-12:
            break
        group = groups.pop(i)
        widths.pop(i)
        mid = len(group) // 2
        order = np.argpartition(group[:, axis], mid)
        for part in (group[order[:mid]], group[order[mid:]]):
            groups.append(part)
            widths.append(np.ptp(part, axis=0))
    return groups


class RobotGeometry:
    """Local depth, feature fitting, grasp and placement proposals in inspect and run.

    Use metres, (N,3) NumPy clouds and 4x4 parent-from-child poses in one
    common frame. Upright boxes use +Z up. Grasp TCP +X closes, +Z approaches.
    Proposals have no reachability, contact or collision guarantees.
    """

    def __init__(self, robot=None):
        self._robot = robot

    def depth_to_point_cloud(self, depth, intrinsics, *, mask=None, stride=1):
        """Return camera XYZ for positive finite depth pixels in row order. Depth is in metres."""
        if index(stride) < 1:
            raise ValueError("stride must be positive")
        return camera_geometry.back_project(depth, _intrinsics(intrinsics), mask, stride=stride)[0]

    def transform_points(self, points, transform_matrix):
        """Apply a 4x4 destination-from-source pose to an (N,3) array."""
        return camera_geometry.transform_points(transform(transform_matrix), _cloud(points))

    def mask_to_world_points(self, mask, depth, intrinsics, camera_pose):
        """Back-project masked pixels. Use K and T_base_camera from robot.camera_model for base XYZ."""
        return self.transform_points(self.depth_to_point_cloud(depth, intrinsics, mask=mask), camera_pose)

    def pixel_to_world_point(self, pixel_x, pixel_y, depth, intrinsics, camera_pose):
        """Back-project the nearest pixel (column, row). Reject missing depth or out-of-image pixels."""
        depth = np.asarray(depth)
        h, w = depth.shape
        x, y = round(pixel_x), round(pixel_y)
        if not (0 <= x < w and 0 <= y < h and 0 <= pixel_x < w and 0 <= pixel_y < h):
            raise ValueError("pixel outside image")
        z = _length(depth[y, x], positive=True)
        ray = np.linalg.solve(_intrinsics(intrinsics), [x, y, 1])
        return self.transform_points([z * ray], camera_pose)[0]

    def fit_linear_feature(self, points, axis_hint=None, trim_fraction=0.05):
        """Fit a shaft or edge. Returns center, axis, endpoint_min/max, length, linearity
        (dominant variance share), inlier_count and pose (+Z along axis). The hint
        points toward endpoint_max. Trimming affects only the endpoint quantiles.
        """
        p = _cloud(points, 8)
        if not 0 <= trim_fraction < 0.5:
            raise ValueError("trim_fraction must be in [0, 0.5)")
        center = np.median(p, axis=0)
        delta = p - center
        values, axes = np.linalg.eigh(delta.T @ delta)
        if values[-1] <= 1e-18:
            raise ValueError("coincident points do not define a line")
        axis = _orient(axes[:, -1], axis_hint)
        low, high = np.quantile(delta @ axis, [trim_fraction, 1 - trim_fraction])
        return dict(center=center, axis=axis, endpoint_min=center + low * axis,
                    endpoint_max=center + high * axis, length=float(high - low),
                    pose=_frame(center, axis), linearity=float(values[-1] / values.sum()),
                    inlier_count=len(p))

    def fit_planar_feature(self, points, normal_hint=None, trim_fraction=0.0, fit_circle_center=False):
        """Fit a face or rim. Returns pose (+Z normal), center, normal, planarity,
        radius (median), radius_inner/outer (5/95 percentiles) and inlier_count.
        Trim the largest plane residuals before refitting. Set fit_circle_center
        for a partially visible circular rim. The hint chooses the normal sign.
        """
        p = _cloud(points, 8)
        if not 0 <= trim_fraction < 0.5:
            raise ValueError("trim_fraction must be in [0, 0.5)")
        if trim_fraction:
            offsets = p - p.mean(axis=0)
            normal = np.linalg.eigh(offsets.T @ offsets)[1][:, 0]
            residuals = abs(offsets @ normal)
            p = p[residuals <= np.quantile(residuals, 1 - trim_fraction)]
        center = p.mean(axis=0)
        offsets = p - center
        values, axes = np.linalg.eigh(offsets.T @ offsets)
        if values[1] <= max(1e-18, values[2] * 1e-12):
            raise ValueError("collinear points do not define a plane")
        normal = _orient(axes[:, 0], normal_hint)
        pose = _frame(center, normal, _orient(axes[:, 2], None))
        xy = offsets @ pose[:3, :2]
        if fit_circle_center:
            # In-plane circle equation: 2 p.c + (r² - c.c) = p.p
            solution, _, rank, _ = np.linalg.lstsq(
                np.column_stack((2 * xy, np.ones(len(p)))), (xy * xy).sum(axis=1), rcond=None)
            if rank < 3:
                raise ValueError("rim does not determine a circle")
            center += pose[:3, :2] @ solution[:2]
            pose[:3, 3] = center
            xy -= solution[:2]
        inner, radius, outer = np.quantile(np.linalg.norm(xy, axis=1), [.05, .5, .95])
        return dict(center=center, normal=normal, pose=pose, radius=float(radius),
                    radius_inner=float(inner), radius_outer=float(outer), inlier_count=len(p),
                    planarity=float(np.clip(1 - values[0] / values[1], 0, 1)))

    def filter_noise(self, points, eps=0.005, min_samples=10):
        """Keep all DBSCAN core and border points in input order, including small
        disconnected objects. Return (0,3) if all are noise. eps is in metres.
        """
        p = _cloud(points)
        eps = _length(eps, positive=True)
        if index(min_samples) < 1:
            raise ValueError("min_samples must be positive")
        if len(p) < min_samples:
            return p[:0]
        counts = cKDTree(p).query_ball_point(p, eps, return_length=True)
        core = p[counts >= min_samples]
        if not len(core):
            return p[:0]
        return p[cKDTree(core).query(p)[0] <= eps]

    def exclude_robot_points(self, points, *, side=None, q=None, distance_threshold=0.08,
                             robot_spheres=()):
        """Exclude points within distance_threshold of Rizon link segments (side
        and optional capture-time q, in that arm's base), and/or explicit (N,4)
        spheres [x,y,z,radius] in cloud coordinates. Approximate, excludes no
        gripper or camera unless supplied. For perception only.
        """
        p = _cloud(points)
        if side is None and (q is not None or not len(robot_spheres)):
            raise ValueError("supply an arm side for FK or explicit robot_spheres")
        if side is not None:
            if self._robot is None:
                raise ValueError("use robot.geometry for arm FK")
            kin = self._robot.kinematics
            poses = kin.model.link_poses(kin._q(side, q))
            origins = [pose[:3, 3] for pose in poses.values()]
            radius = _length(distance_threshold)
            for a, b in zip(origins, origins[1:]):
                segment = b - a
                t = np.clip((p - a) @ segment / max(segment @ segment, 1e-18), 0, 1)
                p = p[np.linalg.norm(p - a - t[:, None] * segment, axis=1) > radius]
        for sphere in robot_spheres:
            s = vector(sphere, 4, "sphere")
            p = p[np.linalg.norm(p - s[:3], axis=1) > _length(s[3])]
        return p

    def compute_obb(self, points):
        """Minimum-area upright XY rectangle and observed Z range. Returns
        {pose, size} with full lengths, +X long, +Y short. A single face can
        have zero thickness. Supply known thickness before planning with it.
        """
        p = _cloud(points, 3)
        xy = p[:, :2]
        if np.linalg.matrix_rank(xy - xy.mean(axis=0), tol=1e-10) < 2:
            raise ValueError("an upright box requires a 2D footprint")
        hull = xy[ConvexHull(xy).vertices]
        edges = np.roll(hull, -1, axis=0) - hull
        best_area = math.inf
        for x, y in edges / np.linalg.norm(edges, axis=1)[:, None]:
            axes = np.array([[x, -y], [y, x]])
            lengths = np.ptp(hull @ axes, axis=0)
            area = lengths.prod()
            if area < best_area:
                best_area = area
                long_axis = axes[:, np.argmax(lengths)]
        pose = _frame([0, 0, 0], [0, 0, 1], _orient(np.r_[long_axis, 0], None))
        local = p @ pose[:3, :3]
        low, high = local.min(axis=0), local.max(axis=0)
        pose[:3, 3] = pose[:3, :3] @ ((low + high) / 2)
        return {"pose": pose, "size": high - low}

    def filter_and_compute_obb(self, points, eps=0.005, min_samples=10):
        """DBSCAN-filter then fit an upright {pose, size} box. Raises on insufficient support."""
        return self.compute_obb(self.filter_noise(points, eps, min_samples))

    def top_down_grasp_from_obb(self, obb, z_offset=None):
        """Return a TCP pose closing across the short side. Default depth is the box
        center. An explicit z_offset is relative to the top face (negative goes in).
        """
        pose, size = _box_data(obb)
        if z_offset is not None:
            pose[2, 3] += size[2] / 2 + z_offset
        return _frame(pose[:3, 3], [0, 0, -1], pose[:3, 1])

    def top_down_grasp_candidates(self, obb, z_offset=None, *, max_opening=None):
        """Return TCP poses at eight yaws and up to three heights, short-axis
        pair first. Flat boxes also get tilted approaches. Optionally reject
        jaw spans above max_opening. Check IK and clearance before use.
        """
        box, size = _box_data(obb)
        primary = self.top_down_grasp_from_obb(obb, z_offset)
        if max_opening is not None:
            max_opening = _length(max_opening, positive=True)
        heights = [primary[2, 3]]
        if size[2] > 1e-9:
            heights.extend(box[2, 3] + size[2] * np.array([.2, .35]))
        poses = []
        for i in (0, 4, 2, 6, 1, 5, 3, 7):
            angle = i * math.pi / 4
            closing = math.cos(angle) * box[:3, 1] + math.sin(angle) * box[:3, 0]
            span = abs(closing @ box[:3, :3]) @ size
            if max_opening is not None and span > max_opening + 1e-10:
                continue
            for height in dict.fromkeys(heights):
                pose = primary.copy()
                pose[2, 3] = height
                poses.append(_frame(pose[:3, 3], [0, 0, -1], closing))
            if size[2] < size[1] / 2 and i in (0, 4):
                for sign in (-1, 1):
                    approach = primary[:3, 2] + sign * 0.5 * box[:3, 0]
                    poses.append(_frame(primary[:3, 3], approach, closing))
        # Preserve the canonical pair before the alternate heights.
        poses.sort(key=lambda p: (p[2, 3] != primary[2, 3], p[2, 2]))
        return poses

    def select_top_down_grasp(self, grasp_poses, gripper_position=None):
        """Choose the most downward TCP +Z among feasible poses. Tie-break by XYZ travel."""
        current = None if gripper_position is None else vector(gripper_position, 3, "gripper position")

        def rank(pose):
            return pose[2, 2], 0 if current is None else self.pose_distance(pose[:3, 3], current)

        return min((transform(p) for p in grasp_poses), key=rank)

    def front_grasp_from_obb(self, obb, approach_offset=0.08, approach_hint=None, z_offset=0.0):
        """Handle grasp closing vertically. approach_hint points from handle toward
        robot (default toward origin). Returns grasp_pose, pre_grasp_pose,
        approach_direction (motion toward handle) and slide_axis along the handle.
        """
        box, _ = _box_data(obb)
        center = box[:3, 3]
        center[2] += z_offset
        hint = -center if approach_hint is None else _unit(approach_hint)
        if abs(hint @ box[:3, 1]) < 1e-9:
            raise ValueError("supply approach_hint toward the accessible side of the handle")
        outward = _orient(box[:3, 1], hint)
        grasp = _frame(center, -outward, [0, 0, 1])
        pre = grasp.copy()
        pre[:3, 3] += _length(approach_offset) * outward
        return dict(grasp_pose=grasp, pre_grasp_pose=pre, approach_direction=-outward,
                    slide_axis=box[:3, 0])

    def cloud_to_attachment(self, points, tcp_pose, max_spheres=64, margin=0.002):
        """Bound observed held-object points in TCP coordinates by at most max_spheres
        spheres. Returns {'spheres': (N,4) XYZ-radius array}. Unseen surfaces may
        extend beyond it. DFC does not automatically check these during planning.
        """
        p = self.transform_points(_cloud(points, 1), np.linalg.inv(transform(tcp_pose)))
        margin = _length(margin)
        if index(max_spheres) < 1:
            raise ValueError("max_spheres must be positive")
        spheres = []
        for group in _partition(p, max_spheres):
            center = group.mean(axis=0)
            radius = np.linalg.norm(group - center, axis=1).max() + margin
            spheres.append([*center, radius])
        return {"spheres": np.array(spheres)}

    def compute_feature_mate(self, held_feature_in_tcp, fixture_pose, fixture_axis, relation,
                             held_radius=0.0, fixture_radius=0.0, approach_margin=0.05,
                             seating_margin=0.012, reference_tcp_pose=None, attached_object=None):
        """TCP targets for shaft_into_aperture or loop_over_shaft. Fixture +axis
        points OUT, held feature +Z aligns with it. Use the held tip or loop
        center for the feature origin. Optional radii check radial fit. Returns
        approach_pose, engaged_pose and mate_pose in the fixture's parent frame.
        reference_tcp_pose selects roll. Attachment bounds extend the approach.
        """
        if relation not in ("shaft_into_aperture", "loop_over_shaft"):
            raise ValueError("unknown mating relation")
        loop = relation == "loop_over_shaft"
        held = transform(held_feature_in_tcp)
        fixture = transform(fixture_pose)
        axis = _unit(fixture_axis)
        inner, outer = _length(held_radius), _length(fixture_radius)
        if not loop:
            inner, outer = outer, inner
        clearance = inner - outer if inner and outer else None
        if clearance is not None and clearance <= 0:
            raise ValueError("insufficient radial clearance")
        reference = fixture if reference_tcp_pose is None else transform(reference_tcp_pose) @ held
        # Project the preferred roll onto the plane normal to the fixture axis.
        x = reference[:3, 0] + np.cross(reference[:3, 1], axis)
        aligned = _frame(fixture[:3, 3], axis, x if np.linalg.norm(x) > 1e-8 else None)
        tcp = aligned @ np.linalg.inv(held)
        approach = tcp.copy()
        approach_margin = _length(approach_margin)
        offset = approach_margin
        if attached_object is not None:
            for sphere in attached_object["spheres"]:
                s = vector(sphere, 4, "sphere")
                depth = (s[:3] - held[:3, 3]) @ tcp[:3, :3].T @ axis
                offset = max(offset, approach_margin + _length(s[3]) - depth)
        approach[:3, 3] += offset * axis
        engaged = tcp.copy()
        engaged[:3, 3] -= _length(seating_margin) * axis
        mate = engaged.copy()
        if loop and clearance is not None:
            down = np.array([0., 0., -1.])
            radial = down - axis * (down @ axis)
            if np.linalg.norm(radial) > 1e-8:
                mate[:3, 3] += clearance * _unit(radial)
        return dict(approach_pose=approach, engaged_pose=engaged, mate_pose=mate,
                    approach_axis=axis, seating_distance=seating_margin, minimum_clearance=clearance)

    def build_world_config(self, cameras, *, voxel_size=0.01, table_z_threshold=None,
                           robot_spheres=(), margin=0.002, max_boxes=16):
        """Merge depth views into a list of DFC planning obstacles (name, pose, size).
        Each view supplies depth, K, T_base_camera and optional exclude_mask for
        target pixels. Use one common base. Optional sphere exclusion and Z cutoff
        precede voxelization. One axis-aligned box per connected voxel component.
        Above max_boxes, repartition the voxels spatially to bound all observations
        within the planner budget. Boxes may span gaps. Inspect before planning.
        """
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        if not 1 <= index(max_boxes) <= 16:
            raise ValueError("max_boxes must be between 1 and 16")
        pitch = _length(voxel_size, positive=True)
        padding = _length(margin)
        clouds = []
        for camera in cameras:
            excluded = camera.get("exclude_mask")
            keep = None if excluded is None else ~np.asarray(excluded, dtype=bool)
            cloud = self.mask_to_world_points(keep, camera["depth"], camera["K"], camera["T_base_camera"])
            if table_z_threshold is not None:
                if not np.isfinite(table_z_threshold):
                    raise ValueError("invalid table height")
                cloud = cloud[cloud[:, 2] > table_z_threshold]
            if len(robot_spheres):
                cloud = self.exclude_robot_points(cloud, robot_spheres=robot_spheres)
            clouds.append(cloud)
        if not clouds:
            raise ValueError("expected at least one depth view")
        cells = np.unique(np.floor(np.concatenate(clouds) / pitch), axis=0)
        if not len(cells):
            return []
        pairs = cKDTree(cells).query_pairs(1, p=np.inf, output_type="ndarray")
        graph = coo_matrix((np.ones(len(pairs), bool), pairs.T), shape=(len(cells), len(cells)))
        count, labels = connected_components(graph, directed=False)
        if count > max_boxes:
            groups = _partition(cells, max_boxes)
        else:
            groups = [cells[labels == i] for i in range(count)]
        boxes = []
        for i, group in enumerate(groups):
            low, high = group.min(axis=0) * pitch, (group.max(axis=0) + 1) * pitch
            pose = np.eye(4)
            pose[:3, 3] = (low + high) / 2
            boxes.append(dict(name=f"depth_{i}", pose=pose, size=high - low + 2 * padding))
        return boxes

    def rotate_quat_z90(self, quat):
        """Return a unit wxyz quaternion after a +90 degree world-Z rotation."""
        q = vector(quat, 4, "wxyz")
        rotation = Rotation.from_rotvec([0, 0, np.pi / 2]) * Rotation.from_quat(np.roll(q, -1))
        return np.roll(rotation.as_quat(), 1)

    def compute_drop_position(self, container_obb, clearance=0.05, object_z_extent=0.0):
        """Return XYZ over the container center, above its rim by clearance plus
        object_z_extent (vertical distance from TCP to bottom of held object).
        """
        pose, size = _box_data(container_obb)
        pose[2, 3] += size[2] / 2 + _length(clearance) + _length(object_z_extent)
        return pose[:3, 3]

    def compute_xy_distance(self, point_a, point_b):
        """Horizontal distance between two XYZ positions in metres."""
        return float(np.linalg.norm((vector(point_a, 3, "a") - vector(point_b, 3, "b"))[:2]))

    def iou(self, box_a, box_b):
        """Intersection over union of two [x_min,y_min,x_max,y_max] boxes. Empty union gives zero."""
        a, b = vector(box_a, 4, "box_a"), vector(box_b, 4, "box_b")
        if np.any(a[:2] > a[2:]) or np.any(b[:2] > b[2:]):
            raise ValueError("inverted box")
        overlap = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
        intersection = np.maximum(overlap, 0).prod()
        union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - intersection
        return float(intersection / union) if union else 0.0

    def pose_distance(self, a, b):
        """Euclidean distance between XYZ positions or 4x4 pose origins, ignoring orientation."""
        def position(value):
            return transform(value)[:3, 3] if np.shape(value) == (4, 4) else vector(value, 3, "position")

        return float(np.linalg.norm(position(a) - position(b)))
