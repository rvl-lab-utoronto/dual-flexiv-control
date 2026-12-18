"""Offline policy geometry in the DFC camera, TCP and planner conventions."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from dual_flexiv_control.policy.code import ReadOnlyRobot, Robot
from dual_flexiv_control.tools.geometry import RobotGeometry
from dual_flexiv_control.tools.kinematics import transform
from dual_flexiv_control.tools.planning import _box

g = RobotGeometry()


def pose(xyz, yaw=0):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    result[:3, 3] = xyz
    return result


def test_projection_mask_skew_invalid_depth_and_transform():
    K = np.array([[10, 1, 1], [0, 5, 0], [0, 0, 1]])
    depth = np.array([[np.nan, np.inf, -1], [0, 1, 2]])
    camera = pose([.2, .4, 0], np.pi / 2)
    cloud = g.depth_to_point_cloud(depth, K)
    assert_allclose(cloud, [[-.02, .2, 1], [.16, .4, 2]])
    mask = np.array([[1, 1, 0], [0, 0, 1]])
    world = g.mask_to_world_points(mask, depth, K, camera)
    assert_allclose(world, [[-.2, .56, 2]])
    assert_allclose(g.pixel_to_world_point(2, 1, depth, K, camera), world[0])
    assert_allclose(g.transform_points(world, np.linalg.inv(camera)), cloud[1:])
    for x, y in ((0, 0), (-1, 1), (3, 0), (0, 1)):
        with pytest.raises(ValueError):
            g.pixel_to_world_point(x, y, depth, K, camera)
    with pytest.raises(ValueError):
        g.depth_to_point_cloud(depth, np.zeros((3, 3)))


def test_line_sign_trimming_and_plane_on_partial_rim():
    center = np.array([.5, -.2, .1])
    axis = np.array([.6, 0, -.8])
    p = center + np.linspace(-.1, .1, 21)[:, None] * axis
    line = g.fit_linear_feature(p, axis_hint=-axis)
    assert_allclose(line["axis"], -axis, atol=1e-12)
    assert_allclose(line["pose"][:3, 2], -axis, atol=1e-12)
    assert_allclose(line["endpoint_max"], center - .09 * axis)
    assert_allclose(line["endpoint_min"], center + .09 * axis)
    assert line["length"] == pytest.approx(.18)
    assert line["linearity"] == pytest.approx(1.)
    theta = np.linspace(0, 1.2 * np.pi, 70)
    rim = center + .03 * (np.outer(np.cos(theta), [0, 1, 0])
                          + np.outer(np.sin(theta), [.8, 0, .6]))
    plane = g.fit_planar_feature(rim, axis, fit_circle_center=True)
    assert_allclose(plane["center"], center)
    assert_allclose(plane["normal"], axis, atol=1e-10)
    transform(plane["pose"])
    assert plane["radius"] == pytest.approx(.03)
    assert plane["planarity"] == pytest.approx(1.)
    with pytest.raises(ValueError):
        g.fit_planar_feature(p)
    with pytest.raises(ValueError):
        g.fit_linear_feature(np.zeros((8, 3)))
    with pytest.raises(ValueError):
        g.compute_obb(p)


def test_dbscan_includes_border_and_all_clusters():
    xyz = np.zeros((9, 3))
    xyz[:, 0] = [0, 1, 2, 3, 10, 11, 12, 13, 20]
    assert_allclose(g.filter_noise(xyz, 1, 3), xyz[:-1])
    assert g.filter_noise(xyz, .01, 2).shape == (0, 3)


@pytest.mark.parametrize("robot_type", [ReadOnlyRobot, Robot])
def test_policy_geometry_fk_exclusion(robot_type):
    layout = SimpleNamespace(sides=["right"], action_dof=lambda side: 7)
    robot = robot_type(layout, {"right": slice(0, 7)}, {}, 100)
    q = np.zeros(7)
    flange = robot.kinematics.fk("right", q)[:3, 3]
    far = [2., 2., 2.]
    kept = robot.geometry.exclude_robot_points([flange, [0, 0, 0], far], side="right", q=q)
    assert_allclose(kept, [far])


def test_obb_grasp_axes_width_and_placement():
    center = [.25, -.1, .4]
    box_pose = pose(center, .62)
    corners = np.array(list(product([-1., 1.], repeat=3))) * [.05, .02, .008]
    world = g.transform_points(corners, box_pose)
    cloud = np.vstack([world, world, [2., 3., 4.]])
    box = g.filter_and_compute_obb(cloud, min_samples=2)
    T, size = _box(box)
    assert_allclose(size, [.1, .04, .016])
    assert_allclose(T, box_pose, atol=1e-12)
    grasp = g.top_down_grasp_from_obb(box)
    assert_allclose(grasp[:3, 0], box_pose[:3, 1])
    assert_allclose(grasp[:3, 2], [0, 0, -1])
    assert_allclose(grasp[:3, 3], center)
    assert g.top_down_grasp_candidates(box, max_opening=.035) == []
    candidates = g.top_down_grasp_candidates(box, max_opening=.045)
    assert_allclose(candidates[0], grasp)
    assert_allclose(candidates[1][:3, 0], -grasp[:3, 0], atol=1e-12)
    for candidate in candidates:
        transform(candidate)
        assert abs(candidate[:3, 0] @ T[:3, 1]) == pytest.approx(1.)
    assert_allclose(g.select_top_down_grasp(candidates[::-1], center)[:3, 3], center)
    front = g.front_grasp_from_obb(box, approach_hint=T[:3, 1])
    assert_allclose(front["grasp_pose"][:3, 3] - front["pre_grasp_pose"][:3, 3], -.08 * T[:3, 1])
    assert_allclose(g.compute_drop_position(box, .01, .02), [.25, -.1, .438])
    assert_allclose(box["pose"], box_pose, atol=1e-12)


def test_attachment_covers_points_and_mating_accounts_for_tcp_offset():
    tcp = pose([1, 2, 3], 1.4)
    local = np.random.default_rng(42).normal(size=(100, 3)) * .02
    attachment = g.cloud_to_attachment(g.transform_points(local, tcp), tcp, max_spheres=7)
    balls = attachment["spheres"]
    assert balls.shape == (7, 4)
    distances = np.linalg.norm(local[:, None] - balls[None, :, :3], axis=2)
    assert np.all(np.any(distances <= balls[:, 3] - .00199, axis=1))
    held = pose([.03, .04, .05], .2)
    fixture = pose([.4, -.3, .1])
    axis = np.array([1., 0, 0])
    result = g.compute_feature_mate(held, fixture, axis, "shaft_into_aperture",
                                    .002, .003, reference_tcp_pose=tcp, attached_object=attachment)
    mate = result["mate_pose"] @ held
    assert_allclose(mate[:3, 2], axis)
    assert_allclose(mate[:3, 3], [.388, -.3, .1])
    start = g.transform_points(balls[:, :3], result["approach_pose"])
    assert np.min(start[:, 0] - balls[:, 3]) >= .45 - 1e-10
    assert result["minimum_clearance"] == pytest.approx(.001)
    loop = g.compute_feature_mate(held, fixture, axis, "loop_over_shaft", .03, .01)
    assert_allclose((loop["mate_pose"] @ held)[:3, 3], [.388, -.3, .08])
    with pytest.raises(ValueError, match="clearance"):
        g.compute_feature_mate(held, fixture, axis, "shaft_into_aperture", .01, .005)


def test_depth_world_merged_boxes_exclusions_and_empty():
    frame = dict(K=np.diag([100., 100., 1.]), depth=[[1., 1., 0., 1., 1., .3]],
                 T_base_camera=np.eye(4), exclude_mask=[[0, 0, 0, 1, 1, 0]])
    other = dict(frame, T_base_camera=pose([.2, 0, 0]))
    boxes = g.build_world_config([frame, other], table_z_threshold=.4, margin=0)
    assert len(boxes) == 2
    for i, box in enumerate(boxes):
        T, size = _box(box)
        assert_allclose(T[:3, 3], [.01 + .2 * i, .005, 1.005])
        assert_allclose(size, [.02, .01, .01])
    assert g.build_world_config([frame], robot_spheres=[[0, 0, 1, .02]], table_z_threshold=.4) == []


def test_metrics_and_world_z_rotation():
    assert g.iou([0, 0, 2, 2], [1, 1, 3, 3]) == pytest.approx(1 / 7)
    assert g.iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0
    assert g.compute_xy_distance([3, 4, 12], [0, 0, 0]) == 5
    assert g.pose_distance([3, 4, 12], np.eye(4)) == 13
    assert_allclose(g.rotate_quat_z90([1, 1, 0, 0]), [.5, .5, .5, .5])


def test_fragmented_scene_respects_box_budget_without_losing_points():
    depth = np.ones((1, 50))
    boxes = g.build_world_config([dict(depth=depth, K=np.eye(3), T_base_camera=np.eye(4))])
    assert len(boxes) == 16
    points = g.depth_to_point_cloud(depth, np.eye(3))
    covered = np.zeros(len(points), bool)
    for box in boxes:
        T, size = _box(box)
        covered |= np.all(abs(points - T[:3, 3]) <= size / 2, axis=1)
    assert covered.all()
