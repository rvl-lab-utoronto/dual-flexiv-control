"""The Viser overlay draws the planner's boxes exactly as the calibration gives them."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.viser.scene_geometry import SceneGeometryOverlay, boxes_mesh, parse


class Handle:
    def __init__(self, name, **fields):
        self.name, self.removed = name, False
        self.__dict__.update(fields)

    def remove(self):
        self.removed = True


class FakeScene:
    def __init__(self):
        self.added = {}

    def add_frame(self, name, **fields):
        self.added[name] = Handle(name, **fields)
        return self.added[name]

    def add_mesh_simple(self, name, vertices, faces, **fields):
        self.added[name] = Handle(name, vertices=vertices, faces=faces, **fields)
        return self.added[name]

    def add_line_segments(self, name, points, colors, **fields):
        self.added[name] = Handle(name, points=points, **fields)
        return self.added[name]


def pose(x=0.0, y=0.0, z=0.0, yaw=0.0):
    T = np.eye(4)
    T[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    T[:3, 3] = x, y, z
    return T.tolist()


CALIBRATION = {
    "side": "right",
    "table": {"pose": pose(0.6, 0.0, -0.05), "size": [1.6, 0.96, 0.1]},
    "obstacles": [{"pose": pose(0.3, 1.0, 0.5, yaw=np.pi / 2), "size": [1.2, 1.7, 1.75]}],
    "tool_boxes": [{"pose": pose(z=0.05), "size": [0.09, 0.1, 0.12]},
                   {"pose": pose(y=0.04, z=0.15), "size": [0.02, 0.08, 0.09]}],
}


def overlay():
    scene = FakeScene()
    model = SimpleNamespace(
        root="/robot/right/measured",
        chain=[SimpleNamespace(name="base_link"), SimpleNamespace(name="flange")],
        frames=[SimpleNamespace(name="/robot/right/measured/base_link"),
                SimpleNamespace(name="/robot/right/measured/base_link/flange")],
    )
    return SceneGeometryOverlay(SimpleNamespace(scene=scene), {"right": model}), scene


def test_a_box_mesh_spans_the_box_in_its_own_frame():
    vertices, faces, edges = boxes_mesh(parse(CALIBRATION)["obstacles"])
    assert vertices.shape == (8, 3) and faces.shape == (12, 3) and edges.shape == (12, 2, 3)
    # Turned a quarter turn about z: the 1.2 m side now lies along y.
    np.testing.assert_allclose(np.ptp(vertices, axis=0), [1.7, 1.2, 1.75], atol=1e-6)
    np.testing.assert_allclose(vertices.mean(axis=0), [0.3, 1.0, 0.5], atol=1e-6)
    # Every edge is one box side long.
    lengths = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    assert sorted(set(np.round(lengths, 6))) == [1.2, 1.7, 1.75]


def test_table_and_obstacles_sit_on_the_arm_base_and_tool_boxes_on_the_flange():
    geometry, scene = overlay()
    geometry.draw(parse(CALIBRATION))
    # Their own frame at the arm's base: hiding the arm must not hide them.
    base, flange = "/scene_geometry/right", "/robot/right/measured/base_link/flange"
    from dual_flexiv_control.visualization import geometry as rig

    np.testing.assert_allclose(scene.added[base].position, rig.MOUNTS["right"]["translation"])
    assert set(scene.added) == {
        base,
        f"{base}/table/fill", f"{base}/table/edges",
        f"{base}/obstacles/fill", f"{base}/obstacles/edges",
        f"{flange}/scene_geometry/tool_boxes/fill", f"{flange}/scene_geometry/tool_boxes/edges",
    }
    assert scene.added[f"{flange}/scene_geometry/tool_boxes/fill"].vertices.shape == (16, 3)
    assert geometry.summary() == "right arm · 1 table, 1 obstacles, 2 tool boxes"


def test_each_kind_can_be_hidden_and_stays_hidden_after_a_reload():
    geometry, scene = overlay()
    geometry.draw(parse(CALIBRATION))
    geometry.set_visible("tool_boxes", False)
    assert not any(h.visible for name, h in scene.added.items() if "tool_boxes" in name)
    assert all(getattr(h, "visible", True) for name, h in scene.added.items() if "tool_boxes" not in name)
    old = list(scene.added.values())
    geometry.draw(parse(CALIBRATION))
    assert all(handle.removed for handle in old)
    assert not scene.added["/robot/right/measured/base_link/flange/scene_geometry/tool_boxes/fill"].visible
    with pytest.raises(ValueError, match="unknown"):
        geometry.set_visible("walls", True)


def test_the_overlay_follows_the_file_as_it_changes(tmp_path):
    geometry, scene = overlay()
    path = tmp_path / "static_stereo.json"
    assert geometry.follow(str(path)) and "no calibration file" in geometry.summary()
    assert not geometry.follow(str(path))                  # nothing new: no redraw
    path.write_text(json.dumps(CALIBRATION))
    assert geometry.follow(str(path)) and geometry.counts["obstacles"] == 1
    assert not geometry.follow(str(path))
    changed = dict(CALIBRATION, obstacles=[])
    path.write_text(json.dumps(changed))
    os.utime(path, ns=(1, 1))
    assert geometry.follow(str(path)) and geometry.counts["obstacles"] == 0
    path.write_text(json.dumps(dict(CALIBRATION, side="middle")))
    assert geometry.follow(str(path)) and "not one of" in geometry.summary()
    assert geometry.counts == {"table": 0, "obstacles": 0, "tool_boxes": 0}


def test_bad_boxes_are_refused():
    with pytest.raises(ValueError, match="non-positive"):
        parse(dict(CALIBRATION, obstacles=[{"pose": pose(), "size": [1, 0, 1]}]))
    with pytest.raises(ValueError, match="4x4 pose"):
        parse(dict(CALIBRATION, table={"size": [1, 1, 1]}))


def test_leaders_and_boxes_start_off_with_tcp_force_and_torque_on():
    from dual_flexiv_control.viser import layers
    from dual_flexiv_control.viser.service import ViserService

    start = layers.defaults()
    assert set(start) == set(layers.LAYERS)
    assert {name for name, on in start.items() if not on} == {
        "leaders", "keep_out", "gripper_boxes", "mount_boxes"}
    service = ViserService("h", 1, "/r", [], SimpleNamespace())
    assert service.layers == start


def test_tcp_force_and_torque_are_drawn_at_each_arms_tcp_by_default():
    from dual_flexiv_control.viser import layers
    from dual_flexiv_control.viser.scene import RobotScene, arrow_segments
    from dual_flexiv_control.visualization import geometry, schema

    for side in schema.SIDES:  # a stream the viewer can attach, and does not record
        assert schema.parse_stream_name(f"{side}/{layers.WRENCH_STREAM}").kind == "proprio"
        assert f"{side}/{layers.WRENCH_STREAM}" not in schema.scene_stream_names()
    added = {}

    class Scene:
        def add_line_segments(self, name, points, color, line_width):
            added[name] = SimpleNamespace(points=points, color=color, visible=True)
            return added[name]

        def add_label(self, name, text, position):
            added[name] = SimpleNamespace(text=text, position=position, visible=True)
            return added[name]

    scene = object.__new__(RobotScene)
    scene.server, scene.layers, scene._wrench = SimpleNamespace(scene=Scene()), layers.defaults(), {}
    eef = {"right": np.array([0.5, 0.0, 0.3, 1, 0, 0, 0]), "left": np.array([0.4, 0.1, 0.2])}
    wrench = {"right": np.array([0.0, 0.0, -10.0, 0.0, 2.0, 0.0]),
              "left": np.array([3.0, 4.0, 0.0, 0.0, 0.0, 0.0])}

    scene.update_wrench(eef, wrench)
    assert set(added) == {f"/robot/{side}/{layer}{end}" for side in ("left", "right")
                          for layer in ("tcp_force", "tcp_torque")
                          for end in ("", "_label")}
    line, label = added["/robot/right/tcp_force"], added["/robot/right/tcp_force_label"]
    # The controller's world frame is upright: a force straight down is drawn straight down.
    origin = geometry.arm_world_point("right", eef["right"])
    tip = origin + np.array([0, 0, -0.10])
    # Measured on the rig 2026-12-09: the reported flange position lands where FK puts it.
    q = np.array([-0.0041, -0.0008, -0.0053, 1.5776, 0.0, -0.0009, -0.0001])
    np.testing.assert_allclose(geometry.arm_world_point("right", [0.5116, -0.5348, 0.3632]),
                               geometry.fk_world_eef("right", q), atol=2e-3)
    np.testing.assert_allclose(line.points[0], [origin, tip], atol=1e-6)   # 10 N -> 10 cm
    assert line.points.shape == (3, 2, 3) and label.text == "10.0 N"
    assert added["/robot/left/tcp_force_label"].text == "5.0 N"

    torque = added["/robot/right/tcp_torque"]
    assert added["/robot/right/tcp_torque_label"].text == "2.0 Nm"
    # The torque is a curved arrow on a sphere around the TCP: an arc at right
    # angles to the torque axis, turning the way the torque does, 10 cm per Nm.
    from dual_flexiv_control.viser import scene as scene_module
    radius, steps = scene_module.TORQUE_SPHERE_RADIUS_M, scene_module.TORQUE_ARC_STEPS
    axis = geometry.arm_world_rot("right") @ np.array([0.0, 1.0, 0.0])
    assert torque.points.shape == (steps + 2, 2, 3)
    arc = np.vstack([torque.points[:steps, 0], torque.points[steps - 1:steps, 1]]) - origin
    np.testing.assert_allclose(np.linalg.norm(arc, axis=1), radius, atol=1e-6)
    np.testing.assert_allclose(arc @ axis, 0.0, atol=1e-6)
    turns = np.cross(arc[:-1], arc[1:]) @ axis
    assert (turns > 0).all()                             # right-handed about the torque
    swept = np.arcsin(turns / radius**2).sum()
    assert swept * radius == pytest.approx(0.2, abs=1e-4)
    tool_z = geometry.arm_world_rot("right") @ np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(arc[steps // 2], radius * tool_z, atol=1e-6)  # centred past the pads
    tip = torque.points[steps - 1, 1]
    np.testing.assert_allclose(torque.points[steps:, 0], [tip, tip], atol=1e-6)
    np.testing.assert_allclose(added["/robot/right/tcp_torque_label"].position, tip, atol=1e-6)
    # A torque about the tool axis itself is centred to the side; a huge one never closes.
    twist = scene_module.torque_arc_segments(np.zeros(3), [0, 0, 1.5], np.eye(3), 0.1)
    np.testing.assert_allclose(twist[steps // 2, 0], [radius, 0, 0], atol=1e-6)
    huge = scene_module.torque_arc_segments(np.zeros(3), [0, 0, 50.0], np.eye(3), 0.1)
    assert np.linalg.norm(huge[0, 0] - huge[steps - 1, 1]) > 0.5 * radius
    assert scene_module.torque_arc_segments(np.zeros(3), np.zeros(3), np.eye(3), 0.1).shape \
        == (steps + 2, 2, 3)

    # Switching one off hides only that one; an arm with no reading loses its arrows.
    scene.set_layer("tcp_force", False)
    assert not line.visible and not label.visible and torque.visible
    scene.update_wrench(eef, {"left": wrench["left"]})
    assert not torque.visible and added["/robot/left/tcp_torque"].visible
    assert arrow_segments((0, 0, 0), (0, 0, 0)).shape == (3, 2, 3)


def test_layers_switch_each_part_of_the_view():
    from dual_flexiv_control.viser.layers import GEOMETRY_LAYERS, LAYERS
    from dual_flexiv_control.viser.scene import RobotScene

    class Model:
        def __init__(self):
            self.visible, self.q = True, None

        def update(self, q):
            self.q = np.asarray(q)

    def handle():
        return SimpleNamespace(visible=True)

    scene = object.__new__(RobotScene)
    scene.layers = {name: True for name in LAYERS}
    scene.real = {"left": Model(), "right": Model()}
    scene.stale_labels = {"left": handle(), "right": handle()}
    scene.ghost = {"left": Model(), "right": Model()}
    scene.factr = {"left": Model(), "right": Model()}
    scene.target = {"left": Model(), "right": Model()}
    scene._tips, scene._traces = {}, {}
    scene._depth, scene._scene_cloud = handle(), handle()
    scene._frustums = {"static": handle()}
    scene._pedestal, scene._grid = handle(), handle()
    scene.geometry, _ = overlay()
    scene.geometry.draw(parse(CALIBRATION))
    scene.wrist_clouds = SimpleNamespace(hide=lambda name=None: None)
    from dual_flexiv_control.viser.rig_bodies import RigBodies
    scene.rig_bodies = RigBodies(scene.geometry.server, scene.geometry.models)
    scene.last_seen, scene._stale_text = {}, {}
    q = np.zeros(7)

    # An arm with no live joints is drawn with its warning; hidden, both go.
    scene.update_followers({"right": q})
    assert scene.real["left"].visible and scene.stale_labels["left"].visible
    scene.set_layer("left_arm", False)
    scene.update_followers({"right": q})
    assert not scene.real["left"].visible and not scene.stale_labels["left"].visible
    assert scene.real["right"].visible

    scene.set_layer("leaders", False)
    scene.update_commands({"right": q})
    scene.update_factr({"right": q})
    assert not scene.ghost["right"].visible and not scene.factr["right"].visible
    scene.set_layer("leaders", True)
    scene.update_factr({"right": q})
    assert scene.factr["right"].visible

    scene.set_layer("targets", False)
    scene.update_targets({"right": q}, {"right": q})
    assert not scene.target["right"].visible

    scene.set_layer("point_cloud", False)
    assert not scene._depth.visible and not scene._scene_cloud.visible
    points, colors = np.zeros((4, 3), np.float32), np.zeros((4, 3), np.uint8)
    scene.update_scene_cloud(points, colors)
    scene.update_depth(points, colors)
    assert not scene._depth.visible and not scene._scene_cloud.visible
    scene.set_layer("point_cloud", True)
    scene.update_scene_cloud(points, colors)
    assert scene._scene_cloud.visible

    for name, attribute in (("cameras", scene._frustums["static"]), ("pedestal", scene._pedestal),
                            ("grid", scene._grid)):
        scene.set_layer(name, False)
        assert not attribute.visible
    for name, kind in GEOMETRY_LAYERS.items():
        scene.set_layer(name, False)
        assert not scene.geometry.show[kind]
    for name in ("camera_models", "mount_boxes"):
        scene.set_layer(name, False)
        assert not scene.rig_bodies.show[name]
    # The keep-out box does not depend on the arm being shown.
    scene.set_layer("keep_out", True)
    scene.set_layer("right_arm", False)
    assert scene.geometry.show["obstacles"] and not scene.real["right"].visible
    with pytest.raises(ValueError, match="unknown viewer layer"):
        scene.set_layer("walls", True)


def test_a_wrist_camera_with_its_two_imagers_is_drawn_from_stereo_model_depth():
    from dual_flexiv_control.viser import wrist_cloud
    from dual_flexiv_control.visualization import schema

    cameras = {
        "wrist_right": SimpleNamespace(placement="wrist_right", hfov_deg=69.0,
                                       views=["color", "ir_left", "ir_right"]),
        "wrist_left": SimpleNamespace(placement="wrist_left", views=["color"], hfov_deg=69.0),
    }
    # The rig makes the right wrist's depth from its infrared pair (`depth.wrist_right`).
    depth = {"wrist_right": SimpleNamespace(left="ir_left", right="ir_right")}
    assert wrist_cloud.wrist_cameras(cameras) == {}  # no depth made for it, nothing to draw
    wrist = wrist_cloud.wrist_cameras(cameras, depth)
    assert list(wrist) == ["wrist_right"] and wrist["wrist_right"]["stereo"]
    names = wrist_cloud.stream_names(wrist)
    assert names == ["cam/wrist_right/ir_left", "cam/wrist_right/depth"]
    grey = SimpleNamespace(sample_shape=(4, 4), dim=16, dtype="uint8")
    depth_entry = SimpleNamespace(sample_shape=(4, 4), dim=16, dtype="float32")
    assert schema.entry_matches(schema.parse_stream_name(names[0]), grey)
    assert schema.entry_matches(schema.parse_stream_name(names[1]), depth_entry)
    # The grey image the depth is aligned to colours the points.
    image = np.arange(16, dtype=np.uint8).reshape(4, 4)
    depth = np.full((4, 4), 0.2, np.float32)
    depth[0, 0] = np.nan
    points, colors = wrist_cloud.back_project(image, depth, 90.0, stride=1)
    assert len(points) == 15 and colors.shape == (15, 3)
    assert (colors[:, 0] == colors[:, 1]).all() and colors[0, 0] == 1


def test_wrist_cloud_needs_a_calibrated_pose_and_back_projects_in_the_camera_frame(tmp_path):
    from dual_flexiv_control.viser import wrist_cloud

    cameras = {
        "wrist_right": SimpleNamespace(placement="wrist_right", views=["color", "depth"], hfov_deg=90.0),
        "static": SimpleNamespace(placement="static", views=["left", "right"], hfov_deg=100.0),
    }
    wrist = wrist_cloud.wrist_cameras(cameras)
    assert wrist == {"wrist_right": {"side": "right", "hfov_deg": 90.0,
                                     "image": "color", "depth": "depth", "stereo": False}}
    assert wrist_cloud.stream_names(wrist) == ["cam/wrist_right/color", "cam/wrist_right/depth"]

    from dual_flexiv_control.camera_geometry import RigCameras

    path = tmp_path / "static_stereo.json"
    rig = RigCameras(str(path))
    assert rig.current() == {} and rig.error              # no file, no pose: nothing is drawn
    path.write_text(json.dumps(CALIBRATION))
    assert rig.current() == {} and rig.error is None
    pose_on_flange = pose(0.07, 0.0, 0.05)
    good = {"T_flange_camera": pose_on_flange, "hfov_deg": 87.0}
    path.write_text(json.dumps(dict(CALIBRATION, wrist_cameras={
        "wrist_right": good, "wrist_broken": {"T_flange_camera": [[1, 0], [0, 1]]}})))
    os.utime(path, ns=(5, 5))
    assert rig.current() == {} and "wrist_broken" in rig.error   # one fault: none of the file is used
    path.write_text(json.dumps(dict(CALIBRATION, wrist_cameras={"wrist_right": good})))
    os.utime(path, ns=(6, 6))
    entries = rig.current()
    assert set(entries) == {"wrist_right"} and entries["wrist_right"].hfov_deg == 87.0

    # 90 degrees across 8 px: the focal length is 4 px, so a pixel 4 px right of
    # centre at 1 m lies 1 m to the right.
    depth = np.full((6, 8), 1.0, np.float32)
    depth[0, 0] = 0.0                                       # no reading
    color = np.zeros((6, 8, 3), np.uint8)
    color[..., 0] = 200
    points, colors = wrist_cloud.back_project(color, depth, 90.0, stride=1)
    assert len(points) == 47 and (colors[:, 0] == 200).all()
    np.testing.assert_allclose(points[:, 2], 1.0)
    np.testing.assert_allclose(points[:, 0].max(), 3 / 4)
    with pytest.raises(ValueError, match="incompatible"):
        wrist_cloud.back_project(color, depth[:3], 90.0)

    class Scene(FakeScene):
        def add_point_cloud(self, name, points, colors, **fields):
            self.added[name] = Handle(name, points=points, colors=colors, visible=True, **fields)
            return self.added[name]

    from dual_flexiv_control.tools.kinematics import ArmKinematics
    from dual_flexiv_control.visualization import geometry as viz

    chain = viz.parse_chain()
    model = SimpleNamespace(root="/robot/right/measured", chain=chain)
    scene = Scene()
    clouds = wrist_cloud.WristClouds(SimpleNamespace(scene=scene), {"right": model})
    extrinsic = entries["wrist_right"].T_flange_camera
    seen_at = np.deg2rad([20, -30, 10, 90, 0, 40, 0])
    clouds.update("wrist_right", "right", extrinsic, points, colors)        # no joints: not drawn
    assert not scene.added
    clouds.update("wrist_right", "right", extrinsic, points, colors, q=seen_at)
    # Under the arm's mount frame (not the live flange), at the flange pose of the capture time.
    node = scene.added["/robot/right/measured/wrist_cloud/wrist_right"]
    expected = ArmKinematics().link_poses(seen_at)["flange"] @ extrinsic
    np.testing.assert_allclose(node.position, expected[:3, 3], atol=1e-9)
    np.testing.assert_allclose(node.position, viz.chain_link_pose(chain, seen_at, "flange")[:3, 3]
                               + viz.chain_link_pose(chain, seen_at, "flange")[:3, :3] @ extrinsic[:3, 3])
    clouds.hide()
    assert not node.visible
    later = seen_at + 0.3
    clouds.update("wrist_right", "right", extrinsic, points, colors, q=later)
    assert node.visible
    np.testing.assert_allclose(node.position, (ArmKinematics().link_poses(later)["flange"] @ extrinsic)[:3, 3],
                               atol=1e-9)


def test_a_late_depth_frame_takes_the_joints_of_its_capture_time():
    from dual_flexiv_control.streams.ring import Samples
    from dual_flexiv_control.viser import wrist_cloud

    t = np.arange(0, 1_000_000_000, 5_000_000, dtype=np.int64)          # 1 s at 200 Hz
    q = np.stack([t * 1e-9] * 7, axis=1)                                 # every joint = time in s
    samples = Samples(data=q, t_ns=t, seq=np.arange(len(t)))
    np.testing.assert_allclose(wrist_cloud.q_at(samples, 402_500_000), 0.4025)
    np.testing.assert_allclose(wrist_cloud.q_at(samples, 0), 0.0)
    assert wrist_cloud.q_at(samples, -100_000_000) is None               # before the history
    assert wrist_cloud.q_at(samples, 1_200_000_000) is None              # after the newest reading
    gap = Samples(data=q[[0, -1]], t_ns=t[[0, -1]], seq=np.arange(2))
    assert wrist_cloud.q_at(gap, 500_000_000) is None                    # no reading near it


def test_wrist_cloud_uses_the_calibrated_lens_centre(tmp_path):
    import json

    import numpy as np

    from dual_flexiv_control.viser import wrist_cloud

    depth = np.full((4, 6), 1.0, np.float32)
    grey = np.zeros((4, 6), np.uint8)
    centred, _ = wrist_cloud.back_project(grey, depth, 90.0, stride=1)
    shifted, _ = wrist_cloud.back_project(grey, depth, 90.0, stride=1, principal_point=(4.0, 1.0))
    focal = 3.0   # half the width at a 90 degree field of view
    assert np.allclose(shifted[:, 0] - centred[:, 0], (3.0 - 4.0) / focal)
    assert np.allclose(shifted[:, 1] - centred[:, 1], (2.0 - 1.0) / focal)
    from dual_flexiv_control.camera_geometry import CameraGeometryError, cameras_from

    entry = {"T_flange_camera": np.eye(4).tolist(), "hfov_deg": 79.0, "principal_point": [322.6, 237.19]}
    assert cameras_from({"wrist_cameras": {"wrist_right": entry}})["wrist_right"].principal_point == (322.6, 237.19)
    with pytest.raises(CameraGeometryError, match="wrist_left"):    # an unusable centre is a fault
        cameras_from({"wrist_cameras": {"wrist_right": entry, "wrist_left": dict(entry, principal_point="bad")}})
