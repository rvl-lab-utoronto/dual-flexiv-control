"""The rig's mount and cameras: checked by every plan, drawn by the viewer."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.tools import rig_model
from dual_flexiv_control.tools.kinematics import DEFAULT_URDF, ArmKinematics
from dual_flexiv_control.tools.planning import CollisionWorld, PlanningError, RobotPlanning
from dual_flexiv_control.visualization import geometry
from test_jenga_stack_policy import CALIBRATION

HOME = np.array([0.0, 0.0, 0.0, np.pi / 2, 0.0, 0.0, 0.0])


@pytest.fixture(scope="module")
def model():
    return ArmKinematics(DEFAULT_URDF)


def planning(model, q=HOME):
    robot = SimpleNamespace(sides=["right"], results={}, q=lambda side: np.asarray(q), parameters=CALIBRATION)
    return RobotPlanning(SimpleNamespace(model=model, robot=robot, _q=lambda side, start: q if start is None else start))


def test_the_mount_model_holds_the_pedestal_and_the_static_camera():
    boxes = rig_model.mount_boxes()
    parts = {part for _name, part, _pose, _size in boxes}
    assert parts == {"pedestal", "static_camera"}
    names = [name for name, *_ in boxes]
    assert "static_camera" in names and "static_camera_stand" in names
    camera = next(pose for name, _part, pose, _size in boxes if name == "static_camera")
    # Between the two arm bases, above the pedestal top.
    assert abs(camera[0, 3]) < geometry.MOUNT_SEP_M / 2 and camera[2, 3] > 0.15


def test_mount_obstacles_are_in_the_arm_base_frame_and_spare_only_the_base_link():
    right, left = rig_model.mount_obstacles("right"), rig_model.mount_obstacles("left")
    assert len(right) == len(left) == len(rig_model.mount_boxes())
    assert all(box["ignore_links"] == ["base_link"] for box in right)
    name, _part, pose, _size = rig_model.mount_boxes()[0]
    back = rig_model.base_in_mount("right") @ np.asarray(right[0]["pose"])
    np.testing.assert_allclose(back, pose, atol=1e-9)
    assert right[0]["name"] == name
    with pytest.raises(rig_model.RigModelError, match="unknown arm side"):
        rig_model.mount_obstacles("middle")


def test_a_missing_or_broken_mount_model_is_an_error_not_an_empty_scene(tmp_path):
    with pytest.raises(rig_model.RigModelError, match="build it with"):
        rig_model.mount_obstacles("right", tmp_path / "absent.json")
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({"boxes": [{"name": "x", "pose": np.eye(4).tolist(), "size": [1, 0, 1]}]}))
    with pytest.raises(rig_model.RigModelError, match="unusable"):
        rig_model.mount_obstacles("right", broken)
    broken.write_text(json.dumps({"boxes": []}))
    with pytest.raises(rig_model.RigModelError, match="no boxes"):
        rig_model.mount_obstacles("right", broken)


def test_the_arm_at_home_clears_the_mount_and_a_link_in_the_camera_does_not(model):
    with CollisionWorld(model, obstacles=rig_model.mount_obstacles("right")) as world:
        assert world.valid(HOME), world.last_collision
    # A box around the forearm at home, named like a mount part.
    forearm = model.link_poses(HOME)["link4"]
    box = {"name": "static_camera", "pose": forearm.tolist(), "size": [0.1, 0.1, 0.1]}
    with CollisionWorld(model, obstacles=[box]) as world:
        assert not world.valid(HOME)
        assert "static_camera" in world.last_collision


def test_an_obstacle_ignores_only_the_links_it_names(model):
    base = {"pose": np.eye(4).tolist(), "size": [0.3, 0.3, 0.02]}
    with CollisionWorld(model, obstacles=[base]) as world:
        assert not world.valid(HOME) and "base_link" in world.last_collision
    with CollisionWorld(model, obstacles=[{**base, "ignore_links": ["base_link"]}]) as world:
        assert world.valid(HOME), world.last_collision
    # Raised into link1, the same box is still an obstacle for link1.
    raised = np.eye(4)
    raised[2, 3] = 0.2
    with CollisionWorld(model, obstacles=[{**base, "pose": raised.tolist(),
                                           "ignore_links": ["base_link"]}]) as world:
        assert not world.valid(HOME) and "base_link" not in world.last_collision.split(" / ")[0]
    with pytest.raises(PlanningError, match="ignore_links"):
        CollisionWorld(model, obstacles=[{**base, "ignore_links": "base_link"}])


def test_every_checked_plan_includes_the_mount_whatever_the_program_passes(model, monkeypatch):
    seen = {}

    def plan(start, goal, *, obstacles, scene, check_collisions=True, **kwargs):
        seen["obstacles"] = obstacles
        seen["static"] = scene(obstacles=obstacles).coverage["static"] if check_collisions else None
        return "plan"

    facade = planning(model)
    monkeypatch.setattr(facade.planner, "plan", plan)
    monkeypatch.setattr(facade.planner, "cartesian", plan)
    assert facade.joint_path("right", HOME, obstacles=[]) == "plan"
    assert {"pedestal", "static camera", "table"} <= set(seen["static"])
    slab = {"pose": np.eye(4).tolist(), "size": [1, 1, 0.1], "name": "slab"}
    facade.cartesian_path("right", np.eye(4), obstacles=[slab])
    assert seen["obstacles"] == [slab] and {"slab", "pedestal", "static camera"} <= set(seen["static"])
    # Only a plan that checks no collisions at all goes without it.
    facade.joint_path("right", HOME, obstacles=[], check_collisions=False)
    assert seen["static"] is None


def test_a_plan_into_the_static_camera_is_refused(model):
    facade = planning(model)
    # A joint goal with a link in the camera, found by sampling.
    rng = np.random.default_rng(3)
    goal = None
    world = facade._world("right", obstacles=[])          # the scene every plan of the facade uses
    for _ in range(5000):
        q = rng.uniform(model.lower, model.upper)
        if not world.valid(q) and "static camera" in world.last_collision:
            goal = q
            break
    assert goal is not None
    with pytest.raises(PlanningError, match="static camera"):
        facade.joint_path("right", goal, obstacles=[], start=HOME, allow_detour=False)
    assert "static camera" in facade.kinematics.robot.results["planning_failure"]["error"]


def test_camera_urdfs_hang_their_meshes_from_the_calibrated_frames():
    static = geometry.fixed_visuals(geometry.STATIC_CAMERA_URDF)
    assert [visual.name for visual, _ in static] == ["zed2i"] and static[0][0].mesh.is_file()
    pose = static[0][1]
    # Mesh frame (x forward, y left, z up) seen from the left eye (z forward, x right, y down):
    # the body's centre is half a baseline to the eye's right.
    np.testing.assert_allclose(pose[:3, :3], [[0, -1, 0], [0, 0, -1], [1, 0, 0]], atol=1e-9)
    np.testing.assert_allclose(pose[:3, 3], [0.06, 0.0, -0.005], atol=1e-9)
    wrist = geometry.fixed_visuals(geometry.WRIST_CAMERA_URDF)
    assert sorted(visual.name for visual, _ in wrist) == ["wrist_camera", "wrist_mount"]
    assert all(visual.mesh.is_file() and np.allclose(pose, np.eye(4)) for visual, pose in wrist)


def test_a_urdf_with_a_moving_joint_is_not_a_fixed_body(tmp_path):
    urdf = tmp_path / "moving.urdf"
    urdf.write_text('<robot name="m"><link name="a"/><link name="b"/>'
                    '<joint name="j" type="revolute"><parent link="a"/><child link="b"/></joint></robot>')
    with pytest.raises(ValueError, match="not fixed"):
        geometry.fixed_visuals(urdf)


class Handle:
    def __init__(self, name, **fields):
        self.name, self.removed = name, False
        self.__dict__.update(fields)

    def remove(self):
        self.removed = True


class FakeScene:
    def __init__(self):
        self.added = {}

    def _add(self, name, **fields):
        self.added[name] = Handle(name, **fields)
        return self.added[name]

    def add_frame(self, name, **fields):
        return self._add(name, **fields)

    def add_mesh_simple(self, name, vertices, faces, **fields):
        return self._add(name, vertices=vertices, faces=faces, **fields)

    def add_line_segments(self, name, points, colors, **fields):
        return self._add(name, points=points, **fields)


def bodies():
    from dual_flexiv_control.viser.rig_bodies import RigBodies

    scene = FakeScene()
    model = SimpleNamespace(
        chain=[SimpleNamespace(name="base_link"), SimpleNamespace(name="flange")],
        frames=[SimpleNamespace(name="/robot/right/measured/base_link"),
                SimpleNamespace(name="/robot/right/measured/base_link/flange")],
    )
    return RigBodies(SimpleNamespace(scene=scene), {"right": model, "left": model}), scene


def test_the_viewer_draws_the_cameras_where_the_calibration_puts_them(tmp_path):
    rig, scene = bodies()
    assert rig.box_count == len(rig_model.calibrated_mount_boxes(None))
    assert scene.added["/robot/mount_boxes/fill"].vertices.shape == (8 * rig.box_count, 3)

    in_base = np.eye(4)
    in_base[:3, 3] = 0.1, 0.2, 0.3
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"side": "right", "T_base_camera": in_base.tolist(),
                                "wrist_cameras": {"wrist_right": {}, "elbow": {}}}))
    assert rig.follow(str(path)) and not rig.follow(str(path))
    assert rig.drawn == ["static", "wrist_right"]
    frame = scene.added["/robot/camera_models/static"]
    np.testing.assert_allclose(frame.position, (rig_model.base_in_mount("right") @ in_base)[:3, 3])
    assert "/robot/camera_models/static/zed2i" in scene.added
    flange = "/robot/right/measured/base_link/flange/camera_models"
    assert f"{flange}/wrist_mount" in scene.added and f"{flange}/wrist_camera" in scene.added

    rig.set_visible("camera_models", False)
    assert not frame.visible and not scene.added[f"{flange}/wrist_mount"].visible
    assert scene.added["/robot/mount_boxes/fill"].visible
    rig.set_visible("mount_boxes", False)
    assert not scene.added["/robot/mount_boxes/edges"].visible

    # A file without camera poses removes the bodies; one that is gone does too.
    path.write_text(json.dumps({"side": "right"}))
    assert rig.follow(str(path)) and rig.drawn == [] and frame.removed
    assert "none" in rig.summary()


def test_a_goal_is_checked_against_the_planners_scene_without_planning(model):
    facade = planning(model)
    assert facade.clear("right", HOME) == (True, None)
    world = facade._world("right", obstacles=[])
    rng = np.random.default_rng(3)
    goal = next(q for q in (rng.uniform(model.lower, model.upper) for _ in range(5000))
                if not world.valid(q) and "static camera" in world.last_collision)
    ok, touching = facade.clear("right", goal)
    assert not ok and "static camera" in touching
    # A task box where the arm stands is part of the check too.
    flange = model.fk(HOME)
    box = {"pose": flange.tolist(), "size": [0.05, 0.05, 0.05], "name": "block"}
    ok, touching = facade.clear("right", HOME, obstacles=[box])
    assert not ok and "block" in touching


def test_the_gripper_meshes_answer_what_a_depth_point_would_touch(model):
    """One gripper model: the planner's GN01 meshes at the asked finger gap, for skills that
    choose a grip from depth points (no hand-made boxes)."""
    facade = planning(model)
    tcp = np.eye(4)
    tips = facade.gripper_vertices("right", tcp, width_m=0.05)
    # The fingertips are the deepest part, a few millimetres past the TCP.
    assert 0.0 < tips[:, 2].max() < 0.012
    # Opened wider, the parallel linkage lifts them.
    assert facade.gripper_vertices("right", tcp, width_m=0.1)[:, 2].max() < tips[:, 2].max()
    # Between the open fingers is free; at a finger is not.
    assert facade.gripper_touches("right", tcp, np.array([[0.0, 0.0, 0.0]]), width_m=0.05) == {}
    at_finger = facade.gripper_touches("right", tcp, np.array([[0.035, 0.0, 0.0]]), width_m=0.05)
    assert any("finger" in part for part in at_finger)
    # Closed, the same point is clear of the fingers.
    assert facade.gripper_touches("right", tcp, np.array([[0.035, 0.0, 0.0]]), width_m=0.0) == {}
    # The margin counts points just off a face.
    near = np.array([[0.0, 0.0, tips[:, 2].max() + 0.003]])
    assert facade.gripper_touches("right", tcp, near, width_m=0.0, margin_m=0.0) == {}
    assert facade.gripper_touches("right", tcp, near, width_m=0.0, margin_m=0.004)
