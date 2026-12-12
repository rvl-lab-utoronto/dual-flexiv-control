"""The rig's camera models and the one back-projection of depth (camera_geometry)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from dual_flexiv_control import camera_geometry as cg

K = [[387.7, 0.0, 322.6], [0.0, 387.7, 237.2], [0.0, 0.0, 1.0]]


def pose(x, y, z, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    return [[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


RIG = {
    "side": "right", "left_camera": "static_left", "right_camera": "static_right",
    "image_size": [1280, 720], "K": [[989.7, 0, 640.0], [0, 989.7, 360.0], [0, 0, 1]],
    "baseline_m": 0.12, "T_base_camera": pose(0.1, -0.4, 0.5, 0.3),
    "wrist_cameras": {
        "wrist_right": {"T_flange_camera": pose(0.07, 0.0, 0.05), "hfov_deg": 79.07,
                        "principal_point": [322.6, 237.2]},
        "wrist_left": {"T_flange_camera": pose(-0.07, 0.0, 0.05, math.pi), "hfov_deg": 79.5},
    },
    "T_flange_tcp": pose(0.0, 0.0, 0.19),
}


def test_the_rig_file_places_the_static_and_each_wrist_camera():
    models = cg.cameras_from(RIG)
    assert set(models) == {"static", "wrist_right", "wrist_left"}
    static, right, left = models["static"], models["wrist_right"], models["wrist_left"]
    assert static.side == "right" and not static.on_arm and static.image_size == (1280, 720)
    assert right.on_arm and right.side == "right" and left.side == "left"
    assert left.principal_point is None                                   # none given: image centre
    # The factory field of view and lens centre give the calibrated K at 640 x 480.
    np.testing.assert_allclose(right.intrinsics((480, 640)), K, atol=0.1)
    # A calibrated K follows the image size it is used at.
    np.testing.assert_allclose(static.intrinsics((360, 640))[:2], np.array(RIG["K"])[:2] / 2)
    with pytest.raises(cg.CameraGeometryError, match="flange"):
        right.pose()
    flange = np.array(pose(0.3, 0.2, 0.4, 0.5))
    np.testing.assert_allclose(right.pose(flange), flange @ np.array(RIG["wrist_cameras"]["wrist_right"]["T_flange_camera"]))


@pytest.mark.parametrize("entry, why", [
    ({"T_flange_camera": [[1, 0], [0, 1]], "hfov_deg": 80.0}, "T_flange_camera"),
    ({"T_flange_camera": pose(0, 0, 0), "hfov_deg": 80.0, "principal_point": "bad"}, "wrist_left"),
    ({"T_flange_camera": pose(0, 0, 0)}, "K or hfov_deg"),
    ({"hfov_deg": 80.0}, "missing"),
])
def test_one_bad_camera_entry_makes_the_whole_file_unusable(entry, why):
    bad = dict(RIG, wrist_cameras=dict(RIG["wrist_cameras"], wrist_left=entry))
    with pytest.raises(cg.CameraGeometryError, match=why):
        cg.cameras_from(bad)


def test_back_projection_is_the_inverse_pinhole_with_mask_stride_and_range():
    rng = np.random.default_rng(0)
    depth = rng.uniform(0.1, 2.0, (12, 16)).astype(np.float32)
    depth[0, 1], depth[3, 3] = np.nan, 0.0
    skewed = np.array([[10.0, 0.4, 7.5], [0.0, 11.0, 5.5], [0.0, 0.0, 1.0]])
    mask = rng.uniform(size=depth.shape) > 0.3
    points, (rows, cols) = cg.back_project(depth, skewed, mask, stride=2, near_m=0.2, far_m=1.8)
    expected = np.linalg.inv(skewed) @ np.stack([cols, rows, np.ones(len(rows))]) * depth[rows, cols]
    np.testing.assert_allclose(points, expected.T, rtol=1e-6)
    keep = np.zeros(depth.shape, bool)
    keep[::2, ::2] = True
    keep &= mask & np.isfinite(depth) & (depth > 0.2) & (depth <= 1.8)
    assert set(zip(rows, cols)) == set(zip(*np.nonzero(keep)))
    with pytest.raises(cg.CameraGeometryError):
        cg.back_project(depth, skewed, mask[:3])


def test_the_skills_pixels_to_base_is_the_same_projection():
    from dual_flexiv_control.policy.code import load_skill_library

    try:
        skills = load_skill_library()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no skill library: {exc}")
    if "pixels_to_base" not in skills.names():
        pytest.skip("the skill library has no pixels_to_base")
    model = cg.cameras_from(RIG)["wrist_right"]
    depth = np.random.default_rng(1).uniform(0.1, 0.6, (480, 640)).astype(np.float32)
    mask = np.zeros(depth.shape, bool)
    mask[100:300:7, 50:600:11] = True
    flange = np.array(pose(0.3, 0.2, 0.4, 0.5))
    view = model.view(depth.shape, flange)
    theirs = skills.pixels_to_base(view, depth, mask)
    camera, _ = cg.back_project(depth, view["K"], mask)
    np.testing.assert_allclose(theirs, cg.transform_points(view["T_base_camera"], camera), atol=1e-9)


def test_the_program_robot_places_cameras_from_its_launch_calibration():
    from dual_flexiv_control.layout import DFCStateActionLayout
    from dual_flexiv_control.policy.code import CodePolicyError, Robot
    from dual_flexiv_control.session import compose_config
    from dual_flexiv_control.tools.kinematics import ArmKinematics

    layout = DFCStateActionLayout.from_arms(compose_config(["rig=right_wrist"]).arms, ["q"], ["right"])
    robot = Robot(layout, {"right": layout.state_slice("right", "q")}, {}, 20.0)
    q = np.deg2rad([10, -30, 5, 90, 0, 40, 20])
    robot._observe({"observation.state": q.astype(np.float32)})
    robot.parameters = dict(RIG)        # what the skill server read from the rig file at launch
    view = robot.camera_model("wrist_right", np.zeros((480, 640)))
    expected = ArmKinematics().fk(q) @ np.array(RIG["wrist_cameras"]["wrist_right"]["T_flange_camera"])
    np.testing.assert_allclose(view["T_base_camera"], expected, atol=1e-6)
    np.testing.assert_allclose(view["K"], K, atol=0.1)
    assert view["image_size"] == [640, 480]
    np.testing.assert_allclose(robot.camera_model("static")["T_base_camera"], RIG["T_base_camera"])
    assert robot.camera_model("static")["image_size"] == [1280, 720]
    with pytest.raises(CodePolicyError, match="no calibration"):
        robot.camera_model("wrist_middle")


def test_calibration_lives_only_in_the_rig_file(tmp_path):
    from dual_flexiv_control import rig_calibration as rc

    path = tmp_path / "static_stereo.json"
    path.write_text(json.dumps(RIG))
    calibration = rc.read(path)
    task = {"block_size_m": [0.075, 0.025, 0.015], "jenga": {"layers": 18}}
    assert rc.compose(calibration, task) == {**RIG, **task}
    for key in ("T_base_camera", "wrist_cameras", "T_flange_tcp", "table"):
        with pytest.raises(rc.CalibrationError, match=key):
            rc.compose(calibration, dict(task, **{key: RIG.get(key, {})}))
    # Any fault in the rig file: nothing is read from it.
    path.write_text(json.dumps(dict(RIG, wrist_cameras={"wrist_left": {"hfov_deg": 80.0}})))
    with pytest.raises(rc.CalibrationError, match="wrist_left"):
        rc.read(path)
    path.write_text(json.dumps({k: v for k, v in RIG.items() if k != "T_flange_tcp"}))
    with pytest.raises(rc.CalibrationError, match="T_flange_tcp"):
        rc.read(path)
    path.write_text("{")
    with pytest.raises(rc.CalibrationError, match="cannot read"):
        rc.read(path)
