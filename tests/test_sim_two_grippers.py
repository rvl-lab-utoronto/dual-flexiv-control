"""The simulated rig's options: a jaw on each arm, wrist cameras, contact in the wrench."""
import numpy as np

from dual_flexiv_control.real2sim import tower_world
from dual_flexiv_control.real2sim.dynamics import ArmDynamics
from dual_flexiv_control.real2sim.table_backend import world_options
from dual_flexiv_control.tools.kinematics import ArmKinematics

from test_tower_block_masks import HEIGHT, _depth, _parameters, _pose

INTERFACE = {"cameras": {
    "static": {"placement": "static", "width": 1280, "height": 720},
    "wrist_left": {"placement": "wrist_left", "width": 640, "height": 480},
    "wrist_right": {"placement": "wrist_right", "width": 640, "height": 480}}}


def test_the_table_builds_only_the_wrist_cameras_a_launch_lists():
    options = world_options(INTERFACE, ["cam/static/left", "cam/static/depth", "cam/wrist_right/depth"], ["left", "right"])
    assert options == {"jaws": ["left", "right"], "wrists": {"wrist_right": {"side": "right", "size": [640, 480]}}}
    assert world_options(INTERFACE) == {"jaws": None, "wrists": {}}


def test_a_wrist_camera_takes_its_pose_and_field_of_view_from_the_calibration():
    pose = np.eye(4)
    pose[:3, 3] = [0.07, 0., 0.08]
    parameters = {"wrist_cameras": {"wrist_right": {"T_flange_camera": pose.tolist(), "hfov_deg": 90.,
                                                    "principal_point": [322.6, 237.2]}}}
    camera = tower_world.wrist_camera(parameters, "wrist_right", "right", [640, 480])
    assert camera["side"] == "right" and camera["T_flange_camera"] == pose.tolist()
    np.testing.assert_allclose(camera["K"], [[320., 0., 322.6], [0., 320., 237.2], [0., 0., 1.]])


def test_a_set_with_stereo_depth_builds_each_wrist_cameras_second_imager_one_baseline_to_its_right():
    options = world_options(INTERFACE, ["cam/wrist_right/depth"], ["right"], pairs=True)
    assert options["wrists"] == {"wrist_right": {"side": "right", "size": [640, 480], "pair": True}}
    pose = np.eye(4)
    pose[:3, :3] = [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]     # the camera's x axis is the flange's y
    pose[:3, 3] = [0.07, 0., 0.08]
    parameters = {**_parameters(), "side": "right", "wrist_cameras": {"wrist_right": {
        "T_flange_camera": pose.tolist(), "hfov_deg": 90., "principal_point": [322.6, 237.2]}}}
    built = tower_world.world_spec(parameters, [], **options)["wrist_cameras"]
    right = built["wrist_right" + tower_world.WRIST_RIGHT_IMAGER]
    assert right["K"] == built["wrist_right"]["K"] and right["side"] == "right"
    np.testing.assert_allclose(np.array(right["T_flange_camera"])[:3, 3], [0.07, tower_world.WRIST_BASELINE_M, 0.08])
    without = tower_world.world_spec(parameters, [], **world_options(INTERFACE, ["cam/wrist_right/depth"], ["right"]))
    assert list(without["wrist_cameras"]) == ["wrist_right"]


def test_masks_for_another_camera_use_its_own_pose_and_intrinsics():
    lying = [(0.05, -0.03, 0.4)]
    depth = _depth(lying)
    parameters = _parameters()
    camera = np.array(parameters["T_base_camera"])          # the same camera, handed over as "another" one
    own = tower_world.block_masks(parameters, [_pose(*b) for b in lying], depth)
    given = tower_world.block_masks({"block_size_m": parameters["block_size_m"]}, [_pose(*b) for b in lying], depth,
                                    K=parameters["K"], camera=camera)
    assert own.sum() > 1000 and np.array_equal(own, given)
    moved = camera.copy()
    moved[0, 3] += 0.10          # told it stands 10 cm further along x: the block is 80 pixels the other way
    there = tower_world.block_masks({"block_size_m": parameters["block_size_m"]}, [_pose(*b) for b in lying], depth,
                                    K=parameters["K"], camera=moved)
    shift = np.nonzero(there[0])[1].mean() - np.nonzero(own[0])[1].mean()
    assert abs(shift + 0.10 * 400. / HEIGHT) < 8


def test_the_contact_worked_back_from_joint_torques_is_the_one_that_was_put_in():
    kin = ArmKinematics()
    grasp = np.eye(4)
    grasp[2, 3] = 0.19
    table_from_base = np.eye(4)
    table_from_base[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    arm = ArmDynamics("right", kin, grasp, table_from_base, 0.01)
    q = np.array([0.3, -0.6, -0.2, 1.9, 0.1, 0.9, -0.4])
    dq, ddq = np.zeros(7), np.zeros(7)
    flange = kin.fk(q)
    put_in = np.array([1.5, -2.0, 6.0, 0.2, -0.1, 0.05])
    external = arm.sample(q, dq, ddq, flange, put_in)["tau_ext"]
    # Standing still with gravity compensated, the motor holds against the contact alone.
    np.testing.assert_allclose(arm.contact(q, dq, ddq, flange, -external), put_in, atol=1e-6)
    np.testing.assert_allclose(arm.contact(q, dq, ddq, flange, np.zeros(7)), np.zeros(6), atol=1e-9)
