import numpy as np

from dual_flexiv_control.real2sim import tower_world


def test_a_program_is_handed_a_camera_place_that_is_a_little_wrong_and_the_same_wrong_for_a_seed():
    parameters = {"T_base_camera": np.eye(4).tolist(), "side": "right"}
    one, again, other = (tower_world.miscalibrated(parameters, seed) for seed in (3, 3, 4))
    assert one == again and one != other
    assert parameters["T_base_camera"] == np.eye(4).tolist()   # the truth the world is built from is left alone
    for believed in (one, other):
        error = np.array(believed["T_base_camera"])
        shift, turn = np.linalg.norm(error[:3, 3]), np.degrees(np.arccos((np.trace(error[:3, :3]) - 1) / 2))
        assert 0 < shift <= tower_world.CAMERA_ERROR[0] * 3 ** .5 and 0 < turn <= tower_world.CAMERA_ERROR[1] + 1e-6
        assert {k: v for k, v in believed.items() if k != "T_base_camera"} == {"side": "right"}
