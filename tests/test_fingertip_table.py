"""Check the scope of the fingertip clearance on the actual GN01 hulls."""

import numpy as np
import pytest

pytest.importorskip("pinocchio")

from dual_flexiv_control.tools import mesh_collision, rig_model
from dual_flexiv_control.tools.kinematics import ArmKinematics

SIDES = ("left", "right")
TIPS = {f"{side}.gripper {finger} finger tip" for side in SIDES for finger in SIDES}


@pytest.fixture(scope="module")
def arm():
    return ArmKinematics()


def _margins(rig):
    """Group all hull pairs by body, checking what the collision engine receives."""
    names = [g.name.split("#")[0] for g in rig.geom_model.geometryObjects]
    margins = {}
    for k, (a, b) in enumerate(rig._pairs):
        pair = frozenset((names[a], names[b]))
        assert rig.geom_data.collisionRequests[k].security_margin == rig._margin[k], pair
        margins.setdefault(pair, set()).add(rig._margin[k])
    return margins


@pytest.mark.parametrize("floor_m", [0., .020])
def test_only_the_four_fingertips_get_the_table_override(arm, floor_m):
    camera = np.eye(4)
    camera[2, 3] = 1.
    scene = {"side": "right", "T_base_camera": camera, "wrist_camera_sides": SIDES,
             "table": [(np.eye(4), [1.6, .96, .1])]}

    def build(**kwargs):
        rig = mesh_collision.rig_for_scene(
            arm, scene, sides=SIDES, clearance_m=.005, floor_m=floor_m, task_box_slots=1, **kwargs,
        )
        # The caller can name a task box "table". It still gets its own clearance.
        box = {"name": "table", "pose": np.eye(4), "size": [.1] * 3}
        for side in SIDES:
            rig.set_boxes(side, [box], clearance_m=.009)
        return rig

    baseline = build()
    changed = build(fingertip_table_clearance_m=.002)
    assert "fingertip_table_clearance_m" not in baseline.coverage
    assert baseline.coverage["clearance_m"] == .005
    assert changed.coverage == {**baseline.coverage, "fingertip_table_clearance_m": .002}
    np.testing.assert_array_equal(changed._pairs, baseline._pairs)
    expected = _margins(baseline)
    for tip in TIPS:
        pair = frozenset((tip, "table"))
        assert expected[pair] == {.005}
        expected[pair] = {.002}
    assert _margins(changed) == expected

    # Ensure the comparison above actually included these protected pairs.
    ordinary = max(.005, floor_m)
    for side, other in (("right", "left"), ("left", "right")):
        tip = f"{side}.gripper left finger tip"
        assert expected[frozenset((tip, f"{side} task box 0"))] == {.009}
        assert expected[frozenset((tip, "static camera"))] == {ordinary + rig_model.CAMERA_PAD_M}
        for partner in ("pedestal", f"{other}.link5", f"{other}.wrist camera"):
            assert expected[frozenset((tip, partner))] == {ordinary}
        for part in ("gripper", "gripper left finger mount", "wrist camera", "link7"):
            assert expected[frozenset((f"{side}.{part}", "table"))] == {.005}


@pytest.mark.parametrize("floor_exempt, tip_gap", [(("table",), .003), ((), .005)])
def test_table_floor_and_padding_still_apply_to_the_fingertips(arm, floor_exempt, tip_gap):
    rig = mesh_collision.RigCollision(
        arm, sides=("right",), tools={"right": mesh_collision.Tool()},
        boxes=[("table", np.eye(4), [1.6, .96, .1])], static_margins={"table": .001},
        clearance_m=.005, fingertip_table_clearance_m=.002, floor_m=.004, floor_exempt=floor_exempt,
    )
    margins = _margins(rig)
    assert margins[frozenset(("right.gripper right finger tip", "table"))] == {tip_gap}
    assert margins[frozenset(("right.gripper right finger mount", "table"))] == {.006}


@pytest.mark.parametrize("gap", [0., -.001, np.inf, np.nan])
def test_mesh_rejects_invalid_fingertip_clearance(arm, gap):
    with pytest.raises(mesh_collision.MeshCollisionError, match="fingertip_table_clearance_m"):
        mesh_collision.RigCollision(arm, tools={}, fingertip_table_clearance_m=gap)
