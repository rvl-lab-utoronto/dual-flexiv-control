"""The mesh collision scene (tools/mesh_collision): both arms as one Pinocchio model with hull geometry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pinocchio")

from dual_flexiv_control.tools import mesh_collision as mc  # noqa: E402
from dual_flexiv_control.tools import rig_model  # noqa: E402
from dual_flexiv_control.tools.kinematics import ArmKinematics  # noqa: E402

HOME = np.deg2rad([0, -40, 0, 90, 0, 40, 0])


@pytest.fixture(scope="module")
def arm():
    return ArmKinematics()


@pytest.fixture(scope="module")
def rig(arm):
    made = mc.RigCollision(arm, tools={"left": mc.Tool(), "right": mc.Tool()}, sides=("left", "right"))
    made.set_q("left", HOME)
    made.set_q("right", HOME)
    return made


def test_link_placements_match_the_arm_kinematics(rig, arm):
    import pinocchio as pin

    rng = np.random.default_rng(0)
    for q in rng.uniform(arm.lower, arm.upper, (20, arm.dof)):
        full = rig._vector({"right": q})
        pin.forwardKinematics(rig.model, rig.data, full)
        poses = arm.link_poses(q)
        for link in ("link3", "link7", arm.tip_link):
            jid, at = rig._link_at[("right", link)]
            np.testing.assert_allclose(rig.data.oMi[jid].homogeneous @ at,
                                       rig.base["right"] @ poses[link], atol=1e-12)


def test_the_other_arm_must_be_measured(arm):
    made = mc.RigCollision(arm, tools={}, sides=("left", "right"))
    with pytest.raises(mc.MeshCollisionError, match="no measured joint positions for the left arm"):
        made.check({"right": HOME})


def test_task_boxes_are_named_honour_ignore_links_and_go_away(rig, arm):
    link5 = arm.link_poses(HOME)["link5"]
    box = {"pose": link5.tolist(), "size": [0.05, 0.05, 0.05], "name": "tower"}
    world = mc.ArmCollisionWorld(rig, "right", boxes=[box])
    assert not world.valid(HOME)
    assert "tower" in world.last_collision and world.last_collision.startswith("right.")
    assert "tower" in world.coverage["static"] and world.coverage["task_boxes"] == 1
    assert mc.ArmCollisionWorld(rig, "left").valid(HOME)          # another arm's boxes are not its own
    assert mc.ArmCollisionWorld(rig, "right", boxes=[{**box, "ignore_links": ["link4", "link5", "link6"]}]
                                ).valid(HOME)
    assert mc.ArmCollisionWorld(rig, "right", boxes=[]).valid(HOME)


def test_task_box_clearance_is_per_call(rig, arm):
    pose = arm.link_poses(HOME)["link5"].copy()
    pose[2, 3] += 0.3
    box = {"pose": pose.tolist(), "size": [0.05, 0.05, 0.05], "name": "box"}
    assert mc.ArmCollisionWorld(rig, "right", boxes=[box], clearance_m=0.005).valid(HOME)
    assert not mc.ArmCollisionWorld(rig, "right", boxes=[box], clearance_m=0.2).valid(HOME)
    mc.ArmCollisionWorld(rig, "right", boxes=[])


def _nearest(made, name):
    """The right arm's distance to static object ``name`` at HOME."""
    import pinocchio as pin

    pin.updateGeometryPlacements(made.model, made.data, made.geom_model, made.geom_data,
                                 made._vector({"right": HOME}))
    return min(pin.computeDistance(made.geom_model, made.geom_data, k).min_distance
               for k, (a, b) in enumerate(made._pairs)
               if name in (made._static_name[a], made._static_name[b]))


def test_the_floor_holds_for_all_but_the_table_and_task_boxes(arm):
    """A table and a post the same 1 cm away: with a 2 cm floor only the post is too near."""
    pose = rig_model.base_in_mount("right") @ arm.link_poses(HOME)["link5"]
    pose[2, 3] += 0.3

    def build(floor, z):
        at = pose.copy()
        at[2, 3] = z
        made = mc.RigCollision(arm, tools={"right": mc.Tool()}, sides=("right",), clearance_m=0.005,
                               pedestal=False, floor_m=floor,
                               boxes=[(name, at, [0.05, 0.05, 0.05]) for name in ("table", "post")])
        made.set_q("right", HOME)
        return made

    z = pose[2, 3]
    for _ in range(3):           # lower both boxes until they are 1 cm from the arm
        z -= _nearest(build(0.0, z), "post") - 0.01
    assert _nearest(build(0.0, z), "post") == pytest.approx(0.01, abs=1e-3)
    assert build(0.0, z).check({"right": HOME})
    floored = build(0.02, z)
    assert not floored.check({"right": HOME}) and "post" in floored.last_collision
    margins = {}
    for k, (a, b) in enumerate(floored._pairs):
        if floored._pair_slot[k] >= 0:
            continue                                    # task boxes: checked below
        names = {floored._static_name[a], floored._static_name[b]} - {None}
        margins.setdefault(names.pop() if names else "self", set()).add(round(float(floored._margin[k]), 6))
    assert margins["table"] == {0.005} and margins["post"] == {0.02} and margins["self"] == {0.02}
    world = mc.ArmCollisionWorld(floored, "right", boxes=[{"pose": np.eye(4).tolist(), "size": [0.01] * 3}],
                                 clearance_m=0.005)
    assert {round(float(floored._margin[k]), 6) for k in np.flatnonzero(floored._pair_slot >= 0)} == {0.005}
    world.close()


def test_too_many_or_malformed_task_boxes_are_refused(rig):
    box = {"pose": np.eye(4).tolist(), "size": [0.1, 0.1, 0.1]}
    with pytest.raises(mc.MeshCollisionError, match="at most"):
        rig.set_boxes("right", [box] * 100)
    with pytest.raises(mc.MeshCollisionError, match="malformed"):
        rig.set_boxes("right", [{**box, "size": [0.1, 0, 0.1]}])
    rig.set_boxes("right", [])


def test_motion_is_certified_against_a_box_between_the_ends(rig, arm):
    """Both ends clear, the straight motion between them sweeps through the box."""
    a, b = HOME.copy(), HOME.copy()
    a[0], b[0] = -0.6, 0.6
    flange = arm.link_poses(HOME)[arm.tip_link]
    world = mc.ArmCollisionWorld(rig, "right", boxes=[{"pose": flange.tolist(), "size": [0.04] * 3, "name": "post"}])
    try:
        assert world.valid(a) and world.valid(b)
        assert not world.motion_clear(a, b) and "post" in world.last_collision
    finally:
        rig.set_boxes("right", [])


def test_the_mount_is_in_the_scene_without_any_calibration(rig):
    assert "pedestal" in rig.coverage["static"]
    assert rig.coverage["keep_out_volumes"] == 0
    assert set(rig.base) == {"left", "right"}
    np.testing.assert_allclose(rig.base["right"], rig_model.base_in_mount("right"))


def test_the_left_wrist_mount_is_the_right_one_turned_half_a_turn():
    """Its URDF (wrist_camera_left.urdf) places it; the left camera's calibration agrees (2026-12-10)."""
    from dual_flexiv_control.visualization import geometry

    library = mc.load_library()
    parts = {side: dict(mc.tool_parts(library, mc.Tool(gripper=False, wrist_camera=True), side))
             for side in ("left", "right")}
    for name in ("wrist camera bracket", "wrist camera"):
        right = np.concatenate(parts["right"][name])
        left = np.concatenate(parts["left"][name])
        np.testing.assert_allclose(left, right @ np.diag([-1.0, -1.0, 1.0]), atol=1e-12)
    np.testing.assert_allclose(geometry.wrist_camera_turn("right"), np.eye(4))
    assert geometry.wrist_camera_urdf("left").name == "wrist_camera_left.urdf"


def test_the_gripper_is_turned_half_a_turn_with_its_cable_stubs_on_the_port_side():
    """The GN01 is mounted turned 180 degrees (2026-12-10): its cable port, and the rigid cable
    stubs in it and in the flange, are on the flange's -y side with 75 mm of collision reach."""
    library = mc.load_library()
    parts = dict(mc.tool_parts(library, mc.Tool(gripper_width_m=0.05)))
    base = np.concatenate(mc._vertices(library["gn01/grav_base_link"]))
    np.testing.assert_allclose(np.concatenate(parts["gripper"]), base @ np.diag([-1.0, -1.0, 1.0]), atol=1e-12)
    for name, port_y in (("gripper cable stub", -0.042), ("flange cable stub", -0.049)):
        stub = np.concatenate(parts[name])
        assert stub[:, 1].max() < -0.025, name              # wholly on the -y side
        np.testing.assert_allclose(port_y - stub[:, 1].min(), 0.075, atol=1e-6, err_msg=name)
        np.testing.assert_allclose(np.ptp(stub[:, 0]), 0.024, atol=1e-6, err_msg=name)
    assert np.concatenate(parts["gripper cable stub"])[:, 2].min() > 0.0      # below the flange face
    assert np.concatenate(parts["flange cable stub"])[:, 2].max() < 0.0       # on link 7


def test_a_cable_stub_is_checked_against_the_rest_of_the_arm(arm):
    """Wrist folded back so link 5 meets the flange stub (found by a sweep of joints 6 and 7): not
    clear, and the stub is named; with the gripper and its stubs left off, the same pose is clear."""
    q = HOME.copy()
    q[5], q[6] = np.deg2rad(203), np.deg2rad(-142)
    with_stubs = mc.RigCollision(arm, tools={"right": mc.Tool(gripper_width_m=0.05)}, sides=("right",))
    assert not with_stubs.check({"right": q})
    assert "right.flange cable stub" in with_stubs.last_collision_details["bodies"]
    bare = mc.RigCollision(arm, tools={"right": mc.Tool(gripper=False)}, sides=("right",))
    assert bare.check({"right": q})


def test_every_hull_contains_the_real_surface_of_its_part():
    """The arm and gripper hulls hold the VISUAL shells, not only Flexiv's simplified collision
    meshes, which the real surface pokes up to 9 mm out of (found 2026-12-10)."""
    import importlib.util
    import json

    from scipy.spatial import ConvexHull

    from dual_flexiv_control.visualization import geometry

    spec = importlib.util.spec_from_file_location(
        "build_collision_hulls", Path(__file__).parents[1] / "scripts" / "build_collision_hulls.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    bodies = json.loads((geometry.ASSETS / "collision_hulls.json").read_text())["bodies"]
    worst = {}
    for prefix, urdf in (("", build.URDF_DIR / "Rizon4s.urdf"), ("gn01/", build.URDF_DIR / "grav_gn01.urdf")):
        for link, entry in build.urdf_bodies(urdf).items():
            if not entry["visual"]:
                continue
            assert prefix + link in bodies, f"{prefix + link} has a visual mesh but no hull"
            points = np.vstack([m.vertices for m, _ in entry["visual"]])
            out = np.full(len(points), np.inf)
            for hull in bodies[prefix + link]["hulls"]:
                eq = ConvexHull(np.asarray(hull["vertices"])).equations
                out = np.minimum(out, (points @ eq[:, :3].T + eq[:, 3]).max(axis=1))
            worst[prefix + link] = float(out.max())
    assert max(worst.values()) < 1e-4, {k: round(v * 1e3, 1) for k, v in worst.items() if v >= 1e-4}
