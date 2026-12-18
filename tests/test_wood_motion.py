"""Offline motion trials using real arm kinematics, collision meshes and calibration.

The simulated joints follow each command exactly. Contact and grip feedback
are scripted. These tests establish feasibility and feedback handling only.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dfc_skill_server.rig import Rig
from dual_flexiv_control.policy.code import load_skill_library

SITE = np.array([-0.011, 0.529, 0.0])
COLUMNS = ((0.240, 0.740), (0.170, 0.570), (0.145, 0.400))
PATCH = {"center": np.array([*COLUMNS[1], 0.015]), "stage": True, "yaw": np.pi/2}


@pytest.fixture
def scene():
    skills = load_skill_library()
    if "wood_transfer" not in skills.names():
        pytest.skip("select the wood candidate with DFC_SKILLS_DIR")
    root = Path(__file__).resolve().parents[1] / "runtime" / "calibrations"
    if not (root / "static_stereo.json").exists():
        pytest.skip("local bimanual calibration required")
    cal = json.loads((root / "static_stereo.json").read_text())
    cal["block_size_m"] = [0.15, 0.05, 0.03]
    rig = Rig.from_config("bimanual", ["left", "right"], task="wooden_jenga_handoff",
                          parameters=cal, skills=skills)
    assert Path(rig.workspace_file).resolve() == root / "static_stereo.json"
    robot = rig.robot(rig.home)
    robot.chunk_steps = 1
    obs = {"observation.state": rig.pack_q(rig.home), "observation.wrench.left": np.zeros(6),
           "observation.wrench.right": np.zeros(6), "observation.gripper.left": 0.0,
           "observation.gripper.right": 0.10, "observation.gripper_force.right": -1.375}
    robot._observe(obs)
    return SimpleNamespace(cal=cal, rig=rig, robot=robot, skills=skills, obs=obs, report={}, rows=0)


def tower(layers=7):
    xy = np.linspace(-0.075, 0.075, 21)
    z = np.linspace(0.001, layers * 0.03, 31)
    grid = np.stack(np.meshgrid(xy, xy), axis=-1).reshape(-1, 2)
    top = np.column_stack((grid, np.full(len(grid), z[-1])))
    wall = np.stack(np.meshgrid(xy, z), axis=-1).reshape(-1, 2)
    sides = np.vstack([np.column_stack((np.full(len(wall), x), wall)) for x in (-0.075, 0.075)])
    return SITE + np.vstack((sides, sides[:, [1, 0, 2]], top))


def staged_stacks(counts):
    """Sample occupied volumes for each of the three temporary columns."""
    blocks = []
    for n, (x, y) in zip(counts, COLUMNS):
        if n:
            box = np.meshgrid(np.linspace(-0.025, 0.025, 7), np.linspace(-0.075, 0.075, 17),
                              np.linspace(0.006, 0.03 * n, 4 * n))
            blocks.append(np.stack(box, axis=-1).reshape(-1, 3) + [x, y, 0])
    return blocks


def simulate(s, move, arm="right", width=0.045, feedback=None):
    other = "right" if arm == "left" else "left"
    previous = s.rig.home[arm]
    for _ in range(12000):
        try:
            commands = s.rig.layout.split(next(move))
        except StopIteration as done:
            return done.value
        q = {side: cmd[s.rig.layout.field(side)] for side, cmd in commands.items()}
        assert np.max(np.abs(previous - q[arm])) <= s.robot.dt
        assert np.max(np.abs(s.rig.home[other] - q[other])) < 1e-7
        assert commands["left"]["gripper"] == 1
        previous = q[arm]
        s.rows += 1
        s.obs["observation.state"] = s.rig.pack_q(q)
        gap = 0.1 * (1 - commands["right"]["gripper"])
        holding = s.report.get("phase") in ("grasp", "pull", "lift", "carry", "place") and gap < width
        s.obs["observation.gripper.right"] = width if holding else gap
        s.obs["observation.gripper_force.right"] = 24.8 if holding else -1.375
        if feedback:
            feedback(s, q)
        s.robot._observe(s.obs)
    pytest.fail("motion failed to terminate")


def player(slot=1, out=0.030):
    return {"center": SITE + [out, slot * 0.052, 0.105], "yaw": 0, "overhang_m": out-0.002,
            "face": "flat", "take": True, "clear": False}


def move_to(s, src, dst, points):
    return s.skills.wood_transfer(s.robot, s.cal, src, dst, points, s.report)


@pytest.mark.parametrize("load", [0.0, 0.6, 3.0])
def test_push_only_reports_contact_stroke_after_a_clean_return(scene, load):
    s = scene
    world = np.linalg.inv(s.skills.wood_frame(s.robot, s.cal))
    left = world @ np.linalg.inv(s.robot.base_pose("right")) @ s.robot.base_pose("left")
    src = player(out=0)

    def feedback(s, q):
        tcp = left @ s.robot.kinematics.fk("left", q["left"], tool=s.cal["T_flange_tcp"])
        hit = tcp[0, 3] + 0.0093 >= src["center"][0] - 0.075
        s.obs["observation.wrench.left"][0] = load if hit else 0

    move = s.skills.wood_push(s.robot, s.cal, src, 0.030, s.report)
    result = simulate(s, move, "left", feedback=feedback)
    assert s.report["contact"] == bool(load)
    assert s.report["peak_n"] == pytest.approx(load)
    if load == 0.6:
        assert result == pytest.approx(0.030, abs=0.001)
    else:
        assert result is None
    np.testing.assert_allclose(s.robot.q("left"), s.rig.home["left"], atol=1e-7)


def test_push_requires_a_measured_closed_left_gripper(scene):
    s = scene
    s.obs.pop("observation.gripper.left")
    s.robot._observe(s.obs)
    move = s.skills.wood_push(s.robot, s.cal, player(out=0), 0.030, s.report)
    assert simulate(s, move, "left") is None
    assert s.rows == 0 and "missing left gripper" in s.report["why"]


@pytest.mark.parametrize("slot,out,yaw", [(1, 0.030, 0), (-1, 0.027, 0), (1, 0.040, np.pi/2)])
def test_protruding_end_take_and_top_release(scene, slot, out, yaw):
    s = scene
    target = {"center": SITE + [0, 0, 0.225], "yaw": yaw}
    assert simulate(s, move_to(s, player(slot, out), target, tower())), s.report
    assert s.report["status"] == "placed"
    assert s.robot.grip_force_limits["right"] is None
    np.testing.assert_allclose(s.robot.q("right"), s.rig.home["right"], atol=1e-7)


def test_reset_zero_gap_releases_above_neighbor(scene):
    s = scene
    src = {"center": [0.24, 0.44, 0.015], "yaw": 0.1, "face": "flat", "clear": True}
    dst = {"center": SITE + [0, 0.05, 0.225], "adjacent": True, "yaw": 0.0}
    x, y = np.meshgrid(np.linspace(-0.075, 0.075, 20), np.linspace(-0.025, 0.025, 10))
    neighbor = SITE + np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 0.240)))
    assert simulate(s, move_to(s, src, dst, np.vstack((tower(), neighbor)))), s.report
    assert s.report["release_gap_m"] == pytest.approx(0.034)


def test_stage_side_block_for_later_visual_regrasp(scene):
    s = scene
    src = {"center": [0.14, 0.424, 0.025], "yaw": 0.1, "face": "side", "clear": True}
    camera = np.linalg.inv(s.cal["T_base_camera"]) @ s.skills.wood_frame(s.robot, s.cal)
    top = np.array([PATCH["center"] + [-y, x, 0.015]
                    for x in (-0.075, 0.075) for y in (-0.025, 0.025)])
    projected = (top @ camera[:3, :3].T + camera[:3, 3]) @ np.asarray(s.cal["K"]).T
    pixels = projected[:, :2] / projected[:, 2:]
    assert np.all(projected[:, 2] > 0)
    assert np.all((pixels > 5) & (pixels < np.asarray(s.cal["image_size"]) - 5))
    assert simulate(s, move_to(s, src, PATCH, tower()), width=0.026), s.report
    assert s.report["status"] == "staged"


@pytest.mark.parametrize("layer,observed,column,counts", [
    (8, 0.028, 0, [0, 0, 0]),
    (7, 0.028, 0, [1, 0, 0]),
    (6, 0.028, 1, [2, 2, 0]),
    (5, 0.028, 2, [2, 4, 1]),
    (7, None, 0, [1, 0, 0]),
])
def test_unstack_only_regrasps_a_verified_tip(scene, layer, observed, column, counts):
    s = scene
    src = s.skills.wood_target(SITE, 0, layer, 1, s.cal["block_size_m"], gap_m=0.002)
    src.update(unstack=True, clear=True, layer=layer, slot=1, gap_m=0.002)

    def verify(robot, cal, source, verified):
        np.testing.assert_allclose(robot.q("right"), s.rig.home["right"], atol=1e-7)
        verified["points"] = points.copy()
        return observed

    s.skills.wood_verify_tip = verify
    dst = dict(PATCH, center=[*COLUMNS[column], 0.03 * (counts[column] + 0.5)])
    points = np.vstack([tower(layer), *staged_stacks(counts)])
    move = move_to(s, src, dst, points)
    if observed is None:
        with pytest.raises(RuntimeError, match="not verified"):
            simulate(s, move)
        assert not s.report["retry_safe"]
    else:
        assert simulate(s, move), s.report
        assert s.report["slide_m"] == observed
        assert s.report["release_gap_m"] == pytest.approx(0.007)


@pytest.mark.parametrize("blocked", [True, False])
def test_post_slide_failure_never_retries(scene, blocked):
    s = scene
    src = s.skills.wood_target(SITE, 0, 7, 1, s.cal["block_size_m"], gap_m=0.002)
    src.update(unstack=True, clear=True, gap_m=0.002)

    def verify(robot, cal, source, verified):
        obstruction = PATCH["center"] + [0, 0, 0.007]
        verified["points"] = np.vstack([tower(), obstruction]) if blocked else tower()
        return 0.028

    s.skills.wood_verify_tip = verify
    move = move_to(s, src, PATCH, tower())
    if blocked:
        with pytest.raises(RuntimeError, match="carried block"):
            simulate(s, move)
    else:
        assert not simulate(s, move, width=0.0)
        assert s.report["status"] == "missed"
    assert not s.report["retry_safe"]


@pytest.mark.parametrize("column,counts,layer", [(1, [2, 4, 4], 4), (2, [2, 3, 4], 5), (0, [2, 2, 2], 6)])
def test_return_from_staged_columns(scene, column, counts, layer):
    s = scene
    src = dict(face="flat", clear=True, yaw=np.pi/2, center=[*COLUMNS[column], 0.03*(counts[column]-0.5)])
    dst = s.skills.wood_target(SITE, 0, layer, int(layer == 4), s.cal["block_size_m"], gap_m=0.002)
    dst["adjacent"] = layer == 4
    points = np.vstack([tower(layer-1), *staged_stacks(counts)])
    assert simulate(s, move_to(s, src, dst, points)), s.report
    assert s.report["status"] == "placed"


def test_short_protrusion_or_occupied_grasp_refused_before_first_row(scene):
    s = scene
    assert not simulate(s, move_to(s, player(out=0.023), PATCH, tower()))
    assert s.rows == 0 and s.report["status"] == "refused"
    src = {"center": SITE + [0, 0, 0.195], "yaw": np.pi/2, "clear": True, "face": "flat"}
    assert not simulate(s, move_to(s, src, PATCH, tower()))
    assert s.rows == 0 and "obstructed" in s.report["why"]


@pytest.mark.parametrize("fault", ["wrench", "grip", "lost"])
def test_midflight_sensor_fault_is_terminal(scene, fault):
    s = scene

    def inject(s, q):
        if s.report["phase"] == "lift":
            if fault == "wrench":
                s.obs.pop("observation.wrench.right")
            elif fault == "grip":
                s.obs.pop("observation.gripper_force.right")
            else:
                s.obs["observation.gripper_force.right"] = -1.0

    move = move_to(s, player(), {"center": SITE + [0, 0, 0.225], "yaw": 0.0}, tower())
    with pytest.raises(RuntimeError, match="transfer aborted"):
        simulate(s, move, feedback=inject)
    assert not s.report["retry_safe"]
