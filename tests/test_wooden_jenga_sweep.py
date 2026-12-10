"""The one-visit Jenga round (cijntje-skills: skills/jenga_sweep.py, programs/wooden_jenga_sweep.py).

The simulated tower, arm, planner and force reading are those of
test_jenga_round. The arm works on the tower's flank: the face where layers 2
and 4 show their block ends, which the simulated camera cannot see, so the
look is taken from the world itself.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

import test_jenga_round as jr
from dual_flexiv_control.policy.code import PROGRAMS_DIR, compile_program, load_skill_library
from dual_flexiv_control.session import compose_config
from test_jenga_round import HOME_Q, RATE_HZ, THICK, WIDTH, Tower, layout, no_mount  # noqa: F401
from test_jenga_stack_policy import CALIBRATION

PROGRAM = '''
def run(robot):
    p = robot.parameters
    report = robot.results.setdefault("jenga", {})
    yield from skills.jenga_sweep_round(
        robot, p["side"], p, p["block_size_m"], p["T_flange_tcp"], look=p["look"],
        gripper_width=p.get("gripper_width"), report=report, **p.get("jenga", {}))
'''
#: Layers whose ends show on the flank, as zero-based rows.
ROWS = [1, 3]
TOOL = np.asarray(CALIBRATION["T_flange_tcp"], dtype=float)


def tool_box(center, size):
    """A flange-frame box given in the tool frame (z along the fingers, 0 at their tips)."""
    pose = np.eye(4)
    pose[:3, 3] = center
    return {"pose": (TOOL @ pose).tolist(), "size": list(size)}


#: The rig's gripper in outline: closed fingers, body, and the wrist camera with
#: its mount out to one side of the body (tool -y), as on the right arm.
BOXES = [tool_box((0, 0, -0.035), (0.03, 0.018, 0.09)),
         tool_box((0, 0, -0.134), (0.10, 0.09, 0.12)),
         tool_box((0, -0.085, -0.16), (0.08, 0.06, 0.10))]
RIG = {**jr.PARAMETERS, "tool_boxes": BOXES}


@pytest.fixture(scope="module")
def skills():
    return load_skill_library()


def flank_view(skills, layout, world, before=None):  # noqa: F811
    """The tower framed for the flank its even layers point at.

    ``slot`` s of the view is the world's slot -s: the view's across axis is
    the camera view's away axis reversed.
    """
    left, _ = world.images()
    depth = world.stereo(left, left, focal_length_px=CALIBRATION["K"][0][0],
                         baseline_m=CALIBRATION["baseline_m"])
    valid = depth.valid & np.isfinite(depth.depth_m)
    known = None
    if before is not None:
        valid = skills.jenga_hide_far_side(jr.PARAMETERS, depth.depth_m, valid, before)
        known = [not end for end in before["end_on"]]
    front = skills.jenga_tower_from_depth(jr.PARAMETERS, left, depth.depth_m, valid, jr.SIZE,
                                          end_on=known)
    away = np.asarray(front["across"], dtype=float)
    slots = []
    for layer in range(1, front["layers"] + 1):
        if layer % 2:
            slots.append([None, None, None])
            continue
        row = []
        for slot in (-1, 0, 1):
            block = next((b for b in world.blocks if (b["layer"], b["slot"]) == (layer, -slot)),
                         None)
            row.append(False if block is None or world.moved(block) > 0.015 else True)
        slots.append(row)
    return dict(front, away=away, across=np.cross(front["up"], away),
                end_on=[not end for end in front["end_on"]], slots=slots, approach="flank")


def high_look(skills, layout, world, rise):  # noqa: F811
    """A look that puts the tower ``rise`` higher than it stands, as the rig's cameras did."""
    def look(before):
        hide = before and dict(before, center=before["center"] - before["up"] * rise)
        view = flank_view(skills, layout, world, hide)
        return dict(view, center=view["center"] + view["up"] * rise)
    return look


def play(layout, world, skills, *, options=None, width=None, look=None, **kwargs):  # noqa: F811
    make = jr.make_robot

    def make_robot(layout, world):
        robot = make(layout, world)
        robot.parameters["look"] = look or (lambda before: flank_view(skills, layout, world, before))
        robot.parameters["tool_boxes"] = BOXES
        if width is not None:
            robot.parameters["gripper_width"] = width
        return robot

    jr.make_robot = make_robot
    try:
        return jr.rollout(layout, world, source=PROGRAM, max_rows=30000,
                          options={"allowed_rows": ROWS, **(options or {})}, **kwargs)
    finally:
        jr.make_robot = make


def world_block(world, entry):
    return world.block(entry["layer"], -entry["slot"])


def felt(report):
    return [entry for entry in report["tests"] if "skipped" not in entry]


def test_every_block_of_the_face_is_felt_in_one_visit_and_the_loosest_pushed(layout, skills):  # noqa: F811
    world = Tower(friction=0.6)
    world.block(4, 1)["friction"] = 0.3
    report, rows, error, q = play(layout, world, skills)
    assert error is None, error
    assert report["status"] == "pushed"
    tests = felt(report)
    assert {(e["layer"], e["slot"]) for e in tests} == {(layer, slot) for layer in (2, 4)
                                                       for slot in (-1, 0, 1)}
    # Top row first, each row walked the other way.
    assert [(e["layer"], e["slot"]) for e in tests] == [
        (4, -1), (4, 0), (4, 1), (2, 1), (2, 0), (2, -1)]
    assert all(e["contact"] and not e["tight"] and abs(e["pushed_m"] - 0.005) < 0.001
               for e in tests)
    chosen = next(e for e in tests if "push" in e)
    assert world_block(world, chosen) is world.block(4, 1)
    assert report["block"] == {"layer": 4, "slot": -1, "row": 3}
    assert report["ranking"][0]["slide_force_n"] == pytest.approx(0.3, abs=0.03)
    assert chosen["slide_force_n"] == pytest.approx(0.3, abs=0.03)
    assert chosen["after_push"]["tower_ok"] and chosen["after_push"]["block_in_place"] is False
    assert world.moved(world.block(4, 1)) == pytest.approx(0.03, abs=0.003)
    for entry in tests:
        if entry is not chosen:
            assert world.moved(world_block(world, entry)) == pytest.approx(0.005, abs=0.0015)
    assert all(world.moved(b) < 1e-6 for b in world.blocks if b["layer"] % 2)
    assert world.collided is None and not world.toppled and not world.caught
    assert world.peak_force < 1.0
    assert np.allclose(q, HOME_Q, atol=1e-6)
    assert json.loads(json.dumps(report))["status"] == "pushed"      # the runner prints it
    # The top was felt where the cameras put it (less than a millimetre off): no new plan.
    assert report["top"]["felt"] and abs(report["top"]["offset_m"]) < 0.001
    assert report["disturbances"] == [] and report["aim_lowered_m"] == 0.0
    # The whole round, six blocks: the older round took about 44 s a block.
    assert rows / RATE_HZ < 85
    assert report["seconds"]["testing"] < 6 * 6 and report["seconds"]["top"] < 10
    assert sum(report["seconds"][k] for k in ("look_and_plan", "to_tower", "top", "testing",
                                              "pushing", "back", "verify")) == pytest.approx(
        report["seconds"]["total"], abs=0.6)


def fingertip_heights(world, skills, layout):  # noqa: F811
    """Record where the fingertips' middle is, above the middle of the layer they are in."""
    heights = []
    step = world.step

    def recording(tcp, grip):
        step(tcp, grip)
        for block in world.blocks:
            local = np.linalg.inv(block["pose"]) @ np.append(tcp[:3, 3], 1.0)
            if np.all(np.abs(local[:3]) < block["size"] / 2):
                heights.append(float(local[2]))
                break

    world.step = recording
    return heights


def test_the_top_is_felt_first_and_every_block_is_aimed_from_it(layout, skills):  # noqa: F811
    """The rig's cameras put the layers about 7 mm high (2026-12-09): the top says so."""
    world = Tower(friction=0.6)
    world.block(4, 1)["friction"] = 0.3
    heights = fingertip_heights(world, skills, layout)
    report, rows, error, q = play(layout, world, skills, look=high_look(skills, layout, world, 0.007))
    assert error is None, error
    assert report["top"]["felt"] and report["top"]["offset_m"] == pytest.approx(-0.007, abs=0.0015)
    assert report["status"] == "pushed" and report["block"] == {"layer": 4, "slot": -1, "row": 3}
    # Aimed from the top, the fingertips met every end within 1.5 mm of its middle
    # (the tilted row aims low on purpose), and nothing rode out on them.
    assert heights and max(heights) < 0.0015
    assert not world.caught and world.collided is None and report["disturbances"] == []
    assert all(world.moved(b) < 1e-6 for b in world.blocks if b["layer"] % 2)
    assert len(felt(report)) == 6 and np.allclose(q, HOME_Q, atol=1e-6)


def test_what_rides_out_on_the_fingertips_is_put_back(layout, skills):  # noqa: F811
    """Last night's run, without the top felt: the plank above comes along, and goes back."""
    world = Tower(friction=0.6)
    world.block(4, 1)["friction"] = 0.3
    report, rows, error, q = play(layout, world, skills, look=high_look(skills, layout, world, 0.007),
                                  options={"feel_top": False})
    assert error is None, error
    # The first block's end was met with the fingertips' upper edge in the seam above it.
    first = felt(report)[0]
    assert (first["layer"], first["slot"]) == (4, -1)
    assert [(b["layer"], b["slot"]) for b in world.caught] == [(5, -1)]
    assert 0.0015 < first["dragged_m"] < 0.005 and first["released"]
    assert 0.0005 < first["lowered_m"] <= 0.004
    # It was pushed back to where the end below it was felt, and nothing fell.
    put = report["disturbances"]
    assert len(put) == 1 and put[0]["restored"] and (put[0]["layer"], put[0]["slot"]) == (5, -1)
    assert world.moved(world.block(5, -1)) < 0.0015 and world.fell is None
    # Every later poke went 4 mm lower; none caught again.
    assert report["aim_lowered_m"] == pytest.approx(0.004)
    assert all(e["aim_lowered_m"] == pytest.approx(0.004) for e in felt(report)[1:])
    assert report["status"] == "pushed" and report["block"] == {"layer": 4, "slot": -1, "row": 3}
    assert world.collided is None and not world.toppled
    assert np.allclose(q, HOME_Q, atol=1e-6)


def test_a_load_that_moved_nothing_does_not_end_the_round(layout, skills):  # noqa: F811
    """The rig on 2026-12-10 14:50: a load on the way back from the first block, with
    nothing riding. The plank above is felt in its place, and the round goes on."""
    world = Tower(friction=0.6)
    world.block(4, 1)["friction"] = 0.3
    step, ghost = world.step, {"seen": False, "rows": 0}

    def stepping(tcp, grip):
        step(tcp, grip)
        if ghost["rows"] >= 40:
            return
        if np.linalg.norm(world.force) > 0.2 and ghost["rows"] == 0:
            ghost["seen"] = True                   # touching the first block's end
        elif ghost["seen"]:
            ghost["rows"] += 1                     # then 0.4 s of a load from nowhere
            world.force = world.force - world.normal * 0.8

    world.step = stepping
    report, rows, error, q = play(layout, world, skills, options={"feel_top": False})
    assert error is None, error
    first = felt(report)[0]
    assert first["dragged_m"] is not None and first["released"] and world.caught == []
    put = report["disturbances"]
    assert len(put) == 1 and put[0]["restored"] and put[0]["in_place"]
    assert world.moved(world.block(5, -1)) < 0.002
    # Nothing came out, so nothing is aimed lower; every block was felt and one pushed.
    assert report["aim_lowered_m"] == 0.0
    assert all(e["aim_lowered_m"] == 0.0 for e in felt(report))
    assert len(felt(report)) == 6 and report["status"] == "pushed"
    assert world.collided is None and np.allclose(q, HOME_Q, atol=1e-6)


def test_what_cannot_be_put_back_ends_the_round(layout, skills):  # noqa: F811
    world = Tower(friction=0.6, tight={(5, -1)})
    report, rows, error, q = play(layout, world, skills, look=high_look(skills, layout, world, 0.007),
                                  options={"feel_top": False})
    assert error is None, error
    assert report["status"] == "disturbed" and "block" not in report
    put = report["disturbances"]
    assert len(put) == 1 and not put[0]["restored"] and put[0]["why"] == "tight"
    # No other block was touched after it, nothing was pushed, and the arm came back.
    assert [("contact" in e) for e in report["tests"]] == [True] + [False] * 5
    assert all(world.moved(b) < 1e-6 for b in world.blocks if b["layer"] % 2 == 0
               and (b["layer"], b["slot"]) != (4, 1))
    assert np.allclose(q, HOME_Q, atol=1e-6)


def test_no_top_where_it_can_be_ends_the_round_before_any_block(layout, skills):  # noqa: F811
    world = Tower()
    report, rows, error, q = play(layout, world, skills, look=high_look(skills, layout, world, 0.045))
    assert error is None, error
    assert report["status"] == "top_not_felt" and not report["top"]["felt"]
    assert "nothing was felt" in report["top"]["why"]
    assert all(world.moved(b) < 1e-6 for b in world.blocks) and world.collided is None
    assert all("contact" not in e for e in report["tests"])
    assert np.allclose(q, HOME_Q, atol=1e-6)


def test_a_low_row_is_reached_tilted_and_everything_keeps_off_the_table(layout, skills):  # noqa: F811
    world = Tower()
    robot = jr.make_robot(layout, world)
    robot._observe({"observation.state": HOME_Q})
    tower = flank_view(skills, layout, world)
    candidates = [c for c in skills.jenga_candidates(tower) if c["layer"] - 1 in ROWS]
    tool = TOOL
    kwargs = dict(motion=skills.jenga_motion(RIG, gripper=True),
                  slow_motion=skills.jenga_motion(RIG, 0.15, 0.4, gripper=True))
    plan = skills.jenga_sweep_plan(robot, "right", tower, candidates, tool, RIG, **kwargs)
    by_layer = {block["layer"]: block for block in plan["blocks"]}
    assert by_layer[4]["tilt_deg"] == 0.0 and by_layer[4]["push_m"] == pytest.approx(0.03)
    # Layer 2's axis is 45 mm up: the level gripper body would be on the table.
    assert by_layer[2]["tilt_deg"] > 0 and 0.012 < by_layer[2]["push_m"] < 0.03
    # The camera's side of the gripper is up: turned over, it would be 10 mm from
    # the table at layer 4 and under it at layer 2.
    assert plan["turn"] == -1.0 and by_layer[4]["table_gap_m"] == pytest.approx(0.06, abs=0.004)
    assert all(block["table_gap_m"] >= 0.015 for block in plan["blocks"])
    assert plan["table_gap_m"] == min(block["table_gap_m"] for block in plan["blocks"])
    # Tilted fingertips stay inside the block's end, top and bottom.
    block = by_layer[2]
    angle = math.radians(block["tilt_deg"])
    for q in block["poke"]:
        tcp = robot.kinematics.fk("right", q, tool=tool)
        assert tcp[:3, 2] @ block["along"] == pytest.approx(math.cos(angle), abs=1e-3)
        height = (tcp[:3, 3] - tower["center"]) @ tower["up"] - 1.5 * THICK
        assert abs(height) + 0.00725 / math.cos(angle) < THICK / 2
    # Each block's drop line runs beside its poke line, 4 mm lower, the gripper turned the same.
    for block in plan["blocks"]:
        assert len(block["drop"]) == len(block["poke"])
        for k in (0, len(block["poke"]) // 2, -1):
            high = robot.kinematics.fk("right", block["poke"][k], tool=tool)
            low = robot.kinematics.fk("right", block["drop"][k], tool=tool)
            assert np.allclose(low[:3, 3] - high[:3, 3], -tower["up"] * 0.004, atol=5e-5)
            assert np.allclose(low[:3, :3], high[:3, :3], atol=1e-4)
    # The top is felt from above the first block: up, over the tower, down.
    probe = plan["probe"]
    assert probe is not None and plan["probe_skipped"] is None
    above = robot.kinematics.fk("right", probe["ready"], tool=tool)
    assert (above[:3, 3] - tower["center"]) @ tower["up"] == pytest.approx(probe["height_m"], abs=1e-4)
    assert probe["height_m"] == pytest.approx(6 * THICK + 0.02 + 0.00725, abs=0.001)
    assert (above[:3, 3] - tower["center"]) @ tower["away"] == pytest.approx(-0.075 + 0.016, abs=1e-4)
    bottom = robot.kinematics.fk("right", probe["poke"][-1], tool=tool)
    assert (bottom[:3, 3] - tower["center"]) @ tower["up"] == pytest.approx(
        6 * THICK - 0.02 + 0.00725, abs=0.001)
    # Every move between blocks is a row sequence the arm can follow, under the speed asked.
    for block in plan["blocks"][1:]:
        rows = block["link"]
        assert np.allclose(rows[-1], block["ready"])
        tips = np.array([robot.kinematics.fk("right", q, tool=tool)[:3, 3] for q in rows])
        assert np.max(np.linalg.norm(np.diff(tips, axis=0), axis=1)) * RATE_HZ <= 0.08 * 1.02
    tips = np.array([robot.kinematics.fk("right", q, tool=tool)[:3, 3] for q in plan["transit"]])
    assert np.max(np.linalg.norm(np.diff(tips, axis=0), axis=1)) * RATE_HZ <= 0.2 * 1.02
    assert np.max(np.abs(np.diff(plan["transit"], axis=0))[:, :4]) * RATE_HZ <= 0.25 * 1.001
    assert np.max(np.abs(np.diff(plan["transit"], axis=0))) * RATE_HZ <= 0.5 * 1.001
    # A wider margin leaves the low row out, and says why.
    wide = skills.jenga_sweep_plan(robot, "right", tower, candidates, tool, RIG,
                                   table_margin_m=0.03, **kwargs)
    assert {block["layer"] for block in wide["blocks"]} == {4}
    assert {item["layer"] for item in wide["skipped"]} == {2}
    assert "above the table" in wide["skipped"][0]["skipped"]


@pytest.mark.parametrize("y_side", [1.0, -1.0])
def test_the_gripper_is_turned_so_what_hangs_from_it_is_away_from_the_table(layout, skills, y_side):  # noqa: F811
    world = Tower()
    robot = jr.make_robot(layout, world)
    robot._observe({"observation.state": HOME_Q})
    tower = flank_view(skills, layout, world)
    tool = np.asarray(CALIBRATION["T_flange_tcp"], dtype=float)
    # A wrist camera 9 cm to one side of the fingers' axis (tool y), 12 cm back.
    camera = np.eye(4)
    camera[:3, 3] = (tool @ [0.0, y_side * 0.09, -0.12, 1.0])[:3]
    calibration = {**jr.PARAMETERS, "tool_boxes": [{"pose": camera.tolist(), "size": [0.04] * 3}]}
    plan = skills.jenga_sweep_plan(robot, "right", tower, [{"layer": 4, "slot": 0}], tool,
                                   calibration)
    block = plan["blocks"][0]
    for q in (block["ready"], block["poke"][-1]):
        flange = robot.kinematics.fk("right", q)
        tcp = flange @ tool
        assert ((flange @ camera)[:3, 3] - tcp[:3, 3]) @ tower["up"] == pytest.approx(0.09, abs=0.002)
    # 105 mm axis height + 90 mm up to the camera's middle - half its 4 cm box.
    assert block["table_gap_m"] == pytest.approx(0.175, abs=0.004)
    # Tool +y is up for turn +1 (y = fingers x closing direction).
    assert plan["turn"] == y_side


def test_a_block_pushed_out_toward_the_camera_side_is_still_seen_as_pushed(layout, skills):  # noqa: F811
    """The block nearest the camera, once pushed, widens the face the camera measures."""
    world = Tower(friction=0.6)
    world.block(4, -1)["friction"] = 0.3
    with pytest.raises(ValueError, match="not one block length"):
        pushed = Tower()
        pushed.block(4, -1)["pose"][:3, 3] += pushed.block(4, -1)["pose"][:3, 0] * 0.03
        flank_view(skills, layout, pushed)
    report, rows, error, q = play(layout, world, skills, options={"allowed_rows": [3]})
    assert error is None, error
    assert report["status"] == "pushed" and report["block"] == {"layer": 4, "slot": 1, "row": 3}
    seen = next(e for e in felt(report) if "push" in e)["after_push"]
    assert seen["tower_ok"] and seen["shift_m"] < 0.005 and seen["block_in_place"] is False
    assert world.moved(world.block(4, -1)) == pytest.approx(0.03, abs=0.003)


def test_tight_blocks_are_left_and_the_next_loosest_is_pushed(layout, skills):  # noqa: F811
    world = Tower(tight={(4, 1), (4, 0)}, friction=0.6)
    world.block(2, 0)["friction"] = 0.35
    report, rows, error, q = play(layout, world, skills)
    assert error is None, error
    assert report["status"] == "pushed" and report["block"] == {"layer": 2, "slot": 0, "row": 1}
    tight = [e for e in felt(report) if e["tight"]]
    assert {(e["layer"], e["slot"]) for e in tight} == {(4, -1), (4, 0)}
    assert all(e["peak_force_n"] > 1.5 and e["slide_force_n"] is None for e in tight)
    assert (4, -1) not in {(r["layer"], r["slot"]) for r in report["ranking"]}
    # The tilted push is the shorter one planned for that row.
    assert 0.015 < world.moved(world.block(2, 0)) < 0.03
    assert world.peak_force < 3.0 and not world.toppled and world.collided is None
    assert np.allclose(q, HOME_Q, atol=1e-6)


def test_with_no_loose_block_nothing_is_pushed(layout, skills):  # noqa: F811
    world = Tower(tight={(layer, slot) for layer in (2, 4) for slot in (-1, 0, 1)})
    report, rows, error, q = play(layout, world, skills)
    assert error is None, error
    assert report["status"] == "no_loose_block" and "block" not in report
    assert all(world.moved(b) < 1e-6 for b in world.blocks) and not world.toppled
    assert np.allclose(q, HOME_Q, atol=1e-6)


def test_fingers_that_do_not_close_stop_the_round_before_the_arm_moves(layout, skills):  # noqa: F811
    world = Tower()
    report, rows, error, q = play(layout, world, skills, width=lambda: 0.0)   # not homed
    assert "did not close" in error and "home the gripper" in error
    assert np.allclose(q, HOME_Q) and report["status"] == "planning"
    assert all(world.moved(b) < 1e-6 for b in world.blocks)
    # Fingers that answer: open before, closed after.
    state = {"calls": 0}

    def width():
        state["calls"] += 1
        return 0.0998 if state["calls"] == 1 else 0.0001

    report, rows, error, q = play(layout, Tower(), skills, width=width, options={"allowed_rows": [3]})
    assert error is None and report["status"] == "pushed" and report["gripper_mm"] == [99.8, 0.1]


def test_an_end_that_is_not_where_the_cameras_put_it_is_found_by_touch(layout, skills):  # noqa: F811
    world = Tower()
    shift = 0.012

    def look(before):
        hide = before and dict(before, center=before["center"] - before["away"] * shift)
        view = flank_view(skills, layout, world, hide)
        return dict(view, center=view["center"] + view["away"] * shift)

    make = jr.make_robot

    def make_robot(layout, world):
        robot = make(layout, world)
        robot.parameters.update(look=look, tool_boxes=BOXES)
        return robot

    jr.make_robot = make_robot
    try:
        report, rows, error, q = jr.rollout(layout, world, source=PROGRAM, max_rows=30000,
                                            options={"allowed_rows": [3]})
    finally:
        jr.make_robot = make
    assert error is None, error
    tests = felt(report)
    assert all(e["contact_offset_m"] == pytest.approx(-shift, abs=0.003) for e in tests)
    assert report["face_offset_m"] == pytest.approx(-shift, abs=0.003)
    # Felt, not assumed: each block went in by the test push and no more.
    pushed = [e for e in tests if "push" in e]
    assert len(pushed) == 1 and report["status"] == "pushed"
    assert world.moved(world_block(world, pushed[0])) == pytest.approx(0.03, abs=0.003)
    for entry in tests:
        if entry is not pushed[0]:
            assert world.moved(world_block(world, entry)) == pytest.approx(0.005, abs=0.0015)
    assert world.collided is None


def touch_alone(skills, force_at, **kwargs):
    """``jenga_touch`` along a made-up line: joint 0 is the distance along it [m]."""
    line = np.zeros((41, 7))
    line[:, 0] = np.linspace(0.0, 0.08, 41)
    block = {"poke": line, "step_m": 0.002, "length_m": 0.08, "standoff_m": 0.04,
             "ready": line[0]}
    at = []

    def action(q, gripper=0.0):
        at.append(float(q["right"][0]))
        return np.append(q["right"], gripper)

    robot = SimpleNamespace(
        sides=("right",), chunk_steps=1, dt=1.0 / RATE_HZ,
        steps=lambda seconds: max(1, int(round(seconds * RATE_HZ))), action=action,
        wrench=lambda side: np.array([1.4 + force_at(at[-1]), 5.8, 2.0, 0.0, 0.0, 0.0]))
    program = skills.jenga_touch(robot, "right", block, 0.005, **kwargs)
    try:
        while True:
            next(program)
    except StopIteration as stop:
        return stop.value, np.array(at)


def test_a_jolt_is_not_taken_for_the_block(skills):
    def force_at(s):
        if 0.0200 <= s < 0.0206:
            return 1.0                       # gone again after half a millimetre
        return 0.5 if s >= 0.0274 else 0.0   # the block, sliding

    result, at = touch_alone(skills, force_at)
    assert result["contact"] and not result["tight"]
    assert 0.0274 <= result["contact_m"] < 0.029
    assert result["contact_offset_m"] == pytest.approx(result["contact_m"] - 0.04, abs=1e-4)
    assert result["slide_force_n"] == pytest.approx(0.5, abs=0.02)
    assert result["pushed_m"] == pytest.approx(0.005, abs=0.0003)
    assert at.max() == pytest.approx(result["contact_m"] + 0.005, abs=0.0003)
    # Out and back without a jump, ending where it began.
    assert at[-1] == 0.0 and np.max(np.abs(np.diff(at))) <= 0.05 / RATE_HZ + 1e-9
    # Where the end is known, only the last 8 mm are slow: the same touch, sooner.
    sooner, _ = touch_alone(skills, lambda s: 0.5 if s >= 0.0274 else 0.0,
                            expect_m=0.0274, search_m=0.008)
    assert sooner["contact_m"] == pytest.approx(result["contact_m"], abs=0.001)
    assert sooner["seconds"] < result["seconds"] - 0.3


def test_a_touch_stops_at_once_on_a_tight_block_and_without_one_goes_no_further(skills):
    tight, at = touch_alone(skills, lambda s: 1000.0 * max(0.0, s - 0.03))     # 1 N per mm
    assert tight["tight"] and tight["slide_force_n"] is None and tight["peak_force_n"] > 1.5
    assert at.max() < 0.03 + 0.0035                 # stopped within a few newtons
    missed, at = touch_alone(skills, lambda s: 0.0)
    assert not missed["contact"] and missed["contact_m"] is None
    assert at.max() == pytest.approx(0.045, abs=1e-6)      # the standoff and the test push


def test_a_load_on_the_way_back_stops_the_fingertips_and_they_step_down_off_it(skills):
    """``jenga_touch`` alone: joint 0 is the distance along the line, joint 1 how far down."""
    line = np.zeros((41, 7))
    line[:, 0] = np.linspace(0.0, 0.08, 41)
    drop = line.copy()
    drop[:, 1] = 0.004
    block = {"poke": line, "drop": drop, "drop_m": 0.004, "step_m": 0.002, "length_m": 0.08,
             "standoff_m": 0.04, "ready": line[0]}
    at, rider = [], {"on": False, "out": False, "deepest": 0.0}

    def force():
        s, down = at[-1]
        if s >= 0.04:
            rider["on"] = rider["on"] or down < 0.0015       # caught in the seam above
            rider["deepest"] = max(rider["deepest"], s)
        if rider["on"] and down >= 0.0015:
            rider["on"] = False                               # it rests on its own layer again
        if rider["on"] and s < rider["deepest"] - 1e-6:
            rider["out"] = True
        slide = 0.5 if 0.04 <= s and not rider["out"] else 0.0
        load = 0.9 if rider["on"] and rider["out"] else 0.0
        return np.array([1.4 + slide, 5.8, 2.0 - load, 0.0, 0.0, 0.0])   # pushed back along x, pressed down in z

    def action(q, gripper=0.0):
        at.append((float(q["right"][0]), float(q["right"][1])))
        return np.append(q["right"], gripper)

    robot = SimpleNamespace(
        sides=("right",), chunk_steps=1, dt=1.0 / RATE_HZ,
        steps=lambda seconds: max(1, int(round(seconds * RATE_HZ))), action=action,
        wrench=lambda side: force())
    program = skills.jenga_touch(robot, "right", block, 0.005)
    try:
        while True:
            next(program)
    except StopIteration as stop:
        result = stop.value
    path = np.array(at)
    assert result["contact"] and result["pushed_m"] == pytest.approx(0.005, abs=0.0005)
    # Found within 4.5 mm of the way back (watched from 1.5 mm, held 1.5 mm), and stopped there.
    assert 0.0025 < result["dragged_m"] < 0.0045 and result["drag_force_n"] > 0.5
    # Down until the load had been gone 1 mm (it went at 1.5 mm; the reading lags ~0.5 mm).
    assert result["released"] and result["lowered_m"] == pytest.approx(0.003, abs=0.0004)
    assert path[:, 1].max() == pytest.approx(result["lowered_m"], abs=1e-4)
    # Then back that much lower, up to the ready pose, without a jump.
    assert np.allclose(path[-1], 0.0) and not rider["on"]
    assert np.max(np.abs(np.diff(path, axis=0))) <= 0.05 / RATE_HZ + 1e-9
    # Nothing riding: the same touch comes back the usual way.
    deepest = [0.0]

    def sliding(side):
        """A block that slides while pushed and stays where it was left."""
        s = at[-1][0]
        deepest[0] = max(deepest[0], s)
        return np.array([1.4 + (0.5 if 0.04 <= s >= deepest[0] - 1e-9 else 0.0), 5.8, 2.0, 0, 0, 0])

    at.clear()
    robot.wrench = sliding
    program = skills.jenga_touch(robot, "right", block, 0.005)
    try:
        while True:
            next(program)
    except StopIteration as stop:
        plain = stop.value
    assert plain["dragged_m"] is None and plain["lowered_m"] is None
    assert max(down for _, down in at) == 0.0
    # Asked to aim low, the whole poke runs on the drop line.
    at.clear()
    deepest[0] = 0.0
    program = skills.jenga_touch(robot, "right", block, 0.005, lower=True)
    try:
        while True:
            next(program)
    except StopIteration as stop:
        low = stop.value
    path = np.array(at)
    assert low["aim_lowered_m"] == pytest.approx(0.004)
    assert np.all(path[path[:, 0] > 0, 1] == pytest.approx(0.004)) and np.allclose(path[-1], 0.0)


def test_a_tight_block_still_in_a_late_reading_is_not_taken_for_a_load(skills):
    """The rig on 2026-12-10 14:50: coming off a tight block (1.57 N), the reading still
    held the block's push 1.5 mm back, and it was taken for a plank riding out."""
    line = np.zeros((41, 7))
    line[:, 0] = np.linspace(0.0, 0.08, 41)
    drop = line.copy()
    drop[:, 1] = 0.004
    block = {"poke": line, "drop": drop, "drop_m": 0.004, "step_m": 0.002, "length_m": 0.08,
             "standoff_m": 0.04, "ready": line[0]}
    at, late, back = [], [], []
    axis = np.array([0.6, -0.48, 0.64])               # the fingers' axis, in some frame or other

    def wrench(side):
        s = at[-1][0]
        push = 1000.0 * max(0.0, s - 0.03)            # tight: 1 N per mm
        if len(at) > 1 and at[-2][0] - s > 1e-6:
            back.append(s)
        speeding = 0.3 if 0 < len(back) <= 8 else 0.0  # the arm, starting back
        late.append(np.r_[1.4, 5.8, 2.0] + axis * (push + speeding))
        return np.r_[late[max(0, len(late) - 1 - int(0.2 * RATE_HZ))], 0.0, 0.0, 0.0]  # 0.2 s late

    def action(q, gripper=0.0):
        at.append((float(q["right"][0]), float(q["right"][1])))
        return np.append(q["right"], gripper)

    robot = SimpleNamespace(
        sides=("right",), chunk_steps=1, dt=1.0 / RATE_HZ,
        steps=lambda seconds: max(1, int(round(seconds * RATE_HZ))), action=action, wrench=wrench)
    program = skills.jenga_touch(robot, "right", block, 0.005)
    try:
        while True:
            next(program)
    except StopIteration as stop:
        result = stop.value
    assert result["tight"] and result["dragged_m"] is None and result["lowered_m"] is None
    assert max(down for _, down in at) == 0.0 and np.allclose(at[-1], 0.0)
    # The same late reading, with something riding across the fingers, still is.
    at.clear()
    late.clear()
    back.clear()
    across = np.cross(axis, [0.0, 0.0, 1.0])
    across /= np.linalg.norm(across)
    deepest = [0.0]

    def riding(side):
        reading = wrench(side)
        s, down = at[-1]
        deepest[0] = max(deepest[0], s)
        if s < deepest[0] - 0.0005 and down < 0.002:
            reading[:3] += across * 0.8
        return reading

    robot.wrench = riding
    program = skills.jenga_touch(robot, "right", block, 0.005)
    try:
        while True:
            next(program)
    except StopIteration as stop:
        caught = stop.value
    assert caught["tight"] and caught["dragged_m"] is not None and caught["released"]


def test_without_a_force_reading_nothing_moves(layout, skills):  # noqa: F811
    world = Tower()
    report, rows, error, q = play(layout, world, skills, wrench=False)
    assert "no wrench reading" in error and rows == 0


def test_the_program_and_its_configs_load():
    cfg = compose_config(["rig=right_wrist", "task=wooden_jenga_sweep", "policy=wooden_jenga_sweep"])
    assert cfg.policy.name == "wooden_jenga_sweep" and cfg.policy.kind == "stream"
    assert set(cfg.policy.streams) == {"static_depth", "wrist_depth"}
    right = compose_config(["rig=right_wrist", "task=wooden_jenga_right", "policy=wooden_jenga_right"])
    assert cfg.task.collection.start_qpos == right.task.collection.start_qpos
    run = compile_program((PROGRAMS_DIR / "wooden_jenga_sweep.py").read_text())
    from types import SimpleNamespace
    calls = []
    library = run.__globals__["skills"]

    def round_stub(*args, **kwargs):
        calls.append(kwargs)
        yield None

    library.jenga_sweep_round = round_stub
    robot = SimpleNamespace(
        parameters={**RIG, "jenga": {"poke_only": True, "keep_out": True,
                                               "table_margin_m": 0.02}},
        sides=("right",), streams={}, results={}, gripper_width=lambda side: None)
    list(run(robot))
    assert calls[0]["allowed_rows"] == [1, 3, 5] and calls[0]["table_margin_m"] == 0.02
    assert calls[0]["keep_out"] is True and "poke_only" not in calls[0]
    assert robot.results["jenga"]["approach"] == "right_arm"
