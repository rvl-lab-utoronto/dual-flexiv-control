"""The fidelity measurement: cutting a rollout into spans, finding blocks from above, putting the
simulated blocks right, and comparing two traces. The last tests replay a short trace on the
simulated table and need RoboSimStudio (``~/dfc-sim/.venv``)."""

import json

import numpy as np
import pytest

from dual_flexiv_control import rig_interface
from dual_flexiv_control.real2sim import blocks_from_depth, fidelity, start_layout, tower_world
from dual_flexiv_control.real2sim.fidelity import CELL_M, Look, Trace

try:
    tower_world.sim_python()
    SIMULATOR = True
except tower_world.SimulatorMissing:
    SIMULATOR = False
needs_simulator = pytest.mark.skipif(not SIMULATOR, reason="RoboSimStudio is not installed (~/dfc-sim/.venv)")

PARAMETERS = {
    "side": "right", "left_camera": "left", "right_camera": "right", "image_size": [1280, 720], "baseline_m": .12,
    "gripper_max_open_m": .1, "block_size_m": [.15, .05, .03],
    "T_flange_tcp": [[1., 0, 0, 0], [0, 1., 0, 0], [0, 0, 1., .19], [0, 0, 0, 1]],
    "K": [[990., 0, 667.], [0, 990., 344.], [0, 0, 1]],
    "T_base_camera": [[-.0061, -.7071, .7071, .1394], [-.7071, -.4969, -.5031, .3449],
                      [.7071, -.5031, -.4969, -.0522], [0, 0, 0, 1]],
    "table": {"pose": [[.0001, .9999, -.0134, .6507], [-.7104, .0095, .7037, .0069],
                       [.7038, .0095, .7104, -.3079], [0, 0, 0, 1]], "size": [1.6, .96, .1]},
}
RATE = 100.
HALF = np.array(PARAMETERS["table"]["size"][:2]) / 2


def table_from_above(blocks, hidden=None):
    """A height map of flat blocks ``x y yaw layer`` on a bare table, 2 mm above where it should read."""
    length, width, thick = PARAMETERS["block_size_m"]
    shape = np.ceil(2 * HALF / CELL_M).astype(int)
    top = np.full(shape, .002, dtype=np.float32)
    xy = (np.stack(np.indices(shape), -1) + .5) * CELL_M - HALF
    for x, y, yaw, layer in blocks:
        along = (xy - [x, y]) @ [np.cos(yaw), np.sin(yaw)]
        across = (xy - [x, y]) @ [-np.sin(yaw), np.cos(yaw)]
        top[(np.abs(along) < length / 2) & (np.abs(across) < width / 2)] = .002 + thick * (layer + 1)
    if hidden is not None:
        top[hidden(xy)] = np.nan
    return top


def flat(x, y, yaw, layer=0):
    """A block lying flat, as ``x y z`` and ``w x y z``."""
    return [x, y, .03 * (layer + .5), float(np.cos(yaw / 2)), 0., 0., float(np.sin(yaw / 2))]


def depth_picture(blocks):
    """What the static camera's depth would be of a bare table with these blocks on it, exactly."""
    view = blocks_from_depth.View(PARAMETERS, np.ones((720, 1280)), stride=1)
    depth = np.where(view.rays[..., 2] < 0, -view.o[2] / view.rays[..., 2], np.nan)
    on_table = np.abs(view.o[:2] + view.rays[..., :2] * depth[..., None]) < HALF
    depth[~on_table.all(-1)] = np.nan
    for block in blocks:
        part, shown = view.cast(np.array(block[:3]), blocks_from_depth.rotation(block[3:7]))
        depth[part] = np.fmin(depth[part], shown)
    return depth


def off(found, block):
    """How far the nearest block found is from ``block``, in metres and radians."""
    near = min(found, key=lambda other: np.linalg.norm(np.subtract(other[:3], block[:3])))
    return float(np.linalg.norm(np.subtract(near[:3], block[:3]))), blocks_from_depth.turned(near, block)


def trace(seconds=4., grip=()):
    """Both arms still; the right jaw told ``grip`` as (second, command, width it comes to rest at)."""
    n = round(seconds * RATE)
    q = {side: np.tile(tower_world.START_Q[side], (n, 1)) for side in ("left", "right")}
    command, width, force = np.full(n, np.nan), np.full(n, .1), np.zeros(n)
    for at, value, rest in grip:
        start = round(at * RATE)
        command[start:] = value
        ramp = np.linspace(width[start - 1], rest, 30)       # 0.3 s to get there
        width[start:start + 30] = ramp[:n - start]
        width[start + 30:] = rest
        force[start:] = 0.
        force[start + 30:] = 25. * (value > .5 and rest > 0)    # on something, it presses
    gripper = {"left": np.zeros((n, 3)), "right": np.stack([width, force, np.zeros(n)], axis=1)}
    return Trace(RATE, {side: q[side].copy() for side in q}, {"left": np.full(n, np.nan), "right": command}, q, gripper)


def test_a_grasp_runs_from_the_first_closing_command_to_the_jaw_at_rest_after_the_opening_one():
    # Narrow the jaw a little, close on a block held by its width, open, then open wider.
    real = trace(6., [(1., .2, .08), (2., 1., .0455), (4., .3, .07), (5., .1, .09)])
    spans = fidelity.segments(real)
    assert [span["kind"] for span in spans] == ["move", "grasp", "move"]
    grasp = spans[1]
    assert (grasp["start"], grasp["close"], grasp["release"]) == (100, 200, 400)
    assert grasp["grip"] == pytest.approx(230, abs=2) and grasp["end"] == pytest.approx(430, abs=2)
    assert spans[2]["start"] == grasp["end"]           # opening wider afterwards is part of the move
    # A look where each span starts and ends, and one halfway through each move.
    assert fidelity.look_times(real, spans) == pytest.approx([0., .5, 1., grasp["end"] / RATE,
                                                               (grasp["end"] + 599) // 2 / RATE, 5.99])


def test_a_jaw_that_never_moves_makes_no_grasp_and_a_grasp_cut_off_by_the_recording_says_so():
    stuck = trace(3.)
    stuck.grip_cmd["right"][:] = 1.
    stuck.gripper["right"][:, 0] = 0.
    assert [span["kind"] for span in fidelity.segments(stuck)] == ["move"]
    cut = fidelity.segments(trace(3., [(1., 1., .0455)]))
    assert cut[-1]["kind"] == "grasp" and cut[-1]["open_ended"] and cut[-1]["end"] == 299


def test_blocks_are_made_out_flat_stacked_across_on_their_side_and_leaning():
    lean = blocks_from_depth._twist([.25, 0., 0.]) @ blocks_from_depth.rotation(flat(0, 0, np.pi / 2)[3:])
    placed = [flat(-.2, -.1, .3), flat(.0, -.05, -.6), flat(.0, -.05, -.6 + np.pi / 2, layer=1),   # one across another
              [.2, -.2, .025, *blocks_from_depth.quaternion(blocks_from_depth._twist([np.pi / 2, 0, 0]))],  # on its side
              [.25, .0, float((np.abs(lean[2]) * [.075, .025, .015]).sum()), *blocks_from_depth.quaternion(lean)]]
    found, report = blocks_from_depth.reconstruct(PARAMETERS, depth_picture(placed), count=9)
    assert report["blocks"] == len(placed) and report["wood_accounted_for"] > .99
    for block in placed:
        apart, turn = off(found, block)
        assert apart < .003 and turn < np.radians(2.)


def test_wood_that_is_no_block_is_left_out_and_counted_and_an_arm_is_not_looked_at():
    depth = depth_picture([flat(-.2, .0, 0.)])
    view = blocks_from_depth.View(PARAMETERS, depth, stride=1)
    lump = (np.linalg.norm(view.points[..., :2] - [.1, -.1], axis=-1) < .05) & np.isfinite(depth)
    depth[lump] -= .02 / np.abs(view.rays[..., 2][lump])            # a round lump 100 mm across, 20 mm high
    found, report = blocks_from_depth.reconstruct(PARAMETERS, depth)
    assert len(found) == 1 and report["wood_accounted_for"] < .7 and report["wood_not_placed_blocks"] > .5
    found, report = blocks_from_depth.reconstruct(PARAMETERS, depth, ignore=lump)
    assert len(found) == 1 and report["wood_accounted_for"] > .99


def test_blocks_lying_flush_are_told_apart_by_the_seams_the_colour_picture_shows_or_by_where_they_were():
    slab = [flat(.0, -.1 + .05 * row, 0.) for row in (-1, 0, 1)]     # three side by side: one face 150 mm square
    depth = depth_picture(slab)
    view = blocks_from_depth.View(PARAMETERS, depth, stride=1)
    colour = np.full((*depth.shape, 3), 90, dtype=np.uint8)
    colour[view.wood] = 200
    on_top = view.wood & (np.abs(view.points[..., 2] - .03) < .001)
    for seam in (-.125, -.075):
        colour[on_top & (np.abs(view.points[..., 1] - seam) < .0008)] = 60
    found, report = blocks_from_depth.reconstruct(PARAMETERS, depth, colour=colour, count=9)
    assert report["blocks"] == 3 and all(off(found, block)[0] < .004 and off(found, block)[1] < np.radians(3.) for block in slab)
    # The same slab with no colour picture, read knowing where the blocks were: they still are.
    found, report = blocks_from_depth.reconstruct(PARAMETERS, depth, expected=slab + [flat(.3, .1, 0.)])
    assert [row["was"] for row in report["each"]] == [0, 1, 2]
    assert all(off(found, block)[0] < .004 and off(found, block)[1] < np.radians(3.) for block in slab)


def test_a_start_read_wrongly_is_put_right_by_holding_all_its_blocks_against_the_picture_at_once():
    heap = [flat(-.05, .0, 0.), flat(-.05, -.05, 0.), flat(-.05, -.025, np.pi / 2, layer=1)]
    layout = start_layout.Layout(PARAMETERS, depth_picture(heap))
    crossed = [start_layout._box(block) for block in (flat(-.1, -.025, np.pi / 2), flat(-.05, -.025, np.pi / 2, layer=1))]
    start_layout.fit(layout, 3, readings=[crossed])
    found = layout.apart(3)
    layout.boxes = [start_layout._box(block) for block in heap]
    assert found <= layout.apart(3) + 20            # as near the picture as the heap itself


def test_a_block_with_no_depth_is_found_by_its_colour():
    shown, unseen = flat(.1, .0, .4), flat(-.2, -.05, .9)
    depth = depth_picture([shown, unseen])
    view = blocks_from_depth.View(PARAMETERS, depth, stride=1)
    colour = np.full((*depth.shape, 3), 60, dtype=np.uint8) + np.random.default_rng(0).integers(0, 8, (*depth.shape, 1), dtype=np.uint8)
    colour[view.wood] += np.array([150, 130, 90], dtype=np.uint8)
    depth[:, :500] = np.nan                         # the strip the stereo pair does not share
    assert np.isnan(depth[view.wood]).sum() > 2000
    layout = start_layout.Layout(PARAMETERS, depth, colour=colour)
    start_layout.fit(layout, 2)
    found = [start_layout._pose(box) for box in layout.boxes]
    assert len(found) == 2 and off(found, shown)[0] < .004
    assert off(found, unseen)[0] < .015             # its outline alone says where, less exactly


def test_a_block_behind_others_is_taken_from_a_later_look_and_one_put_there_later_is_not():
    bottom, top = flat(.0, -.05, 0.), [flat(.0, -.05 + .05 * row, 0., layer=1) for row in (-1, 0, 1)]
    layout = start_layout.Layout(PARAMETERS, depth_picture([bottom, *top]))
    layout.boxes = [start_layout._box(block) for block in top]
    hidden = flat(.0, -.052, 0.)
    placed_later = flat(.3, .0, 0.)                 # the start picture shows bare table there
    assert start_layout.add_hidden(layout, 5, [{"pose": placed_later, "looks": 9, "t": 5.},
                                               {"pose": hidden, "looks": 1, "t": 9.}]) == 1
    assert off([start_layout._pose(layout.boxes[-1])], bottom)[0] < .006


def test_a_block_that_would_fall_gets_one_nobody_saw_put_under_it():
    held = flat(.0, -.05, 0., layer=1)
    depth = depth_picture([held, flat(.0, -.05, 0.)])
    alone = depth_picture([held])
    # Something stands in front of the lower one, so the picture cannot say whether it is there.
    layout = start_layout.Layout(PARAMETERS, depth, ignore=np.nan_to_num(np.abs(depth - alone)) > 1e-4)
    layout.boxes = [start_layout._box(held)]

    def drop(poses):                                # a table on which what has nothing under it falls down
        def rests(pose):
            return pose[2] < .02 or any(other[2] < .02 and np.hypot(other[0] - pose[0], other[1] - pose[1]) < .03 for other in poses)
        return [pose if rests(pose) else [*pose[:2], .015, *pose[3:]] for pose in poses]

    assert start_layout.add_supports(layout, 1, drop) == 0      # every block is accounted for: none to spare
    assert start_layout.add_supports(layout, 2, drop) == 1
    under = layout.boxes[-1][0]
    assert under[2] == pytest.approx(.015) and np.linalg.norm(under[:2] - [.0, -.05]) < .03


def test_a_block_somewhere_else_counts_as_one_block_out_of_place_and_an_arm_hides_what_is_under_it():
    here, there = table_from_above([(.0, .0, 0., 0)]), table_from_above([(.0, .2, 0., 0)])
    apart = fidelity.out_of_place(PARAMETERS, Look(0., here), Look(0., there))
    assert apart["blocks"] == pytest.approx(1., abs=.05)
    assert fidelity.out_of_place(PARAMETERS, Look(0., here), Look(0., here))["blocks"] == 0
    arm = np.zeros(here.shape, dtype=bool)
    arm[np.abs(there - there.min()) > .01] = True                      # an arm over the simulated block
    hidden = fidelity.out_of_place(PARAMETERS, Look(0., here), Look(0., there, arm=arm))
    assert hidden["blocks"] == pytest.approx(.5, abs=.05)              # only the real one still shows


def test_putting_right_moves_the_block_that_drifted_brings_one_to_light_and_leaves_what_is_under_an_arm():
    shown = [flat(-.2, .0, 0.), flat(.1, .1, .5), flat(.2, -.1, 1.), flat(-.05, -.2, 2.)]
    depth = depth_picture(shown)
    real = Look(0., fidelity.heights(PARAMETERS, depth), picture=lambda: (depth, None))
    blocks = [flat(-.2, .001, 0.),                       # a millimetre off: where it should be
              flat(.13, .1, .5),                         # 30 mm off
              flat(.2, -.13, 1.),                        # 30 mm off, under an arm
              fidelity.parking(PARAMETERS, 3)]           # not seen until now
    arm = np.zeros(real.heights.shape, dtype=bool)
    at = np.floor((np.array([.2, -.13]) + HALF) / CELL_M).astype(int)
    arm[at[0] - 5:at[0] + 5, at[1] - 5:at[1] + 5] = True
    moved, report = fidelity.put_right(PARAMETERS, real, Look(0., real.heights, arm=arm, blocks=blocks))
    assert {key: report[key] for key in ("made_out", "of", "moved", "under_arm", "came_to_light")} == {
        "made_out": 4, "of": 4, "moved": 1, "under_arm": 1, "came_to_light": 1}
    assert report["off_mm"] == [pytest.approx(30., abs=3.)]
    assert moved[0] == blocks[0] and moved[2] == blocks[2]
    assert off([moved[1]], shown[1])[0] < .003 and off([moved[3]], shown[3])[0] < .003


def test_what_a_jaw_holds_is_read_from_the_width_it_stops_at():
    assert [fidelity._between(PARAMETERS, width) for width in (.0002, .026, .0455, .0415)] == \
        ["nothing", "thickness", "width", "width"]


def test_a_jaw_turned_around_on_its_way_shut_held_nothing():
    width, force = np.full(100, .0345), np.zeros(100)
    assert fidelity._held(PARAMETERS, width, force + .8, 99) == "nothing"           # barely touched
    assert fidelity._held(PARAMETERS, np.linspace(.1, .03, 100), force + 20., 99) == "nothing"      # still closing
    assert fidelity._held(PARAMETERS, width - .009, force + 25., 99) == "thickness"


def test_a_replay_has_the_camera_where_the_arm_met_things_for_the_one_pose_that_was_found_off():
    from dfc_skill_server import fidelity as measured

    found, off = measured.CAMERA_FOUND_OFF
    pose = np.array(PARAMETERS["T_base_camera"], dtype=float)
    assert measured._camera_where_the_arm_met_things(PARAMETERS) is PARAMETERS       # some other pose
    pose[:3, 3] = found
    asked = {**PARAMETERS, "T_base_camera": pose.tolist()}
    moved = measured._camera_where_the_arm_met_things(asked)
    np.testing.assert_allclose(fidelity.camera_on_table(moved)[:3, 3] - fidelity.camera_on_table(asked)[:3, 3], off, atol=1e-9)
    np.testing.assert_allclose(asked["T_base_camera"], pose)                         # the rig's own is not touched


def test_an_arm_that_runs_behind_its_targets_is_measured_as_that_delay():
    t = np.arange(0, 4., 1 / RATE)
    target = np.stack([.4 * np.sin(1.5 * t + phase) for phase in range(7)], axis=1)
    late = np.stack([.4 * np.sin(1.5 * (t - .15) + phase) for phase in range(7)], axis=1)
    assert fidelity._lag(target, late, RATE) == pytest.approx(.15, abs=.01)
    assert fidelity._lag(target, target, RATE) == pytest.approx(0., abs=1e-6)
    assert fidelity._lag(np.zeros((400, 7)), np.zeros((400, 7)), RATE) is None      # an arm that stood still


def test_two_traces_alike_compare_as_the_same_and_a_grasp_that_held_nothing_differs():
    grip = [(1., 1., .0455), (3., 0., .1)]
    real, same = trace(4., grip), trace(4., grip)
    empty = trace(4., [(1., 1., 0.), (3., 0., .1)])
    report = fidelity.compare(PARAMETERS, real, same)
    assert report["summary"]["grasps"] == report["summary"]["grasps_same_outcome"] == 1
    assert report["summary"]["arm"]["right"]["tool_apart_max_mm"] == 0
    grasp = fidelity.compare(PARAMETERS, real, empty)["spans"][1]
    assert not grasp["same_outcome"]
    assert (grasp["jaw"]["real"]["gripped"], grasp["jaw"]["sim"]["gripped"]) == ("width", "nothing")
    assert grasp["jaw"]["real"]["close_s"] == pytest.approx(.3, abs=.02)


@pytest.fixture(scope="module")
def interface(tmp_path_factory):
    runtime = tmp_path_factory.mktemp("runtime")
    (runtime / "calibrations").mkdir()
    (runtime / "calibrations" / "static_stereo.json").write_text(json.dumps(
        {**PARAMETERS, "calibration_sources": {"static": "a test"}}))
    return rig_interface.load("bimanual", runtime)


@needs_simulator
def test_a_replay_measured_against_itself_is_the_same_and_against_slippery_pads_is_not(interface):
    """The right hand comes down over a block lying flat, closes, lifts it and sets it down again."""
    from dual_flexiv_control.tools.kinematics import ArmKinematics

    kin, tool = ArmKinematics(), np.array(PARAMETERS["T_flange_tcp"])
    base = tower_world.bases(PARAMETERS)["right"]
    start = np.array(tower_world.START_Q["right"])
    hand = base @ kin.fk(start, tool=tool)
    block = flat(float(hand[0, 3]), float(hand[1, 3]), float(np.arctan2(hand[1, 1], hand[0, 1])))

    def at(height, seed):
        goal = hand.copy()
        goal[2, 3] = height
        return np.array(kin.ik(np.linalg.inv(base) @ goal, seed, tool=tool).q)

    low, high = at(.021, start), None
    high = at(.12, low)
    plan = [(start, 0., 1.), (low, 0., 2.5), (low, 1., 1.), (high, 1., 2.), (low, 1., 2.), (low, 0., 1.), (high, 0., 1.5)]
    q_cmd, grip, q = [], [], start
    for goal, command, seconds in plan:
        for step in np.linspace(0, 1, round(seconds * RATE), endpoint=False):
            q_cmd.append(q + (goal - q) * (3 * step ** 2 - 2 * step ** 3))
            grip.append(command)
        q = goal
    n = len(q_cmd)
    asked = Trace(RATE, {"left": np.tile(tower_world.START_Q["left"], (n, 1)), "right": np.array(q_cmd)},
                  {"left": np.full(n, np.nan), "right": np.array(grip)},
                  {"left": np.tile(tower_world.START_Q["left"], (n, 1)), "right": np.array(q_cmd)},
                  # Only what tells a replay which jaw is alive and how wide it starts.
                  {"left": np.zeros((n, 3)), "right": np.stack([np.where(np.array(grip) > .5, .05, .1)] * 3, axis=1)})
    spans = fidelity.segments(asked)
    times = fidelity.look_times(asked, spans)
    truth = fidelity.replay(asked, interface, PARAMETERS, [block], times=times, pictures=True)
    assert fidelity._between(PARAMETERS, truth.gripper["right"][spans[1]["release"] - 1, 0]) == "width"
    spans = fidelity.segments(truth)
    again = fidelity.replay(asked, interface, PARAMETERS, [block], times=times, looks=truth.looks)
    whole = fidelity.compare(PARAMETERS, truth, again, spans)
    same = whole["summary"]
    # A span says which looks show the table as it began and ended, wherever its table numbers are from one.
    assert [look["t"] for look in whole["looks"]] == [round(t, 2) for t in times]
    for row in whole["spans"]:
        for look, number in (("before", "apart_before_blocks"), ("after", "apart_after_blocks")):
            assert (row["looks"][look] is None) == (row["table"][number] is None)
            assert row["looks"][look] is None or 0 <= row["looks"][look] < len(times)
    assert any(row["looks"]["before"] is not None and row["looks"]["after"] is not None for row in whole["spans"])
    assert same["grasps_same_outcome"] == same["grasps"] == 1
    assert same["arm"]["right"]["tool_apart_max_mm"] == 0 and same["blocks_drifted"]["blocks"] == 0
    assert same["table_apart_blocks"]["worst_after_a_span"] == 0
    # Left to itself, as a measurement is unless asked otherwise: the same world still comes out the same.
    alone = fidelity.compare(PARAMETERS, truth, fidelity.replay(asked, interface, PARAMETERS, [block], times=times),
                             spans)
    assert alone["summary"]["blocks_drifted"] is None and all(look["put_right"] is None for look in alone["looks"])
    assert alone["summary"]["start_at_rest"]["blocks_moved"] == 0
    assert alone["summary"]["grasps_same_outcome"] == 1
    assert alone["summary"]["table_apart_blocks"]["worst_after_a_span"] == 0
    slippery = fidelity.replay(asked, interface, PARAMETERS, [block], times=times, looks=truth.looks,
                               physics={"pad_friction": .01})
    report = fidelity.compare(PARAMETERS, truth, slippery, spans)
    grasp = next(row for row in report["spans"] if row["kind"] == "grasp")
    # The block slid out as the hand went up: by the time the jaw is told to open it holds nothing.
    assert (grasp["jaw"]["real"]["kept"], grasp["jaw"]["sim"]["kept"]) == ("width", "nothing")
    assert not grasp["same_outcome"] and report["summary"]["grasps_same_outcome"] == 0
    with pytest.raises(RuntimeError, match="no physics value"):
        fidelity.replay(asked, interface, PARAMETERS, [block], physics={"gravity": 1.})


@needs_simulator
def test_a_block_put_somewhere_shows_there_at_once_in_the_picture_and_when_read_back(interface):
    from dual_flexiv_control.real2sim.table_backend import TableBackend

    arms = {side: {"side": side, "q": list(tower_world.START_Q[side]), "jaw": False} for side in ("left", "right")}
    backend = TableBackend(interface, PARAMETERS, [fidelity.parking(PARAMETERS, 0)], sides=list(arms), rate_hz=RATE,
                           device="cpu", arms=arms, wrists={})
    try:
        backend.serve({"op": "start"})
        depth, _ = backend.static_depth()
        assert not tower_world.block_masks(PARAMETERS, backend.blocks, depth).any()     # waiting: out of the picture
        for block in (flat(-.1, -.1, .4), flat(.1, .0, 1.2)):
            backend.place([block])
            depth, _ = backend.static_depth()                  # no step in between
            assert np.allclose(backend.blocks[0], block, atol=1e-5)
            found, _ = blocks_from_depth.reconstruct(PARAMETERS, depth, count=1)
            assert len(found) == 1 and off(found, block)[0] < .003
    finally:
        backend.close()


def test_a_rollout_is_scored_until_its_last_skill_ended():
    from dfc_skill_server.fidelity import skill_end

    where = {"launch": "a", "report": {"attempts": [{"ended": 10.}, {"ended": 25.5}, {"started": 26.}]}}
    assert skill_end(where) == 25.5
    with pytest.raises(ValueError, match="does not say"):
        skill_end({"launch": "a", "report": {}})
