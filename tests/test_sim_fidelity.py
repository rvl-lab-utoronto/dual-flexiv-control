"""The fidelity measurement: cutting a rollout into spans, finding blocks from above, putting the
simulated blocks right, and comparing two traces. The last tests replay a short trace on the
simulated table and need RoboSimStudio (``~/dfc-sim/.venv``)."""

import json

import numpy as np
import pytest

from dual_flexiv_control import rig_interface
from dual_flexiv_control.real2sim import fidelity, tower_world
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


def trace(seconds=4., grip=()):
    """Both arms still; the right jaw told ``grip`` as (second, command, width it comes to rest at)."""
    n = round(seconds * RATE)
    q = {side: np.tile(tower_world.START_Q[side], (n, 1)) for side in ("left", "right")}
    command, width = np.full(n, np.nan), np.full(n, .1)
    for at, value, rest in grip:
        start = round(at * RATE)
        command[start:] = value
        ramp = np.linspace(width[start - 1], rest, 30)       # 0.3 s to get there
        width[start:start + 30] = ramp[:n - start]
        width[start + 30:] = rest
    gripper = {"left": np.zeros((n, 3)), "right": np.stack([width, np.zeros(n), np.zeros(n)], axis=1)}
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


def test_blocks_are_found_flat_stacked_touching_and_cut_off_by_the_edge_of_the_picture():
    placed = [(-.2, -.1, .3, 0), (.0, .0, -.6, 0), (.0, .0, -.6 + np.pi / 2, 1),   # one across another
              (.2, -.2, 1.2, 0), (.2 + .051 * np.cos(1.2 + np.pi / 2), -.2 + .051 * np.sin(1.2 + np.pi / 2), 1.2, 0),
              (.3, .1, .1, 0)]
    # The camera's picture ends in a slanted line across the last block.
    top = table_from_above(placed, hidden=lambda xy: xy[..., 0] + .3 * xy[..., 1] > .36)
    found, report = fidelity.find_blocks(PARAMETERS, top)
    assert report["table_level_mm"] == pytest.approx(2., abs=.1) and report["blocks"] == 6
    for x, y, yaw, layer in placed:
        near = min(found, key=lambda block: np.hypot(block[0] - x, block[1] - y) + abs(block[2] - .03 * (layer + .5)))
        assert np.hypot(near[0] - x, near[1] - y) < .004 and near[2] == pytest.approx(.03 * (layer + .5))
        axis = fidelity._long_axis(near)
        assert abs(axis @ [np.cos(yaw), np.sin(yaw), 0.]) > np.cos(np.radians(2.))


def test_wood_that_is_no_block_at_rest_is_left_out_and_counted():
    top = table_from_above([(-.2, .0, 0., 0)])
    top[500:540, 100:140] = .02 + .002           # a lump 80 mm square and 20 mm high
    found, report = fidelity.find_blocks(PARAMETERS, top)
    assert len(found) == 1 and report["wood_not_placed_blocks"] == pytest.approx(.08 * .08 / (.15 * .05), abs=.1)


def test_a_block_somewhere_else_counts_as_one_block_out_of_place_and_an_arm_hides_what_is_under_it():
    here, there = table_from_above([(.0, .0, 0., 0)]), table_from_above([(.0, .2, 0., 0)])
    apart = fidelity.out_of_place(PARAMETERS, Look(0., here), Look(0., there))
    assert apart["blocks"] == pytest.approx(1., abs=.05)
    assert fidelity.out_of_place(PARAMETERS, Look(0., here), Look(0., here))["blocks"] == 0
    arm = np.zeros(here.shape, dtype=bool)
    arm[np.abs(there - there.min()) > .01] = True                      # an arm over the simulated block
    hidden = fidelity.out_of_place(PARAMETERS, Look(0., here), Look(0., there, arm=arm))
    assert hidden["blocks"] == pytest.approx(.5, abs=.05)              # only the real one still shows


def test_putting_right_moves_the_block_that_drifted_and_leaves_the_rest_and_what_is_under_an_arm():
    real = Look(0., table_from_above([(-.2, .0, 0., 0), (.1, .1, .5, 0), (.3, -.2, 1., 0)]))
    blocks = [[-.2, .001, .015, 1., 0., 0., 0.],                       # a millimetre off: where it should be
              [.13, .1, .015, *fidelity._quat(.5, "flat")],            # 30 mm off
              [.3, -.17, .015, *fidelity._quat(1., "flat")]]            # 30 mm off, under an arm
    arm = np.zeros(real.heights.shape, dtype=bool)
    at = np.floor((np.array([.3, -.17]) + HALF) / CELL_M).astype(int)
    arm[at[0] - 5:at[0] + 5, at[1] - 5:at[1] + 5] = True
    moved, report = fidelity.put_right(PARAMETERS, real, Look(0., real.heights, arm=arm, blocks=blocks))
    assert report == {"made_out": 3, "of": 3, "moved": 1, "off_mm": [pytest.approx(30., abs=3.)], "under_arm": 1}
    assert moved[0] == blocks[0] and moved[2] == blocks[2]
    assert moved[1][0] == pytest.approx(.1, abs=.003) and moved[1][1] == pytest.approx(.1, abs=.003)


def test_what_a_jaw_holds_is_read_from_the_width_it_stops_at():
    assert [fidelity._between(PARAMETERS, width) for width in (.0002, .026, .0455, .0415)] == \
        ["nothing", "thickness", "width", "width"]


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
    block = [float(hand[0, 3]), float(hand[1, 3]), .015, *fidelity._quat(float(np.arctan2(hand[1, 1], hand[0, 1])), "flat")]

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
    truth = fidelity.replay(asked, interface, PARAMETERS, [block], times=times)
    assert fidelity._between(PARAMETERS, truth.gripper["right"][spans[1]["release"] - 1, 0]) == "width"
    spans = fidelity.segments(truth)
    again = fidelity.replay(asked, interface, PARAMETERS, [block], times=times, looks=truth.looks)
    same = fidelity.compare(PARAMETERS, truth, again, spans)["summary"]
    assert same["grasps_same_outcome"] == same["grasps"] == 1
    assert same["arm"]["right"]["tool_apart_max_mm"] == 0 and same["blocks_drifted"]["blocks"] == 0
    assert same["table_apart_blocks"]["worst_after_a_span"] == 0
    slippery = fidelity.replay(asked, interface, PARAMETERS, [block], times=times, looks=truth.looks,
                               physics={"pad_friction": .01})
    report = fidelity.compare(PARAMETERS, truth, slippery, spans)
    grasp = next(row for row in report["spans"] if row["kind"] == "grasp")
    # The block slid out as the hand went up: by the time the jaw is told to open it holds nothing.
    assert (grasp["jaw"]["real"]["kept"], grasp["jaw"]["sim"]["kept"]) == ("width", "nothing")
    assert not grasp["same_outcome"] and report["summary"]["grasps_same_outcome"] == 0
    with pytest.raises(RuntimeError, match="no physics value"):
        fidelity.replay(asked, interface, PARAMETERS, [block], physics={"gravity": 1.})
