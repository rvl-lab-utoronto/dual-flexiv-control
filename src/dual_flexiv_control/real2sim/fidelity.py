"""How closely the simulated table follows the real one, measured on one rollout.

A rollout is a :class:`Trace`: on one clock, what each arm and jaw was told and
what they did, and the table as the static camera saw it at a few moments
(:class:`Look`). The measurement plays a recorded trace's commands to the
simulated table (:func:`replay`), which gives a second trace of the same
shape, and compares the two span by span (:func:`compare`).

The spans are the rollout's **interactions**, cut where the recording itself
marks them (:func:`segments`): a grasp runs from the command that starts a jaw
closing to the moment the jaw has come to rest after the command that opens it
again, and the moves are what lies between. What is compared in each:

- the arm: where the tool point is under the same targets, and how far each
  arm runs behind its targets;
- the jaw: how long it takes to close and to open, the width it stops at, and
  what that width says is between the pads (nothing, a block by its
  thickness, a block by its width);
- the blocks: the table's height seen from above at the span's start and at
  its end, real against simulated, as the area where the two disagree by more
  than half a block's thickness, counted in blocks.

The simulated table starts from the blocks made out in the recording's first
look, the last picture before an arm moves (``blocks_from_depth.reconstruct``:
blocks lying apart, flush against each other, or leaning in a heap). A block
that picture does not show (wholly behind others) waits at a far corner of the
table (:func:`parking`) until a later look shows it. So that one span's
difference does not spoil the next, at every look after that (where each span
starts and ends, and halfway through each move) the blocks are put where the
recording shows them (:func:`put_right`), and how far each had drifted since
the last look is part of the span's report. A block the camera could not make
out then (under an arm, behind others) stays where the simulation has it.

Nothing here knows where a trace came from. ``dfc_skill_server.fidelity``
reads one from a recording, and a replay's own trace can stand in for a
recording to check the measurement itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CELL_M = .002  # the grid the table's height is compared on
# A jaw is at rest once its width stays within this of where it ends up: the test the simulated
# table's own ``moving`` flag makes (half a millimetre in 20 ms), applied to both traces alike.
REST_M = .0005
# What stands above the table and is not a block is an arm. The real arm is where the simulated
# one is to within its tracking error, so the comparison leaves out this much around it.
ARM_MARGIN_M = .012
# ``blocks_from_depth.reconstruct`` places a block it sees well to about two millimetres. A simulated block nearer than this to
# where the recording shows it, and turned less than TURN_RAD from it, is where it should be.
OFF_M = .005
TURN_RAD = np.radians(3.)


class Kept:
    """A depth picture held in memory, read the way a recording's is."""

    def __init__(self, depth):
        self.depth = depth

    def __call__(self):
        return self.depth, None


@dataclass
class Look:
    """The table from above at one moment: the height of what the static camera saw in each cell."""

    t: float
    heights: np.ndarray                 # metres above the table top, nan where the camera saw nothing
    arm: np.ndarray | None = None       # a simulated look: the cells an arm covers
    blocks: list | None = None          # a simulated look: where every block was
    put_right: dict | None = None       # a simulated look: what :func:`put_right` found and did here
    after: "Look | None" = None         # a simulated look: the table once blocks were put right, if any were
    picture: object = None              # a call giving the camera's own depth picture (metres, nan) and colour picture or None
    arm_pixels: np.ndarray | None = None  # a simulated look: the picture's pixels that show an arm


@dataclass
class Trace:
    rate_hz: float
    q_cmd: dict                         # side -> (n, 7) joint targets
    grip_cmd: dict                      # side -> (n,) 0 open to 1 closed, nan while none was given
    q: dict                             # side -> (n, 7) measured joints
    gripper: dict                       # side -> (n, 3) width m, force N, moving
    looks: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(next(iter(self.q.values())))

    @property
    def sides(self) -> list:
        return list(self.q)

    def jaws(self) -> list:
        """The arms whose hand opened or closed at all."""
        return [side for side in self.sides if np.ptp(self.gripper[side][:, 0]) > 2 * REST_M]


# The table from above ------------------------------------------------------------------------

def camera_on_table(parameters: dict) -> np.ndarray:
    """The static camera's pose in the tabletop frame."""
    table = np.array(parameters["table"]["pose"], dtype=float)
    table[:3, 3] += table[:3, 2] * (parameters["table"]["size"][2] / 2)
    return np.linalg.inv(table) @ np.array(parameters["T_base_camera"], dtype=float)


def points(parameters: dict, depth) -> np.ndarray:
    """Each pixel of the static camera's depth picture as a point in the tabletop frame."""
    depth = np.asarray(depth, dtype=float)
    K, camera = np.array(parameters["K"], dtype=float), camera_on_table(parameters)
    v, u = np.indices(depth.shape)
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(depth.shape)], -1)
    return (rays * depth[..., None]) @ camera[:3, :3].T + camera[:3, 3]


def _cells(parameters: dict, xy):
    half = np.array(parameters["table"]["size"][:2], dtype=float) / 2
    shape = np.ceil(2 * half / CELL_M).astype(int)
    index = np.floor((np.asarray(xy) + half) / CELL_M).astype(int)
    inside = ((index >= 0) & (index < shape)).all(axis=-1)
    return shape, index, inside


def heights(parameters: dict, depth, mask=None) -> np.ndarray:
    """The highest thing the camera saw over each cell of the table, nan where it saw nothing.

    With ``mask`` (pixels), instead whether each cell's highest point is one of those pixels.
    """
    depth = np.asarray(depth, dtype=float)
    seen = np.isfinite(depth) & (depth > 0)
    cloud = points(parameters, np.where(seen, depth, 1.))
    shape, index, inside = _cells(parameters, cloud[..., :2])
    keep = seen & inside
    cell, z = index[keep], cloud[keep][:, 2]
    order = np.argsort(z)                       # the last write of a cell is its highest point
    top = np.full(shape, np.nan, dtype=np.float32)
    top[cell[order, 0], cell[order, 1]] = z[order]
    if mask is None:
        return top
    owner = np.zeros(shape, dtype=bool)
    owner[cell[order, 0], cell[order, 1]] = np.asarray(mask, dtype=bool)[keep][order]
    return owner


def table_level(top: np.ndarray) -> float:
    """Where the bare table reads in a height map: the calibration's own offset, to take off."""
    near = top[np.isfinite(top) & (np.abs(top) < .01)]
    return float(np.median(near)) if len(near) else 0.


def parking(parameters: dict, index: int) -> list:
    """Where block ``index`` waits while no look has shown where it is: flat at a far corner of
    the table, past the sides of the static camera's picture and out of both arms' reach."""
    length, width, thick = (float(v) for v in parameters["block_size_m"])
    half = np.array(parameters["table"]["size"][:2], dtype=float) / 2
    column, row = divmod(int(index), 5)
    side = -1. if column % 2 == 0 else 1.
    x = side * (half[0] - length / 2 - .025 - (column // 2) * (length + .02))
    y = half[1] - width / 2 - .03 - row * (width + .012)
    return [float(x), float(y), thick / 2, 1., 0., 0., 0.]


def _waits(parameters: dict, block, index: int) -> bool:
    return bool(np.linalg.norm(np.array(block[:2], dtype=float) - parking(parameters, index)[:2]) < .02)


def _around(parameters: dict, pixels, depth) -> np.ndarray:
    """The pixels within ARM_MARGIN_M of some marked ones, at the depth those are seen at."""
    import cv2

    if pixels is None or not pixels.any():
        return np.zeros(np.shape(depth), dtype=bool)
    nearest = float(np.nanmin(np.where(pixels, depth, np.nan)))
    reach = int(np.ceil(ARM_MARGIN_M * float(parameters["K"][0][0]) / max(.2, nearest)))
    return cv2.dilate(pixels.astype(np.uint8), np.ones((2 * reach + 1,) * 2, np.uint8)).astype(bool)


def start_blocks(parameters: dict, real: Look, sim: Look, count: int) -> tuple[list, dict]:
    """Every block's place at the start: where the recording's first look shows it, or waiting.

    ``sim`` is the simulated table at that moment with the arms alone, which says where in the
    picture an arm is. The report is the reconstruction's, with how many of ``count`` it placed.
    """
    from .blocks_from_depth import reconstruct

    depth, colour = real.picture()
    found, report = reconstruct(parameters, depth, ignore=_around(parameters, sim.arm_pixels, depth),
                                colour=colour, count=count)
    blocks = found + [parking(parameters, index) for index in range(len(found), count)]
    return blocks, {"blocks": len(found), "of": int(count),
                    **{key: report[key] for key in ("table_level_mm", "wood_accounted_for",
                                                    "wood_not_placed_blocks", "each")},
                    "poses": [[round(float(v), 5) for v in block] for block in found]}


def out_of_place(parameters: dict, real: Look, sim: Look) -> dict:
    """How much of the table the two looks disagree on, in blocks.

    A cell disagrees when both cameras saw it, no arm is over it, and the two heights differ by
    more than half a block's thickness. A block that lies somewhere else shows twice, where it is
    and where it is not, so the area is counted in pairs of a block's broad face.
    """
    import cv2

    length, width, thick = (float(v) for v in parameters["block_size_m"])
    a, b = real.heights - table_level(real.heights), sim.heights - table_level(sim.heights)
    both = np.isfinite(a) & np.isfinite(b)
    if sim.arm is not None:
        reach = int(np.ceil(ARM_MARGIN_M / CELL_M))
        both &= ~cv2.dilate(sim.arm.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=reach).astype(bool)
    apart = both & (np.abs(np.where(both, a - b, 0.)) > thick / 2)
    return {"blocks": round(float(apart.sum() * CELL_M ** 2 / (2 * length * width)), 2),
            "compared_m2": round(float(both.sum() * CELL_M ** 2), 3), "cells": apart}


def put_right(parameters: dict, real: Look, sim: Look) -> tuple[list, dict]:
    """The simulated look's blocks with those the real look shows somewhere else moved there.

    The real picture is read knowing where the simulation has each block: one the picture still
    shows there is that block, moved only as far as the picture says. What else the picture shows
    is paired with the simulated blocks it does not show where they are (the pairing with the
    least total distance: the blocks are alike), and with blocks still waiting to be seen. A pair
    further apart than the picture places a block is a block that drifted: it takes the real pose,
    unless an arm stands over either place in the simulation, where the real camera's view is no
    better and the next look will tell. A simulated block behind something stays where it is.
    """
    from scipy.optimize import linear_sum_assignment

    from .blocks_from_depth import reconstruct, turned

    blocks = [list(block) for block in sim.blocks or []]
    report = {"made_out": 0, "of": len(blocks), "moved": 0, "off_mm": [], "under_arm": 0, "came_to_light": 0}
    if not blocks or real.picture is None:
        return blocks, report
    depth, colour = real.picture()
    waiting = {index for index, block in enumerate(blocks) if _waits(parameters, block, index)}
    known = [index for index in range(len(blocks)) if index not in waiting]
    found, seen = reconstruct(parameters, depth, ignore=_around(parameters, sim.arm_pixels, depth), colour=colour,
                              count=len(blocks), expected=[blocks[index] for index in known])
    report.update(made_out=len(found), wood_accounted_for=seen["wood_accounted_for"])
    there, fresh = {}, []               # where the picture shows a simulated block; what it shows besides
    for index, row in enumerate(seen["each"]):
        if row["was"] is None:
            fresh.append(index)
        else:
            there[known[row["was"]]] = found[index]
    behind = {known[index] for index in seen["expected_hidden"]}
    loose = [index for index in range(len(blocks)) if index not in there and index not in behind]
    if fresh and loose:
        # A waiting block is taken only when no block on the table is unaccounted for.
        apart = np.array([[np.linalg.norm(np.subtract(found[f][:3], blocks[index][:3])) + (10. if index in waiting else 0.)
                           for index in loose] for f in fresh])
        for row, column in zip(*linear_sum_assignment(apart)):
            there[loose[column]] = found[fresh[row]]
    half = np.array(parameters["table"]["size"][:2], dtype=float) / 2
    arm = (np.argwhere(sim.arm) + .5) * CELL_M - half if sim.arm is not None else np.zeros((0, 2))
    reach = float(parameters["block_size_m"][0]) / 2 + ARM_MARGIN_M
    for index, place in there.items():
        apart = float(np.linalg.norm(np.subtract(place[:3], blocks[index][:3])))
        if apart <= OFF_M and turned(place, blocks[index]) <= TURN_RAD:
            continue
        places = [place] if index in waiting else [place, blocks[index]]
        if len(arm) and min(np.linalg.norm(arm - np.array(spot[:2]), axis=1).min() for spot in places) < reach:
            report["under_arm"] += 1
            continue
        blocks[index] = [float(v) for v in place]
        if index in waiting:
            report["came_to_light"] += 1
        else:
            report["moved"] += 1
            report["off_mm"].append(round(1000 * apart, 1))
    return blocks, report


# Spans -----------------------------------------------------------------------------------------

def _rest(width: np.ndarray, start: int, stop: int) -> int:
    """The sample in ``[start, stop)`` from which the jaw stays where it ends up there."""
    span = width[start:stop]
    if not len(span):
        return start
    away = np.flatnonzero(np.abs(span - span[-1]) > REST_M)
    return start + (int(away[-1]) + 1 if len(away) else 0)


def segments(trace: Trace) -> list:
    """The rollout cut into grasps and the moves between them, in order.

    A grasp belongs to one jaw: it starts at the first command that closes the jaw further (after
    it was last opened), and ends when the jaw has come to rest after the next command that opens
    it. ``close`` is the last closing command before that, ``grip`` when the jaw came to rest after
    it. A grasp the recording ends in the middle of stops there (``open_ended``). Jaws that never
    moved make no grasps: what an arm does with a hand stuck shut is part of the moves.
    """
    grasps = []
    for side in trace.jaws():
        command = trace.grip_cmd[side]
        given = np.flatnonzero(np.isfinite(command))
        if not len(given):
            continue
        held = command.copy()
        held[:given[0]] = command[given[0]]
        changes = [int(index) for index in np.flatnonzero(np.diff(held) != 0) + 1]
        width = trace.gripper[side][:, 0]
        # The first command has none before it to compare with: what the jaw then did says which it was.
        first = int(given[0])
        came_to = width[_rest(width, first, changes[0] if changes else trace.n)]
        if abs(came_to - width[first]) > 2 * REST_M:
            changes.insert(0, first)
        current = None
        for position, index in enumerate(changes):
            closing = came_to < width[first] if index == first else held[index] > held[index - 1]
            following = int(changes[position + 1]) if position + 1 < len(changes) else trace.n
            if closing:
                if current is None:
                    current = {"kind": "grasp", "side": side, "start": int(index)}
                current["close"] = int(index)
                current["grip"] = _rest(trace.gripper[side][:, 0], int(index), following)
            elif current is not None:
                current["release"] = int(index)
                current["end"] = max(int(index) + 1, _rest(trace.gripper[side][:, 0], int(index), following))
                grasps.append(current)
                current = None
        if current is not None:
            grasps.append({**current, "release": trace.n - 1, "end": trace.n - 1, "open_ended": True})
    grasps.sort(key=lambda grasp: grasp["start"])
    spans, at = [], 0
    for grasp in grasps:
        if grasp["start"] > at:
            spans.append({"kind": "move", "start": at, "end": grasp["start"]})
        spans.append(grasp)
        at = max(at, grasp["end"])
    if at < trace.n - 1:
        spans.append({"kind": "move", "start": at, "end": trace.n - 1})
    return spans


def look_times(trace: Trace, spans: list) -> list:
    """The moments the table is looked at: just before an arm first moves (until then people may
    still be setting the blocks out), where each span starts and ends after that, and halfway
    through each move."""
    moved = np.zeros(trace.n, dtype=bool)
    for side in trace.sides:
        moved |= np.abs(trace.q[side] - trace.q[side][0]).max(axis=1) > .01
    first = max(0, int(np.argmax(moved)) - round(.2 * trace.rate_hz)) if moved.any() else 0
    samples = {*(span["start"] for span in spans), *(span["end"] for span in spans),
               *((span["start"] + span["end"]) // 2 for span in spans if span["kind"] == "move")}
    return [sample / trace.rate_hz for sample in sorted({first, *(sample for sample in samples if sample > first)})]


# The simulated side ----------------------------------------------------------------------------

def replay(trace: Trace, interface: dict, parameters: dict, blocks=None, *, count: int | None = None,
           start: Look | None = None, times=(), looks=(), device: str = "cpu", physics: dict | None = None,
           log=None, progress=None, pictures: bool = False, record=None) -> Trace:
    """The simulated table under ``trace``'s commands: the same samples, and a look at each of ``times``.

    The table starts with ``blocks``, or without them with the ``count`` blocks a recording's
    ``start`` look shows (:func:`start_blocks`; the result's ``start`` is its report). With
    ``looks`` (a recording's, at those same times) the blocks are put right at each one
    (:func:`put_right`): the simulated look is taken first, as the span before it left the table.
    ``pictures`` keeps each simulated look's depth picture, for the result to stand in for a recording.
    ``record`` (a file and a rate in Hz) writes every simulated body's pose that often, timed like the
    trace, for the simulator's viewer to show the replay later; the result's ``recorded`` says how much.

    The arms start where the recording's did, with the jaws as wide. No workspace gate is asked:
    these are commands the rig already carried out. ``physics`` are values of the simulated world
    to use in place of its own (see ``dfc_sim_world.world.PHYSICS``).
    """
    from .table_backend import TableBackend
    from .tower_world import block_masks

    sides, jaws = trace.sides, trace.jaws()
    arms = {side: {"side": side, "q": [float(v) for v in trace.q[side][0]], "jaw": side in jaws} for side in sides}
    world = {"arms": arms, "wrists": {}}
    if jaws:
        world["width"] = float(trace.gripper[jaws[0]][0, 0])
    if physics:
        world["physics"] = dict(physics)
    found = None
    if blocks is None and (count is None or start is None):
        raise ValueError("without blocks a replay needs how many there are and the look that shows them")
    # The table is built with every block waiting and the blocks are then put in place, whichever
    # way they are known: two replays of the same blocks are then the same to the last digit.
    waiting = [parking(parameters, index) for index in range(len(blocks) if blocks is not None else int(count))]
    backend = TableBackend(interface, parameters, waiting, sides=sides, rate_hz=trace.rate_hz, device=device,
                           log=log, **world)
    try:
        n = trace.n
        q = {side: np.zeros((n, 7)) for side in sides}
        gripper = {side: np.zeros((n, 3)) for side in sides}
        taken, due = [], sorted(float(t) for t in times)
        shown = {round(look.t, 4): look for look in looks}

        def shot(t):
            depth, _ = backend.static_depth()
            placed = [list(block) for block in backend.blocks]
            arm = np.isfinite(depth) & (points(parameters, np.where(np.isfinite(depth), depth, 1.))[..., 2] > .004)
            if placed:
                arm &= ~block_masks(parameters, placed, depth, margin_m=.004).any(axis=0)
            return Look(t, heights(parameters, depth), heights(parameters, depth, mask=arm), placed, arm_pixels=arm,
                        picture=Kept(depth) if pictures else None)

        def keep(index, streams):
            for side in sides:
                q[side][index] = streams[f"{side}/q"]
                gripper[side][index] = streams[f"{side}/gripper"]
            while due and due[0] <= index / trace.rate_hz + 1e-9:
                look = shot(due.pop(0))
                real = shown.get(round(look.t, 4))
                if real is not None and index > 0:
                    moved, look.put_right = put_right(parameters, real, look)
                    if look.put_right["moved"]:
                        backend.place(moved)
                        look.after = shot(look.t)
                taken.append(look)

        first = backend.serve({"op": "start"})["streams"]
        if blocks is None:
            blocks, found = start_blocks(parameters, start, shot(0.), int(count))
        backend.place(blocks)
        if record is not None:
            backend.record(float(record[1]), record[0])
        keep(0, first)
        for index in range(1, n):
            targets = {side: trace.q_cmd[side][index - 1].tolist() for side in sides}
            grip = {side: float(trace.grip_cmd[side][index - 1]) for side in jaws
                    if np.isfinite(trace.grip_cmd[side][index - 1])}
            reply = backend.step(targets, grip, {})
            if "streams" not in reply:
                raise RuntimeError(f"the simulated table refused a recorded command: {reply}")
            keep(index, reply["streams"])
            if progress is not None and index % 2000 == 0:
                progress(index, n)
        result = Trace(trace.rate_hz, trace.q_cmd, trace.grip_cmd, q, gripper, taken)
        result.physics = backend.physics
        result.start, result.blocks = found, [list(block) for block in blocks]
        result.recorded = None if record is None else {"hz": float(record[1]), **backend.save()}
        return result
    finally:
        backend.close()


# The comparison --------------------------------------------------------------------------------

def _between(parameters: dict, width: float) -> str:
    """What a jaw that stopped at ``width`` has between its pads."""
    _, across, thick = (float(v) for v in parameters["block_size_m"])
    names = {0.: "nothing", thick: "thickness", across: "width"}
    return names[min(names, key=lambda size: abs(width - size))]


def _lag(q_cmd: np.ndarray, q: np.ndarray, rate_hz: float):
    """How far the arm runs behind its targets, in seconds: the delay that best explains the gap
    between the two while the targets move. None for a span in which they hardly do."""
    speed = np.gradient(q_cmd, axis=0) * rate_hz
    power = float((speed ** 2).sum())
    if power < 1e-3 * len(q_cmd):       # under about 0.03 rad/s all span long
        return None
    return float(((q_cmd - q) * speed).sum() / power)


def _jaw(parameters: dict, trace: Trace, span: dict) -> dict:
    """One trace's side of a grasp, cut at the span's own commands."""
    width, force = trace.gripper[span["side"]][:, 0], trace.gripper[span["side"]][:, 1]
    release = span["release"]
    grip = _rest(width, span["close"], max(span["close"] + 1, release))
    end = _rest(width, release, max(release + 1, span["end"] + 1)) if not span.get("open_ended") else release
    held = width[grip:max(grip + 1, release)]
    return {"close_s": round((grip - span["close"]) / trace.rate_hz, 3),
            "open_s": None if span.get("open_ended") else round((end - release) / trace.rate_hz, 3),
            "width_mm": round(1000 * float(np.median(held)), 1),
            "force_n": round(float(force[max(grip, release - 1)]), 1),
            "gripped": _between(parameters, float(width[grip])),
            "kept": _between(parameters, float(width[max(grip, release - 1)]))}


def compare(parameters: dict, real: Trace, sim: Trace, spans: list | None = None) -> dict:
    """Span by span, how the simulated trace differs from the real one."""
    from ..tools.kinematics import ArmKinematics

    from .blocks_from_depth import turned

    spans = segments(real) if spans is None else spans
    kin, tool = ArmKinematics(), np.array(parameters["T_flange_tcp"], dtype=float)
    rate = real.rate_hz
    step = max(1, round(rate / 50))             # the tool point 50 times a second is enough for its path
    tips = {}
    for name, trace in (("real", real), ("sim", sim)):
        for side in real.sides:
            tips[name, side] = np.array([kin.fk(q, tool=tool)[:3, 3] for q in trace.q[side][::step]])
    sim_looks = {round(look.t, 4): look for look in sim.looks}
    real_looks = {round(look.t, 4): look for look in real.looks}

    opening = min(real_looks, default=0.)

    def table(sample, put_right=False):
        """How far apart the two tables are at a look: as the simulation came to it, or once put right.
        Before the first look, the first look: nothing moved until then."""
        key = max(round(sample / rate, 4), opening)
        if key not in real_looks or key not in sim_looks:
            return None
        look = sim_looks[key]
        return out_of_place(parameters, real_looks[key], look.after if put_right and look.after else look)["blocks"]

    order = [round(look.t, 4) for look in sim.looks]

    def look(sample):
        """Which look shows the table at a sample: its place in the report's ``looks``, or None."""
        key = max(round(sample / rate, 4), opening)
        return order.index(key) if key in order and key in real_looks else None

    def drifted(a, b):
        """The blocks put right at the looks after sample ``a`` up to ``b``: what drifted in between."""
        reports = [look.put_right for look in sim.looks if a / rate + 1e-9 < look.t <= b / rate + 1e-9 and look.put_right]
        off = [mm for report in reports for mm in report["off_mm"]]
        return {"blocks": len(off), "furthest_mm": max(off, default=0.),
                "under_arm": sum(report["under_arm"] for report in reports)} if reports else None

    rows = []
    for index, span in enumerate(spans):
        a, b = span["start"], max(span["start"] + 1, span["end"])
        row = {"index": index, "kind": span["kind"], "t0": round(a / rate, 2), "t1": round(b / rate, 2), "arm": {}}
        for side in real.sides:
            apart = np.linalg.norm(tips["real", side][a // step:b // step + 1]
                                   - tips["sim", side][a // step:b // step + 1], axis=1)
            lags = [_lag(real.q_cmd[side][a:b], trace.q[side][a:b], rate) for trace in (real, sim)]
            row["arm"][side] = {
                "tool_apart_mm": {"rms": round(1000 * float(np.sqrt((apart ** 2).mean())), 2),
                                  "max": round(1000 * float(apart.max()), 2)},
                "behind_targets_ms": {name: None if lag is None else round(1000 * lag, 1)
                                      for name, lag in zip(("real", "sim"), lags)}}
        if span["kind"] == "grasp":
            row["side"] = span["side"]
            row["open_ended"] = bool(span.get("open_ended"))
            row["jaw"] = {"real": _jaw(parameters, real, span), "sim": _jaw(parameters, sim, span)}
            row["same_outcome"] = all(row["jaw"]["real"][key] == row["jaw"]["sim"][key]
                                      for key in ("gripped", "kept"))
        before, after = table(span["start"], put_right=True), table(span["end"])
        row["table"] = {"apart_before_blocks": before, "apart_after_blocks": after,
                        "added_blocks": None if before is None or after is None else round(after - before, 2),
                        "drifted": drifted(span["start"], span["end"])}
        row["looks"] = {"before": look(span["start"]), "after": look(span["end"])}
        rows.append(row)

    grasps = [row for row in rows if row["kind"] == "grasp"]
    held = [row for row in grasps if row["jaw"]["real"]["gripped"] != "nothing"]
    drifts = [row["table"]["drifted"] for row in rows if row["table"]["drifted"]]

    def middle(values):
        values = [value for value in values if value is not None]
        return None if not values else round(float(np.median(values)), 2)

    # The first look is before any arm moves: what the simulated blocks did until then they did on
    # their own, from where the start put them.
    settled = None
    if sim.looks and sim.looks[0].blocks and sim.blocks:
        settled = [round(1000 * float(np.linalg.norm(np.subtract(now[:3], put[:3]))), 1)
                   for now, put in zip(sim.looks[0].blocks, sim.blocks)
                   if np.linalg.norm(np.subtract(now[:3], put[:3])) > OFF_M or turned(now, put) > TURN_RAD]
    summary = {
        "spans": len(rows), "grasps": len(grasps),
        "start_at_rest": None if settled is None else {
            "blocks_moved": len(settled), "furthest_mm": max(settled, default=0.),
            "after_s": round(sim.looks[0].t, 1)},
        "grasps_same_outcome": sum(row["same_outcome"] for row in grasps),
        "grasps_that_held": len(held),   # in the recording: the jaw numbers below are of these
        "jaw": {key: {name: middle(row["jaw"][name][key] for row in held) for name in ("real", "sim")}
                for key in ("close_s", "open_s", "width_mm", "force_n")},
        "arm": {side: {"tool_apart_rms_mm": middle(row["arm"][side]["tool_apart_mm"]["rms"] for row in rows),
                       "tool_apart_max_mm": max(row["arm"][side]["tool_apart_mm"]["max"] for row in rows),
                       "behind_targets_ms": {name: middle(row["arm"][side]["behind_targets_ms"][name] for row in rows)
                                             for name in ("real", "sim")}}
                for side in real.sides},
        "table_apart_blocks": {"start": rows[0]["table"]["apart_before_blocks"] if rows else None,
                               "after_a_span": middle(row["table"]["apart_after_blocks"] for row in rows),
                               "worst_after_a_span": max((row["table"]["apart_after_blocks"] for row in rows
                                                          if row["table"]["apart_after_blocks"] is not None), default=None)},
        # Only where the blocks were put right along the way: None in a simulation left to itself.
        "blocks_drifted": None if not drifts else {"spans_with_any": sum(bool(drift["blocks"]) for drift in drifts),
                           "blocks": sum(drift["blocks"] for drift in drifts),
                           "furthest_mm": max((drift["furthest_mm"] for drift in drifts), default=0.)},
    }
    return {"summary": summary, "spans": rows,
            # Every look in order, with what putting right found and did there (None where nothing was put right).
            "looks": [{"t": round(look.t, 2), "put_right": look.put_right} for look in sim.looks]}
