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

The simulated table starts from the blocks found in the recording's first look
(:func:`find_blocks`). So that one span's difference does not spoil the next,
at every look after that (where each span starts and ends, and halfway through
each move) the blocks the recording shows at rest are put back where it shows
them (:func:`put_right`), and how far each had drifted since the last look is
part of the span's report. A block the camera could not make out then (under
an arm, leaning, in a heap) stays where the simulation has it.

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
# :func:`find_blocks` places a block to about two millimetres. A simulated block nearer than this to
# where the recording shows it, and turned less than TURN_RAD from it, is where it should be.
OFF_M = .005
TURN_RAD = np.radians(3.)


@dataclass
class Look:
    """The table from above at one moment: the height of what the static camera saw in each cell."""

    t: float
    heights: np.ndarray                 # metres above the table top, nan where the camera saw nothing
    arm: np.ndarray | None = None       # a simulated look: the cells an arm covers
    blocks: list | None = None          # a simulated look: where every block was
    put_right: dict | None = None       # a simulated look: what :func:`put_right` found and did here
    after: "Look | None" = None         # a simulated look: the table once blocks were put right, if any were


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


def _quat(yaw: float, pose: str) -> list:
    """A block lying flat, on its long narrow side, or standing on its end, turned by ``yaw``."""
    half = yaw / 2
    turn = np.array([np.cos(half), 0., 0., np.sin(half)])
    tip = {"flat": [1., 0., 0., 0.], "side": [np.sqrt(.5), np.sqrt(.5), 0., 0.],
           "end": [np.sqrt(.5), 0., np.sqrt(.5), 0.]}[pose]
    w1, x1, y1, z1 = turn
    w2, x2, y2, z2 = tip
    return [float(v) for v in (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                               w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)]


def _hidden(known: np.ndarray, at, along) -> float:
    """How much of a small patch around cell ``at`` (across the direction ``along``) is not ``known``."""
    across = np.array([-along[1], along[0]])
    probes = np.rint([at + i * along + j * across for i in range(-2, 3) for j in range(-6, 7)]).astype(int)
    inside = ((probes >= 0) & (probes < known.shape)).all(axis=1)
    return 1. - float(known[probes[inside, 0], probes[inside, 1]].sum()) / len(probes)


def find_blocks(parameters: dict, top: np.ndarray, layers: int = 6) -> tuple[list, dict]:
    """The blocks at rest on the table in a height map, as ``x y z`` and ``w x y z`` each.

    A block shows as a level patch the size of one of its faces at the height that face would be:
    lying flat on the table or on other flat blocks, on its long side, or on end. Patches that touch
    are told apart by shaving their rims until they part. Where the camera saw nothing (past the edge
    of its picture, behind something taller) or something lies on top, a patch may be cut short: one
    that is a face's width and ends there is taken to go on underneath. Wood that fits none of these
    (a leaning block, a heap, blocks side by side with no gap) is left out, and the report says how
    much of it there was, in blocks.
    """
    import cv2

    length, width, thick = (float(v) for v in parameters["block_size_m"])
    half = np.array(parameters["table"]["size"][:2], dtype=float) / 2
    level = table_level(top)
    above = np.where(np.isfinite(top), top - level, -1.)
    wood = above > thick / 2
    poses = [("flat", thick * (layer + 1), (length, width), thick * (layer + .5)) for layer in range(layers)]
    poses += [("side", width, (length, thick), width / 2), ("end", length, (width, thick), length / 2)]
    found, taken = [], np.zeros(top.shape, dtype=bool)
    for pose, height, face, centre in poses:
        patch = (wood & (np.abs(above - height) < thick / 5)).astype(np.uint8)
        # What would show a patch's rim if it ended there: the table or wood seen lower than this level.
        known = np.isfinite(top) & (above < height + thick / 5)
        for shave in range(0, 6):
            # Each pass takes one more cell off every rim: two blocks that touch part, and the one
            # that fits a face is taken out before the next pass.
            core = cv2.erode(patch, np.ones((3, 3), np.uint8), iterations=shave) if shave else patch
            core = core & ~taken.astype(np.uint8)
            count, labels = cv2.connectedComponents(core, connectivity=4)
            for label in range(1, count):
                cells = np.argwhere(labels == label)
                if len(cells) < 20 or taken[cells[:, 0], cells[:, 1]].mean() > .5:
                    continue        # too small to tell, or the other end of a block found in this pass
                (cx, cy), (a, b), angle = cv2.minAreaRect(cells.astype(np.float32))
                # How much of the patch's rectangle is this level patch. A cell that is hidden or has
                # something on top does not count against it.
                box = np.zeros(top.shape, dtype=np.uint8)
                corners = cv2.boxPoints(((cx, cy), (a + 1, b + 1), angle))
                cv2.fillPoly(box, [np.rint(corners[:, ::-1]).astype(np.int32)], 1)
                if (box.astype(bool) & known & (labels != label)).sum() > .2 * max(1., box.sum()):
                    continue
                first = np.radians(angle)
                sides = [((a + 1 + 2 * shave) * CELL_M, (b + 1 + 2 * shave) * CELL_M, first),
                         ((b + 1 + 2 * shave) * CELL_M, (a + 1 + 2 * shave) * CELL_M, first + np.pi / 2)]
                fits = []
                for long, short, yaw in sides:
                    if abs(short - face[1]) > .25 * face[1] or long > 1.12 * face[0]:
                        continue
                    along = np.array([np.cos(yaw), np.sin(yaw)])
                    if long >= .88 * face[0]:
                        fits.append((yaw, np.zeros(2)))
                    elif long >= .25 * face[0]:
                        # Cut short: it goes on at the one end that runs into what hides it.
                        ends = [_hidden(known, np.array([cx, cy]) + sign * along * (long / (2 * CELL_M) + 4), along)
                                for sign in (-1, 1)]
                        if (ends[0] > .5) != (ends[1] > .5):
                            fits.append((yaw, (1 if ends[1] > .5 else -1) * along * (face[0] - long) / (2 * CELL_M)))
                if len(fits) != 1:
                    continue
                yaw, shift = fits[0]
                cx, cy = np.array([cx, cy]) + shift
                x, y = (np.array([cx, cy]) + .5) * CELL_M - half
                found.append([float(x), float(y), float(centre), *_quat(float(yaw), pose)])
                whole = np.zeros(top.shape, dtype=np.uint8)
                corners = cv2.boxPoints(((cx, cy), (face[0] / CELL_M + 4, face[1] / CELL_M + 4), np.degrees(yaw)))
                cv2.fillPoly(whole, [np.rint(corners[:, ::-1]).astype(np.int32)], 1)
                taken |= whole.astype(bool) & (above < height + thick / 5)   # not what lies on top of it
    left = wood & ~taken
    report = {"table_level_mm": round(1000 * level, 1), "blocks": len(found),
              "wood_not_placed_blocks": round(float(left.sum() * CELL_M ** 2 / (length * width)), 2)}
    return found, report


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


def _long_axis(block) -> np.ndarray:
    w, x, y, z = block[3:7]
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])


def put_right(parameters: dict, real: Look, sim: Look) -> tuple[list, dict]:
    """The simulated look's blocks with those the real look shows somewhere else moved there.

    Each block made out in the real look is paired with a simulated one (the pairing with the least
    total distance: the blocks are alike). A pair further apart than the finder's own error is a
    block that drifted: it takes the real pose, unless an arm stands over either place in the
    simulation, where the real camera's view is no better and the next look will tell.
    """
    from scipy.optimize import linear_sum_assignment

    found, _ = find_blocks(parameters, real.heights)
    blocks = [list(block) for block in sim.blocks or []]
    report = {"made_out": len(found), "of": len(blocks), "moved": 0, "off_mm": [], "under_arm": 0}
    if not found or not blocks:
        return blocks, report
    there, here = np.array(found, dtype=float), np.array(blocks, dtype=float)
    apart = np.linalg.norm(there[:, None, :3] - here[None, :, :3], axis=2)
    half = np.array(parameters["table"]["size"][:2], dtype=float) / 2
    arm = (np.argwhere(sim.arm) + .5) * CELL_M - half if sim.arm is not None else np.zeros((0, 2))
    reach = float(parameters["block_size_m"][0]) / 2 + ARM_MARGIN_M
    for row, column in zip(*linear_sum_assignment(apart)):
        turned = np.arccos(min(1., abs(float(_long_axis(there[row]) @ _long_axis(here[column])))))
        if apart[row, column] <= OFF_M and turned <= TURN_RAD:
            continue
        if len(arm) and min(np.linalg.norm(arm - place[:2], axis=1).min() for place in (there[row], here[column])) < reach:
            report["under_arm"] += 1
            continue
        blocks[column] = [float(v) for v in there[row]]
        report["moved"] += 1
        report["off_mm"].append(round(1000 * float(apart[row, column]), 1))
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
    """The moments the table is looked at: where each span starts and ends, and halfway through each move."""
    samples = {0, *(span["start"] for span in spans), *(span["end"] for span in spans),
               *((span["start"] + span["end"]) // 2 for span in spans if span["kind"] == "move")}
    return [sample / trace.rate_hz for sample in sorted(samples)]


# The simulated side ----------------------------------------------------------------------------

def replay(trace: Trace, interface: dict, parameters: dict, blocks, *, times=(), looks=(), device: str = "cpu",
           physics: dict | None = None, log=None, progress=None) -> Trace:
    """The simulated table under ``trace``'s commands: the same samples, and a look at each of ``times``.

    With ``looks`` (a recording's, at those same times) the blocks are put right at each one
    (:func:`put_right`): the simulated look is taken first, as the span before it left the table.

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
    backend = TableBackend(interface, parameters, blocks, sides=sides, rate_hz=trace.rate_hz, device=device,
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
            return Look(t, heights(parameters, depth), heights(parameters, depth, mask=arm), placed)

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

        keep(0, backend.serve({"op": "start"})["streams"])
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

    def table(sample, put_right=False):
        """How far apart the two tables are at a look: as the simulation came to it, or once put right."""
        key = round(sample / rate, 4)
        if key not in real_looks or key not in sim_looks:
            return None
        look = sim_looks[key]
        return out_of_place(parameters, real_looks[key], look.after if put_right and look.after else look)["blocks"]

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
        rows.append(row)

    grasps = [row for row in rows if row["kind"] == "grasp"]
    held = [row for row in grasps if row["jaw"]["real"]["gripped"] != "nothing"]
    drifts = [row["table"]["drifted"] for row in rows if row["table"]["drifted"]]

    def middle(values):
        values = [value for value in values if value is not None]
        return None if not values else round(float(np.median(values)), 2)

    summary = {
        "spans": len(rows), "grasps": len(grasps),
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
        "blocks_drifted": {"spans_with_any": sum(bool(drift["blocks"]) for drift in drifts),
                           "blocks": sum(drift["blocks"] for drift in drifts),
                           "furthest_mm": max((drift["furthest_mm"] for drift in drifts), default=0.)},
    }
    return {"summary": summary, "spans": rows}
