"""A table that moves only when asked: the simulator's side of a headless run.

    ~/dfc-sim/.venv/bin/python -m dfc_sim_world.table <world.json> [--device cpu] [--rates 30,2]

The real-time server (:mod:`dfc_sim_world.server`) steps at the pace of a
clock on the wall. This one has no clock of its own: time passes only when a
``step`` request names the moment to advance to, so a run takes as long as the
computing does and gives the same result every time.

One request at a time on stdin, one reply on stdout (:mod:`dfc_sim_world.wire`):

- ``step``: ``t`` seconds, ``q`` joint targets per side, ``grip`` 0 open to 1
  closed or null. Steps the physics until its time reaches ``t`` and replies
  with the state: joints and their speeds per side, the jaw, the blocks.
- ``frames``: the ``count`` newest pictures of the cameras at ``rate`` Hz, as
  arrays ``left``, ``right`` and ``depth``, with the time each was taken
  (``draw: false`` for the times alone). A camera's moment is remembered when
  it passes and drawn only if asked for.
- ``settle``: drop ``blocks`` and wait for them to rest; replies with the
  resting poses and a report. ``close`` ends the program.
- ``place``: put every block at the given pose, at rest, with the arms and
  the clock as they are; the cameras' newest moment shows them there.

A reply with ``error`` means the request was refused and nothing changed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque

import numpy as np

from .world import reported_width

KEEP = 8  # moments remembered per camera rate


class Table:
    def __init__(self, spec: dict, device: str, rates, control_hz: float | None = None) -> None:
        from .world import World

        self.world = World(spec, cameras=True, device=device, control_hz=control_hz)
        self.steps = 0
        self.grip = None
        # Per camera rate: the newest moments as (index, seconds, bodies), and their pictures once drawn.
        self.moments = {float(rate): deque(maxlen=KEEP) for rate in rates}
        self.pictures: dict = {}
        self._width = np.array([self.world.gap(side) for side in self.world.jaws])
        self._moving = False
        self._record_hz = None      # with a rate: every body's pose that often, for a viewer to show later
        self._recorded: list = []   # (frame number, seconds, poses)
        self._remember()

    @property
    def t(self) -> float:
        return self.steps * self.world.dt

    def record(self, hz: float) -> dict:
        """From now on keep every body's pose ``hz`` times a second of table time (:meth:`save`)."""
        self._record_hz, self._recorded = float(hz), []
        self._remember()
        return {"recording_hz": self._record_hz}

    def save(self, path: str, since: float = 0.) -> dict:
        """Write what :meth:`record` kept: ``t`` (seconds after ``since``), ``bodies`` (frame, body,
        ``x y z qx qy qz qw`` in the simulator's frame) and ``labels`` (each body's name)."""
        t = np.array([t for _, t, _ in self._recorded], dtype=np.float64) - float(since)
        bodies = (np.stack([bodies for _, _, bodies in self._recorded]) if self._recorded
                  else np.zeros((0, len(self.world.body_labels), 7), dtype=np.float32))
        np.savez_compressed(path, t=t, bodies=bodies, labels=np.array(self.world.body_labels),
                            hz=float(self._record_hz or 0.))
        return {"frames": len(t), "bodies": int(bodies.shape[1])}

    def _remember(self) -> None:
        bodies = None
        if self._record_hz:
            frame = int(np.floor(self.t * self._record_hz + 1e-9))
            if not self._recorded or self._recorded[-1][0] < frame:
                bodies = self.world.bodies()
                self._recorded.append((frame, self.t, bodies.astype(np.float32)))
        for rate, kept in self.moments.items():
            index = int(np.floor(self.t * rate + 1e-9))
            if kept and kept[-1][0] >= index:
                continue
            if bodies is None:
                bodies = self.world.bodies()
            if len(kept) == kept.maxlen:
                self.pictures.pop((rate, kept[0][0]), None)
            kept.append((index, self.t, bodies))

    def state(self) -> dict:
        world = self.world
        blocks = world.blocks
        return {
            "t": self.t, "steps": self.steps, "dt": world.dt, "substeps": world.substeps,
            "q": {side: world.joints(side).tolist() for side in world.start_q},
            "dq": {side: world.joint_speeds(side).tolist() for side in world.start_q},
            "told": {side: world.drive.arms[0, i].tolist() for i, side in enumerate(world.start_q)},
            "width": reported_width(world.width, world.grip_force), "force": world.grip_force, "moving": self._moving,
            "jaws": {side: {"width": reported_width(world.gap(side), world.press(side)), "force": world.press(side),
                            "moving": self._moving} for side in world.jaws},
            "blocks": blocks.tolist(), "block_speed": world.block_speed,
            "finite": bool(np.isfinite(blocks).all()),
        }

    def step(self, t: float, q, grip) -> dict:
        world = self.world
        if grip is not None:
            self.grip = {**(self.grip if isinstance(self.grip, dict) else {}), **grip} if isinstance(grip, dict) else float(grip)
        while (self.steps + 1) * world.dt <= t + 1e-9:
            world.step(q, self.grip)
            self.steps += 1
            width = np.array([world.gap(side) for side in world.jaws])
            # The same test the real-time server reports to the arm: 0.5 mm in 20 ms. Any jaw moving counts.
            self._moving = bool((np.abs(width - self._width) > .0005 * world.dt / .02).any())
            self._width = width
            self._remember()
        return self.state()

    def frames(self, rate: float, count: int, draw: bool = True, views=None) -> tuple[dict, dict]:
        """The newest moments of one camera rate, and with ``draw`` their pictures.

        ``views`` names the cameras to draw (``left`` brings ``depth`` with it); a camera
        nobody reads is not drawn, and one drawn for a moment is kept for whoever asks next.
        """
        kept = self.moments.get(float(rate))
        if kept is None:
            raise ValueError(f"no camera runs at {rate:g} Hz here (rates: {sorted(self.moments)})")
        chosen = list(kept)[-max(1, int(count)):]
        head = {"t": [t for _, t, _ in chosen], "index": [index for index, _, _ in chosen]}
        views = tuple(view for view in self.world.views if views is None or view in views)
        head["poses"] = {view: [self.world.camera_pose(view, bodies).tolist() for _, _, bodies in chosen]
                         for view in views}
        if not draw:
            return head, {}
        drawn = []
        for index, _, bodies in chosen:
            picture = self.pictures.setdefault((float(rate), index), {})
            missing = tuple(view for view in views if view not in picture)
            if missing:
                picture.update(self.world.render(bodies=bodies, views=missing))
            drawn.append(picture)
        names = [name for view in views
                 for name in {"left": ("left", "depth"), "right": ("right",)}.get(view, (view, f"{view}_depth"))]
        return head, {name: np.stack([picture[name] for picture in drawn]) for name in names}

    def place(self, blocks) -> dict:
        self.world.set_blocks(blocks)
        bodies = self.world.bodies()
        if self._recorded:   # as with the cameras: the newest frame is now, with the blocks where they were put
            frame, t, _ = self._recorded[-1]
            self._recorded[-1] = (frame, t, bodies.astype(np.float32))
        for rate, kept in self.moments.items():   # the newest moment is now, with the blocks where they were put
            if kept:
                index, t, _ = kept[-1]
                kept[-1] = (index, t, bodies)
                self.pictures.pop((rate, index), None)
        return self.state()

    def settle(self, blocks, seconds: float) -> dict:
        before = self.world.step
        counted = [0]

        def step(*args, **kwargs):
            counted[0] += 1
            return before(*args, **kwargs)

        self.world.step = step
        try:
            resting, report = self.world.settle(blocks, seconds)
        finally:
            self.world.step = before
        self.steps += counted[0]
        self._remember()
        return {"blocks": resting, "report": report}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("world", help="world.json, as the rig side writes it")
    parser.add_argument("--device", default="cpu", help="where the physics runs (cpu repeats exactly and scales by core)")
    parser.add_argument("--rates", default="30,2", help="camera rates in Hz whose moments are remembered")
    parser.add_argument("--control-hz", type=float, default=None,
                        help="how often the arms take a new target (default: the world's own rate). Give the rate "
                             "the targets arrive at: the physics rate stays and each target costs one step call")
    args = parser.parse_args(argv)

    from . import wire

    # The simulator prints to stdout as it loads. Keep the channel for messages only.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    source = sys.stdin.buffer
    try:
        with open(args.world) as handle:
            table = Table(json.load(handle), args.device, [float(rate) for rate in args.rates.split(",")],
                          control_hz=args.control_hz)
    except Exception as exc:  # the other side reads why the table never came up
        wire.write(out, {"error": f"{type(exc).__name__}: {exc}"})
        return 1
    world = table.world
    wire.write(out, {"ready": True, "sides": list(world.start_q), "jaws": list(world.jaws), "views": list(world.views),
                     "opening": world.opening, "rates": sorted(table.moments), **table.state()})
    try:
        while True:
            try:
                request, _ = wire.read(source)
            except EOFError:
                return 0
            op = request.get("op")
            try:
                if op == "step":
                    wire.write(out, table.step(float(request["t"]), request.get("q"), request.get("grip")))
                elif op == "frames":
                    wire.write(out, *table.frames(request["rate"], request.get("count", 1),
                                                  bool(request.get("draw", True)), request.get("views")))
                elif op == "settle":
                    wire.write(out, {**table.settle(request["blocks"], float(request.get("seconds", 6.))),
                                     **table.state()})
                elif op == "place":
                    wire.write(out, table.place(request["blocks"]))
                elif op == "record":
                    wire.write(out, table.record(float(request["hz"])))
                elif op == "save":
                    wire.write(out, table.save(str(request["path"]), float(request.get("since", 0.))))
                elif op == "close":
                    wire.write(out, {"closed": True})
                    return 0
                else:
                    raise ValueError(f"unknown request {op!r}")
            except (ValueError, KeyError, TypeError) as exc:
                wire.write(out, {"error": f"{type(exc).__name__}: {exc}"})
    finally:
        world.close()


if __name__ == "__main__":
    raise SystemExit(main())
